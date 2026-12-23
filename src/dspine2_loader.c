#include "scoria_dspine2.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

static void ds2_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static uint64_t ds2_align_up(uint64_t v, uint64_t a) {
    return (v + (a - 1ULL)) & ~(a - 1ULL);
}

uint64_t sc_ds2_fnv64_update(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= SC_DS2_FNV64_PRIME;
    }
    return h;
}

uint64_t sc_ds2_tensor_expected_bytes(uint32_t ggml_type, const uint32_t dims[4], uint32_t n_dims) {
    if (!dims || n_dims == 0 || n_dims > 4) return 0;
    uint64_t total_elems = 1ULL;
    for (uint32_t i = 0; i < n_dims; ++i) {
        if (dims[i] == 0) return 0;
        total_elems *= (uint64_t)dims[i];
    }
    if (ggml_type == SC_DS2_TYPE_U8)  return total_elems;
    if (ggml_type == SC_DS2_TYPE_I32) return total_elems * 4ULL;
    if (ggml_type == (uint32_t)SC_TYPE_F16) return total_elems * 2ULL;
    if (ggml_type == (uint32_t)SC_TYPE_F32) return total_elems * 4ULL;
    if (ggml_type == (uint32_t)SC_TYPE_Q8_0) {
        if ((dims[0] % 32U) != 0U) return 0;
        return (total_elems / 32ULL) * 34ULL;
    }
    if (ggml_type == (uint32_t)SC_TYPE_Q4_K) {
        if ((dims[0] % 256U) != 0U) return 0;
        return (total_elems / 256ULL) * 144ULL;
    }
    return 0;
}

#ifdef _WIN32
static int ds2_pread(HANDLE hf, uint64_t offset, void *dst, uint64_t nbytes, char *err_buf, size_t err_cap) {
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)offset;
    if (!SetFilePointerEx(hf, li, NULL, FILE_BEGIN)) {
        ds2_set_err(err_buf, err_cap, "SetFilePointerEx failed (err=%lu)", (unsigned long)GetLastError());
        return -1;
    }
    uint8_t *p = (uint8_t *)dst;
    uint64_t rem = nbytes;
    while (rem > 0) {
        DWORD chunk = (rem > (16ULL * 1024ULL * 1024ULL)) ? (16U * 1024U * 1024U) : (DWORD)rem;
        DWORD got = 0;
        if (!ReadFile(hf, p, chunk, &got, NULL) || got == 0) {
            ds2_set_err(err_buf, err_cap, "ReadFile failed at off=%llu (err=%lu)",
                        (unsigned long long)offset, (unsigned long)GetLastError());
            return -2;
        }
        p += got;
        rem -= got;
        offset += got;
    }
    return 0;
}
#endif

int sc_ds2_read_region(
    const char *path,
    uint64_t    file_offset,
    uint64_t    nbytes,
    void       *dst,
    char       *err_buf,
    size_t      err_cap
) {
    if (!path || !dst) {
        ds2_set_err(err_buf, err_cap, "invalid arguments");
        return -1;
    }
    if (nbytes == 0) return 0;
#ifdef _WIN32
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hf == INVALID_HANDLE_VALUE) {
        ds2_set_err(err_buf, err_cap, "CreateFileA failed: %s (err=%lu)", path, (unsigned long)GetLastError());
        return -1;
    }
    int rc = ds2_pread(hf, file_offset, dst, nbytes, err_buf, err_cap);
    CloseHandle(hf);
    return rc;
#else
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        ds2_set_err(err_buf, err_cap, "fopen failed: %s", path);
        return -1;
    }
    if (fseeko(fp, (off_t)file_offset, SEEK_SET) != 0 || fread(dst, 1, (size_t)nbytes, fp) != (size_t)nbytes) {
        fclose(fp);
        ds2_set_err(err_buf, err_cap, "read failed: %s", path);
        return -2;
    }
    fclose(fp);
    return 0;
#endif
}

int sc_ds2_open(
    const char    *path,
    bool           load_gpu_data,
    sc_ds2_pack_t *out,
    char          *err_buf,
    size_t         err_cap
) {
    if (!path || !out) {
        ds2_set_err(err_buf, err_cap, "invalid arguments");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (strlen(path) >= sizeof(out->path)) {
        ds2_set_err(err_buf, err_cap, "path too long");
        return -1;
    }
    strcpy(out->path, path);

#ifdef _WIN32
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hf == INVALID_HANDLE_VALUE) {
        ds2_set_err(err_buf, err_cap, "cannot open %s (err=%lu)", path, (unsigned long)GetLastError());
        return -1;
    }
    LARGE_INTEGER fsz_li;
    if (!GetFileSizeEx(hf, &fsz_li) || fsz_li.QuadPart < (LONGLONG)sizeof(sc_ds2_header_t)) {
        CloseHandle(hf);
        ds2_set_err(err_buf, err_cap, "file too small: %s", path);
        return -2;
    }
    uint64_t fsz = (uint64_t)fsz_li.QuadPart;
    if (ds2_pread(hf, 0, &out->hdr, sizeof(out->hdr), err_buf, err_cap) != 0) {
        CloseHandle(hf);
        return -2;
    }
#else
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        ds2_set_err(err_buf, err_cap, "cannot open %s", path);
        return -1;
    }
    fseeko(fp, 0, SEEK_END);
    uint64_t fsz = (uint64_t)ftello(fp);
    fseeko(fp, 0, SEEK_SET);
    if (fsz < sizeof(sc_ds2_header_t) || fread(&out->hdr, 1, sizeof(out->hdr), fp) != sizeof(out->hdr)) {
        fclose(fp);
        ds2_set_err(err_buf, err_cap, "header read failed: %s", path);
        return -2;
    }
#endif

    const sc_ds2_header_t *h = &out->hdr;
    if (h->magic != SC_DS2_MAGIC || h->version != SC_DS2_VERSION || h->header_bytes != sizeof(sc_ds2_header_t)) {
        ds2_set_err(err_buf, err_cap, "bad .scds2 header (magic=0x%08x ver=%u sz=%u)",
                    h->magic, h->version, h->header_bytes);
        goto fail;
    }
    if (h->n_tensors == 0 || h->n_tensors > SC_DS2_MAX_TENSORS || h->total_file_bytes != fsz ||
        h->n_layers != SC_DS2_N_LAYERS || h->num_proposals < 1 || h->num_proposals > 7) {
        ds2_set_err(err_buf, err_cap, "invalid .scds2 geometry/size (n=%u fsz=%llu exp=%llu)",
                    h->n_tensors, (unsigned long long)fsz, (unsigned long long)h->total_file_bytes);
        goto fail;
    }
    if (h->dir_offset != sizeof(sc_ds2_header_t) ||
        (h->gpu_data_offset & (SC_DS2_ALIGN - 1ULL)) != 0ULL ||
        h->gpu_data_offset < h->dir_offset + (uint64_t)h->n_tensors * sizeof(sc_ds2_tensor_desc_t) ||
        h->gpu_data_offset + h->gpu_data_bytes > fsz) {
        ds2_set_err(err_buf, err_cap, "invalid .scds2 section layout");
        goto fail;
    }

    size_t dir_bytes = (size_t)h->n_tensors * sizeof(sc_ds2_tensor_desc_t);
    out->tensors = (sc_ds2_tensor_desc_t *)malloc(dir_bytes);
    if (!out->tensors) {
        ds2_set_err(err_buf, err_cap, "OOM allocating directory");
        goto fail;
    }
#ifdef _WIN32
    if (ds2_pread(hf, h->dir_offset, out->tensors, dir_bytes, err_buf, err_cap) != 0) goto fail;
#else
    if (fseeko(fp, (off_t)h->dir_offset, SEEK_SET) != 0 || fread(out->tensors, 1, dir_bytes, fp) != dir_bytes) {
        ds2_set_err(err_buf, err_cap, "dir read failed");
        goto fail;
    }
#endif

    uint64_t gpu_cursor = 0ULL;
    for (uint32_t i = 0; i < h->n_tensors; ++i) {
        const sc_ds2_tensor_desc_t *t = &out->tensors[i];
        uint64_t exp_b = sc_ds2_tensor_expected_bytes(t->ggml_type, t->dims, t->n_dims);
        if (exp_b == 0 || t->nbytes != exp_b || t->aligned_nbytes != ds2_align_up(exp_b, SC_DS2_ALIGN) ||
            (t->file_offset & (SC_DS2_ALIGN - 1ULL)) != 0ULL ||
            (t->slab_offset & (SC_DS2_ALIGN - 1ULL)) != 0ULL ||
            t->name[SC_DS2_NAME_MAX - 1] != '\0') {
            ds2_set_err(err_buf, err_cap, "corrupt descriptor %u (%s)", i, t->name);
            goto fail;
        }
        if (t->placement != SC_DS2_PLACE_GPU ||
            t->slab_offset < gpu_cursor ||
            t->slab_offset + t->aligned_nbytes > h->gpu_data_bytes ||
            t->file_offset != h->gpu_data_offset + t->slab_offset) {
            ds2_set_err(err_buf, err_cap, "bounds/overlap error on %s", t->name);
            goto fail;
        }
        gpu_cursor = t->slab_offset + t->aligned_nbytes;
    }

    if (load_gpu_data && h->gpu_data_bytes > 0) {
        out->gpu_buf = (uint8_t *)malloc((size_t)h->gpu_data_bytes);
        if (!out->gpu_buf) {
            ds2_set_err(err_buf, err_cap, "OOM allocating gpu_buf (%llu B)", (unsigned long long)h->gpu_data_bytes);
            goto fail;
        }
#ifdef _WIN32
        if (ds2_pread(hf, h->gpu_data_offset, out->gpu_buf, h->gpu_data_bytes, err_buf, err_cap) != 0) goto fail;
#else
        if (fseeko(fp, (off_t)h->gpu_data_offset, SEEK_SET) != 0 ||
            fread(out->gpu_buf, 1, (size_t)h->gpu_data_bytes, fp) != (size_t)h->gpu_data_bytes) {
            ds2_set_err(err_buf, err_cap, "gpu_buf read failed");
            goto fail;
        }
#endif
        uint64_t fnv = sc_ds2_fnv64_update(SC_DS2_FNV64_INIT, out->gpu_buf, (size_t)h->gpu_data_bytes);
        if (fnv != h->payload_fnv64) {
            ds2_set_err(err_buf, err_cap, "FNV-64 mismatch (got=%016llx exp=%016llx)",
                        (unsigned long long)fnv, (unsigned long long)h->payload_fnv64);
            goto fail;
        }
    }

#ifdef _WIN32
    CloseHandle(hf);
#else
    fclose(fp);
#endif
    return 0;

fail:
#ifdef _WIN32
    CloseHandle(hf);
#else
    fclose(fp);
#endif
    sc_ds2_close(out);
    return -3;
}

void sc_ds2_close(sc_ds2_pack_t *pack) {
    if (!pack) return;
    free(pack->tensors);
    free(pack->gpu_buf);
    memset(pack, 0, sizeof(*pack));
}

const sc_ds2_tensor_desc_t *sc_ds2_find_tensor(const sc_ds2_pack_t *pack, const char *name) {
    if (!pack || !pack->tensors || !name) return NULL;
    for (uint32_t i = 0; i < pack->hdr.n_tensors; ++i) {
        if (strcmp(pack->tensors[i].name, name) == 0) return &pack->tensors[i];
    }
    return NULL;
}

const void *sc_ds2_tensor_ptr(const sc_ds2_pack_t *pack, const sc_ds2_tensor_desc_t *t) {
    if (!pack || !t || !pack->gpu_buf) return NULL;
    if (t->slab_offset + t->nbytes > pack->hdr.gpu_data_bytes) return NULL;
    return pack->gpu_buf + t->slab_offset;
}
