#include "scoria_dflash2.h"
#include "scoria_quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_sec(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

static int g_fails = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL %s:%d] ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fails++; \
    } \
} while (0)

/* Minimal zero-mmap safetensors reader for BF16 golden comparison */
typedef struct {
    char    *hdr_json;
    uint64_t data_base;
    char     path[512];
} st_index_t;

static int st_open(const char *path, st_index_t *st) {
    memset(st, 0, sizeof(*st));
    if (strlen(path) >= sizeof(st->path)) return -1;
    memcpy(st->path, path, strlen(path) + 1U);
    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;
    uint64_t hlen = 0ULL;
    if (fread(&hlen, 8U, 1U, fp) != 1U || hlen == 0ULL || hlen > (4ULL * 1024ULL * 1024ULL)) {
        fclose(fp);
        return -3;
    }
    st->hdr_json = (char *)malloc((size_t)hlen + 1U);
    if (!st->hdr_json) {
        fclose(fp);
        return -4;
    }
    if (fread(st->hdr_json, 1U, (size_t)hlen, fp) != (size_t)hlen) {
        free(st->hdr_json);
        st->hdr_json = NULL;
        fclose(fp);
        return -5;
    }
    st->hdr_json[hlen] = '\0';
    st->data_base = 8ULL + hlen;
    fclose(fp);
    return 0;
}

static void st_close(st_index_t *st) {
    free(st->hdr_json);
    memset(st, 0, sizeof(*st));
}

static int st_find_offsets(const st_index_t *st, const char *name, uint64_t *out_off, uint64_t *out_len) {
    char key[96];
    snprintf(key, sizeof(key), "\"%s\"", name);
    const char *p = strstr(st->hdr_json, key);
    if (!p) return -1;
    const char *doff = strstr(p, "\"data_offsets\"");
    if (!doff) return -2;
    const char *lb = strchr(doff, '[');
    if (!lb) return -3;
    char *end = NULL;
    unsigned long long s = strtoull(lb + 1, &end, 10);
    if (!end || *end != ',') return -4;
    unsigned long long e = strtoull(end + 1, &end, 10);
    if (!end || e < s) return -5;
    *out_off = st->data_base + (uint64_t)s;
    *out_len = (uint64_t)(e - s);
    return 0;
}

static double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0U; i < n; ++i) {
        double va = (double)a[i];
        double vb = (double)b[i];
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static bool df2_dequant_row(uint32_t gtype, const void *src, float *dst, size_t n) {
    if (gtype == SC_TYPE_F16) {
        sc_dequant_row_f16((const uint16_t *)src, dst, n);
        return true;
    }
    return sc_dequant_row(gtype, src, dst, n);
}

static uint64_t df2_row_stride_bytes(uint32_t gtype, uint32_t cols) {
    if (gtype == SC_TYPE_F16) return (uint64_t)cols * 2ULL;
    return (uint64_t)sc_quant_row_bytes(gtype, (size_t)cols);
}

static int verify_pack(
    const char       *pack_path,
    const st_index_t *st,
    uint32_t          expected_gemm_type,
    double            min_gemm_cos
) {
    char err[256] = {0};
    sc_df2_pack_t pack;
    double t0 = now_sec();
    int rc = sc_df2_open(pack_path, true, true, &pack, err, sizeof(err));
    double dt = now_sec() - t0;
    CHECK(rc == 0, "sc_df2_open(%s) failed: rc=%d err=%s", pack_path, rc, err);
    if (rc != 0) return -1;

    CHECK(pack.hdr.magic == SC_DF2_MAGIC, "magic mismatch");
    CHECK(pack.hdr.version == SC_DF2_VERSION, "version mismatch");
    CHECK(pack.hdr.n_tensors == 81U, "expected 81 tensors, got %u", pack.hdr.n_tensors);
    CHECK(pack.hdr.n_layers == 5U, "expected 5 layers");
    CHECK(pack.hdr.hidden_size == 2048U, "expected hidden=2048");
    CHECK(pack.hdr.block_size == 8U, "expected block_size=8");
    CHECK(pack.hdr.mask_token_id == 248077U, "expected mask_token_id=248077");
    CHECK(pack.hdr.main_gemm_type == expected_gemm_type, "gemm type mismatch");
    CHECK(pack.hdr.target_layer_ids[0] == 19 && pack.hdr.target_layer_ids[4] == 35,
          "target_layer_ids mismatch");

    uint32_t n_gpu = 0U, n_host = 0U;
    double min_cos_gemm = 1.0, sum_cos_gemm = 0.0;
    uint32_t cnt_cos_gemm = 0U;
    double min_cos_f16 = 1.0;
    double min_cos_sel = 1.0;
    float  max_f32_err = 0.0f;

    for (uint32_t i = 0U; i < pack.hdr.n_tensors; ++i) {
        const sc_df2_tensor_desc_t *t = &pack.tensors[i];
        const uint8_t *qptr = (const uint8_t *)sc_df2_tensor_ptr(&pack, t);
        CHECK(qptr != NULL, "null tensor pointer for %s", t->name);
        if (!qptr) continue;
        if (t->placement == SC_DF2_PLACE_GPU) n_gpu++;
        else n_host++;

        uint64_t st_off = 0ULL, st_len = 0ULL;
        CHECK(st_find_offsets(st, t->name, &st_off, &st_len) == 0,
              "missing %s in safetensors", t->name);
        if (st_len == 0ULL) continue;

        const uint32_t cols = t->dims[0];
        uint64_t n_rows = 1ULL;
        for (uint32_t d = 1U; d < t->n_dims; ++d) n_rows *= (uint64_t)t->dims[d];
        CHECK(n_rows * (uint64_t)cols * 2ULL == st_len, "shape mismatch for %s", t->name);

        const uint64_t q_row_b = df2_row_stride_bytes(t->ggml_type, cols);
        CHECK(q_row_b > 0ULL, "zero row stride for %s", t->name);

        /* Sample up to 64 evenly-spaced rows per tensor (all rows for small tensors) */
        const uint64_t max_sample = (t->placement == SC_DF2_PLACE_HOST) ? 128ULL : 64ULL;
        const uint64_t step = (n_rows <= max_sample) ? 1ULL : (n_rows / max_sample);

        uint16_t *bf_row = (uint16_t *)malloc((size_t)cols * sizeof(uint16_t));
        float    *ref_f  = (float *)malloc((size_t)cols * sizeof(float));
        float    *got_f  = (float *)malloc((size_t)cols * sizeof(float));
        CHECK(bf_row && ref_f && got_f, "OOM allocating row scratch");
        if (!bf_row || !ref_f || !got_f) {
            free(bf_row); free(ref_f); free(got_f);
            continue;
        }

        double min_row_cos = 1.0;
        for (uint64_t r = 0ULL; r < n_rows; r += step) {
            int rrc = sc_df2_read_region(st->path, st_off + r * (uint64_t)cols * 2ULL,
                                         (uint64_t)cols * 2ULL, bf_row, err, sizeof(err));
            CHECK(rrc == 0, "failed reading bf16 row %llu of %s", (unsigned long long)r, t->name);
            sc_dequant_row_bf16(bf_row, ref_f, (size_t)cols);
            CHECK(df2_dequant_row(t->ggml_type, qptr + r * q_row_b, got_f, (size_t)cols),
                  "dequant failed for %s", t->name);

            if (t->ggml_type == SC_TYPE_F32) {
                for (uint32_t c = 0U; c < cols; ++c) {
                    float d = fabsf(ref_f[c] - got_f[c]);
                    if (d > max_f32_err) max_f32_err = d;
                }
            } else {
                double cs = cosine_sim(ref_f, got_f, (size_t)cols);
                if (cs < min_row_cos) min_row_cos = cs;
                if (t->ggml_type == expected_gemm_type && t->placement == SC_DF2_PLACE_GPU) {
                    if (cs < min_cos_gemm) min_cos_gemm = cs;
                    sum_cos_gemm += cs;
                    cnt_cos_gemm++;
                } else if (t->ggml_type == SC_TYPE_F16 && t->placement == SC_DF2_PLACE_GPU) {
                    if (cs < min_cos_f16) min_cos_f16 = cs;
                } else if (t->placement == SC_DF2_PLACE_HOST) {
                    if (cs < min_cos_sel) min_cos_sel = cs;
                }
            }
        }

        if (t->ggml_type == expected_gemm_type && t->placement == SC_DF2_PLACE_GPU) {
            CHECK(min_row_cos > min_gemm_cos,
                  "%s (%s) row min cosine %.6f <= %.6f",
                  t->name, pack_path, min_row_cos, min_gemm_cos);
        } else if (t->ggml_type == SC_TYPE_Q8_0 && t->placement == SC_DF2_PLACE_GPU) {
            CHECK(min_row_cos > 0.9999,
                  "%s promoted Q8_0 row min cosine %.6f <= 0.9999",
                  t->name, min_row_cos);
        } else if (t->ggml_type == SC_TYPE_F16 && t->placement == SC_DF2_PLACE_GPU) {
            CHECK(min_row_cos > 0.99999,
                  "%s F16 row min cosine %.7f <= 0.99999", t->name, min_row_cos);
        } else if (t->placement == SC_DF2_PLACE_HOST) {
            CHECK(min_row_cos > 0.9999,
                  "%s Host selector row min cosine %.6f <= 0.9999", t->name, min_row_cos);
        }

        free(bf_row);
        free(ref_f);
        free(got_f);
    }

    CHECK(n_gpu == 79U && n_host == 2U, "expected gpu=79 host=2, got gpu=%u host=%u", n_gpu, n_host);
    CHECK(max_f32_err == 0.0f, "F32 tensors must be bit-exact (max_err=%e)", max_f32_err);

    const double mean_gemm = (cnt_cos_gemm > 0U) ? (sum_cos_gemm / (double)cnt_cos_gemm) : 0.0;
    printf("[OK] %s | load=%.3fs | gpu=%.2f MiB (%u) host=%.2f MiB (%u) total=%.2f MiB | "
           "gemm_cos mean=%.6f min=%.6f | f16_min=%.7f | sel_min=%.6f | f32_err=%.1e | fnv64=0x%016llX\n",
           pack_path, dt,
           (double)pack.hdr.gpu_data_bytes / (1024.0 * 1024.0), n_gpu,
           (double)pack.hdr.host_data_bytes / (1024.0 * 1024.0), n_host,
           (double)pack.hdr.total_file_bytes / (1024.0 * 1024.0),
           mean_gemm, min_cos_gemm, min_cos_f16, min_cos_sel, max_f32_err,
           (unsigned long long)pack.hdr.payload_fnv64);

    sc_df2_close(&pack);
    return 0;
}

static void test_corruption_reject(const char *pack_path) {
    /* Copy only header+dir+first 4 MiB? No, copy header check by checking metadata-only open first,
     * then write a tiny bogus .scdf2 in %TEMP% and flip 1 payload byte to prove FNV-64 catches it. */
    const char *tmp_env = getenv("TEMP");
    char tmp_path[512];
    snprintf(tmp_path, sizeof(tmp_path), "%s\\test_df2_corrupt.scdf2", tmp_env ? tmp_env : ".");

    FILE *fp = fopen(tmp_path, "wb");
    CHECK(fp != NULL, "failed creating temp corrupt test file");
    if (!fp) return;

    sc_df2_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = SC_DF2_MAGIC;
    hdr.version = SC_DF2_VERSION;
    hdr.header_bytes = sizeof(hdr);
    hdr.n_tensors = 1U;
    hdr.n_layers = 1U;
    hdr.hidden_size = 32U;
    hdr.block_size = 8U;
    hdr.n_taps = 1U;
    hdr.dir_offset = sizeof(hdr);
    hdr.gpu_data_offset = (sizeof(hdr) + sizeof(sc_df2_tensor_desc_t) + 63ULL) & ~63ULL;
    hdr.gpu_data_bytes = 128ULL;
    hdr.host_data_offset = hdr.gpu_data_offset + hdr.gpu_data_bytes;
    hdr.host_data_bytes = 0ULL;
    hdr.total_file_bytes = hdr.host_data_offset;

    sc_df2_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "dummy.weight");
    td.ggml_type = SC_TYPE_F32;
    td.placement = SC_DF2_PLACE_GPU;
    td.n_dims = 1U;
    td.dims[0] = 32U;
    td.file_offset = hdr.gpu_data_offset;
    td.slab_offset = 0ULL;
    td.nbytes = 128ULL;
    td.aligned_nbytes = 128ULL;

    uint8_t payload[128];
    for (uint32_t i = 0U; i < 128U; ++i) payload[i] = (uint8_t)(i * 7U + 3U);
    hdr.payload_fnv64 = sc_df2_fnv64_update(SC_DF2_FNV64_INIT, payload, sizeof(payload));

    fwrite(&hdr, 1U, sizeof(hdr), fp);
    fwrite(&td, 1U, sizeof(td), fp);
    uint64_t pad = hdr.gpu_data_offset - (sizeof(hdr) + sizeof(td));
    for (uint64_t i = 0ULL; i < pad; ++i) fputc(0, fp);
    fwrite(payload, 1U, sizeof(payload), fp);
    fclose(fp);

    /* Valid open (metadata-only checksum verification) must succeed */
    sc_df2_pack_t p;
    char err[256] = {0};
    int rc_ok = sc_df2_open(tmp_path, false, false, &p, err, sizeof(err));
    CHECK(rc_ok == 0, "valid synthetic .scdf2 failed: %s", err);
    sc_df2_close(&p);

    /* Flip 1 byte in payload -> must fail FNV-64 verification */
    fp = fopen(tmp_path, "r+b");
    CHECK(fp != NULL, "failed reopening temp file");
    if (fp) {
        fseek(fp, (long)(hdr.gpu_data_offset + 5ULL), SEEK_SET);
        fputc(payload[5] ^ 0x40U, fp);
        fclose(fp);
    }
    int rc_bad = sc_df2_open(tmp_path, false, false, &p, err, sizeof(err));
    CHECK(rc_bad != 0, "corrupted synthetic .scdf2 was unexpectedly accepted");
    sc_df2_close(&p);
    remove(tmp_path);

    /* Also confirm real pack metadata-only open succeeds without allocating slabs */
    int rc_meta = sc_df2_open(pack_path, false, false, &p, err, sizeof(err));
    CHECK(rc_meta == 0 && p.gpu_buf == NULL && p.host_buf == NULL,
          "metadata-only open failed for %s: rc=%d err=%s", pack_path, rc_meta, err);
    sc_df2_close(&p);
    printf("[OK] FNV-64 corruption rejection & metadata-only open verified\n");
}

int main(int argc, char **argv) {
    const char *st_path  = (argc > 1) ? argv[1] : "C:\\models\\qwen4-35b-a3b\\dflash2\\model.safetensors";
    const char *q8_path  = (argc > 2) ? argv[2] : "C:\\models\\qwen4-35b-a3b\\dflash2_q8.scdf2";
    const char *q4k_path = (argc > 3) ? argv[3] : "C:\\models\\qwen4-35b-a3b\\dflash2_q4k.scdf2";

    st_index_t st;
    CHECK(st_open(st_path, &st) == 0, "failed opening %s", st_path);
    if (g_fails != 0) return 1;

    verify_pack(q8_path,  &st, SC_TYPE_Q8_0, 0.9999);
    verify_pack(q4k_path, &st, SC_TYPE_Q4_K, 0.9950);
    test_corruption_reject(q4k_path);

    st_close(&st);
    if (g_fails != 0) {
        fprintf(stderr, "DF-1 PACK TEST FAILED (%d failures)\n", g_fails);
        return 1;
    }
    printf("DF-1 PACK TEST PASSED (0 failures)\n");
    return 0;
}
