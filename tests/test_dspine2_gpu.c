#include "scoria_dspine2_vk.h"
#include "scoria_gguf.h"
#include "scoria_quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

typedef struct {
    HANDLE   hf;
    uint64_t base_off;
    uint32_t row_bytes;
    uint32_t H;
} gguf_emb_ctx_t;

static bool gguf_fetch_emb(void *user, const int32_t *ids, uint32_t count, float *out_f32) {
    gguf_emb_ctx_t *c = (gguf_emb_ctx_t *)user;
    uint8_t row[4096];
    if (c->row_bytes > sizeof(row)) return false;
    for (uint32_t i = 0; i < count; ++i) {
        int32_t id = ids[i];
        if (id < 0 || id >= 248320) id = 0;
        LARGE_INTEGER li;
        li.QuadPart = (LONGLONG)(c->base_off + (uint64_t)id * c->row_bytes);
        if (!SetFilePointerEx(c->hf, li, NULL, FILE_BEGIN)) return false;
        DWORD got = 0;
        if (!ReadFile(c->hf, row, c->row_bytes, &got, NULL) || got != c->row_bytes) return false;
        sc_dequant_row(SC_TYPE_Q8_0, row, out_f32 + (size_t)i * c->H, c->H);
    }
    return true;
}

static double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
}

static uint16_t f32_to_f16_u(float v) {
    uint32_t x; memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exp = (int32_t)((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000U) >> 13));
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <golden.bin> <model.scds2> <shard1.gguf> <spv_dir> [--validate]\n", argv[0]);
        return 1;
    }
    const char *gold_path = argv[1];
    const char *ds2_path  = argv[2];
    const char *gguf_path = argv[3];
    const char *spv_dir   = argv[4];
    bool validate = (argc >= 6 && strcmp(argv[5], "--validate") == 0);

    sc_gguf_index_t *gi = NULL;
    char err[256] = {0};
    if (sc_gguf_load(&gi, gguf_path, "C:\\models\\qwen4-35b-a3b\\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf",
                     false, err, sizeof(err)) != 0) {
        fprintf(stderr, "gguf open failed: %s\n", err);
        return 2;
    }
    const sc_tensor_info_t *t_out = sc_gguf_find_tensor(gi, "output.weight");
    const sc_tensor_info_t *t_emb = sc_gguf_find_tensor(gi, "token_embd.weight");
    if (!t_out || !t_emb) { fprintf(stderr, "missing output/token_embd\n"); return 2; }

    FILE *fp = fopen(gold_path, "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", gold_path); return 2; }
    uint32_t hdr[8];
    if (fread(hdr, 4, 8, fp) != 8 || hdr[0] != 0x47325344U) {
        fprintf(stderr, "bad golden header\n"); return 2;
    }
    const uint32_t H = hdr[2], anc_pos = hdr[3], anc_tok = hdr[4];
    float *h_prev   = (float *)malloc(H * 4);
    float *aux_prev = (float *)malloc(5 * H * 4);
    float *ea       = (float *)malloc(H * 4);
    float *bnd34    = (float *)malloc(3 * H * 4);
    float *bnd38    = (float *)malloc(3 * H * 4);
    uint32_t bnd_v[3];
    float *qsa_k    = (float *)malloc((size_t)5 * anc_pos * 2 * 256 * 4);
    float *qsa_v    = (float *)malloc((size_t)5 * anc_pos * 2 * 256 * 4);
    float *gdn_ssm  = (float *)malloc((size_t)2 * 32 * 128 * 128 * 4);
    float *g_hf     = (float *)malloc(H * 4);
    float *g_hi     = (float *)malloc(7 * H * 4);
    float *g_l0     = (float *)malloc(7 * H * 4);
    float *g_l4     = (float *)malloc(7 * H * 4);
    if (fread(h_prev, 4, H, fp) != H ||
        fread(aux_prev, 4, 5 * H, fp) != 5 * H ||
        fread(ea, 4, H, fp) != H ||
        fread(bnd34, 4, 3 * H, fp) != 3 * H ||
        fread(bnd38, 4, 3 * H, fp) != 3 * H ||
        fread(bnd_v, 4, 3, fp) != 3 ||
        fread(qsa_k, 4, (size_t)5 * anc_pos * 2 * 256, fp) != (size_t)5 * anc_pos * 2 * 256 ||
        fread(qsa_v, 4, (size_t)5 * anc_pos * 2 * 256, fp) != (size_t)5 * anc_pos * 2 * 256 ||
        fread(gdn_ssm, 4, (size_t)2 * 32 * 128 * 128, fp) != (size_t)2 * 32 * 128 * 128 ||
        fread(g_hf, 4, H, fp) != H ||
        fread(g_hi, 4, 7 * H, fp) != 7 * H ||
        fread(g_l0, 4, 7 * H, fp) != 7 * H ||
        fread(g_l4, 4, 7 * H, fp) != 7 * H) {
        fprintf(stderr, "golden short read\n"); return 2;
    }
    fclose(fp);

    sc_vk_config_t vc = { .enable_validation = validate, .prefer_integrated = true };
    sc_vk_ctx_t vk;
    if (!sc_vk_init(&vk, &vc)) { fprintf(stderr, "vk init failed\n"); return 3; }

    sc_ds2_vk_t ds;
    if (sc_ds2_vk_init(&vk, ds2_path, spv_dir, 1024U, &ds, err, sizeof(err)) != 0) {
        fprintf(stderr, "ds2 init failed: %s\n", err); return 3;
    }
    printf("[test_dspine2_gpu] loaded %s dev=%.1f MiB\n", ds2_path, (double)sc_ds2_vk_device_bytes(&ds) / 1048576.0);

    HANDLE hf = CreateFileA(gguf_path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, NULL);
    gguf_emb_ctx_t ec = { hf, t_emb->file_off, (H >> 5U) * 34U, H };
    if (sc_ds2_vk_load_emb_core(&ds, gguf_fetch_emb, &ec, err, sizeof(err)) != 0) {
        fprintf(stderr, "emb_core load failed: %s\n", err); return 3;
    }

    /* Upload target output.weight (Q8_0, 519 MiB) in 4 MiB chunks into DEVICE_LOCAL slab */
    uint64_t lm_bytes = (uint64_t)248320ULL * (H >> 5U) * 34ULL;
    sc_vk_slab_t lm_slab, kv_slab, ssm_slab, tbl_slab;
    sc_vk_slab_alloc(&vk, (lm_bytes + 4095ULL) & ~4095ULL, SC_VK_MEM_DEVICE_LOCAL, 0, &lm_slab);
    for (uint64_t off = 0; off < lm_bytes; off += ds.io_bytes) {
        uint64_t ch = lm_bytes - off; if (ch > ds.io_bytes) ch = ds.io_bytes;
        LARGE_INTEGER li; li.QuadPart = (LONGLONG)(t_out->file_off + off);
        SetFilePointerEx(hf, li, NULL, FILE_BEGIN);
        DWORD got = 0; ReadFile(hf, ds.io_ptr, (DWORD)ch, &got, NULL);
        sc_vk_copy_buffer_sync(&vk, ds.io_slab.buffer, 0, lm_slab.buffer, off, ch);
    }

    /* Upload F16 QSA KV and F32 GDN SSM */
    uint64_t kv_one = (uint64_t)anc_pos * 2ULL * 256ULL * 2ULL;
    sc_vk_slab_alloc(&vk, (10ULL * kv_one + 4095ULL) & ~4095ULL, SC_VK_MEM_DEVICE_LOCAL, 0, &kv_slab);
    uint16_t *kv16 = (uint16_t *)ds.io_ptr;
    for (uint32_t li = 0; li < 5U; ++li) {
        for (size_t i = 0; i < (size_t)anc_pos * 2 * 256; ++i) kv16[i] = f32_to_f16_u(qsa_k[(size_t)li * anc_pos * 512 + i]);
        sc_vk_copy_buffer_sync(&vk, ds.io_slab.buffer, 0, kv_slab.buffer, (uint64_t)li * 2ULL * kv_one, kv_one);
        for (size_t i = 0; i < (size_t)anc_pos * 2 * 256; ++i) kv16[i] = f32_to_f16_u(qsa_v[(size_t)li * anc_pos * 512 + i]);
        sc_vk_copy_buffer_sync(&vk, ds.io_slab.buffer, 0, kv_slab.buffer, (uint64_t)(li * 2U + 1U) * kv_one, kv_one);
    }
    sc_vk_slab_alloc(&vk, 4096ULL, SC_VK_MEM_HOST_CACHED, 0, &tbl_slab);
    uint64_t *tbl_p = (uint64_t *)tbl_slab.mapped;
    for (uint32_t li = 0; li < 5U; ++li) {
        tbl_p[li * 2U]     = kv_slab.bda + (uint64_t)li * 2ULL * kv_one;
        tbl_p[li * 2U + 1U] = kv_slab.bda + (uint64_t)(li * 2U + 1U) * kv_one;
    }

    uint64_t ssm_one = 32ULL * 128ULL * 128ULL * 4ULL;
    sc_vk_slab_alloc(&vk, 2ULL * ssm_one, SC_VK_MEM_DEVICE_LOCAL, 0, &ssm_slab);
    memcpy(ds.io_ptr, gdn_ssm, (size_t)ssm_one);
    sc_vk_copy_buffer_sync(&vk, ds.io_slab.buffer, 0, ssm_slab.buffer, 0, ssm_one);
    memcpy(ds.io_ptr, gdn_ssm + (ssm_one / 4ULL), (size_t)ssm_one);
    sc_vk_copy_buffer_sync(&vk, ds.io_slab.buffer, 0, ssm_slab.buffer, ssm_one, ssm_one);

    sc_ds2_target_view_t tv;
    memset(&tv, 0, sizeof(tv));
    for (uint32_t li = 0; li < 5U; ++li) {
        tv.qsa_k_tbl_bda[li] = tbl_slab.bda + (uint64_t)(li * 2U) * 8ULL;
        tv.qsa_v_tbl_bda[li] = tbl_slab.bda + (uint64_t)(li * 2U + 1U) * 8ULL;
    }
    tv.qsa_n_heads_kv = 2U;
    tv.qsa_kv_mode = 0U;
    tv.gdn_ssm_bda[0] = ssm_slab.bda;
    tv.gdn_ssm_bda[1] = ssm_slab.bda + ssm_one;
    tv.anc_pos = anc_pos;
    tv.valid_prev = 1U;
    tv.h_prev = h_prev;
    tv.aux_prev = aux_prev;
    tv.gdn_bnd34 = bnd34;
    tv.gdn_bnd38 = bnd38;
    tv.gdn_bnd_valid = bnd_v;
    tv.lm_w_bda = lm_slab.bda;
    tv.lm_w_type = SC_TYPE_Q8_0;
    tv.lm_vocab = 248320U;
    tv.fetch_emb = gguf_fetch_emb;
    tv.fetch_user = &ec;

    float *o_hf = (float *)malloc(H * 4);
    float *o_hi = (float *)malloc(7 * H * 4);
    float *o_l0 = (float *)malloc(7 * H * 4);
    float *o_l4 = (float *)malloc(7 * H * 4);
    sc_ds2_debug_dump_t dbg = { o_hf, o_hi, o_l0, o_l4, NULL };
    int32_t out_toks[7] = {0};
    if (sc_ds2_vk_draft_block(&ds, &tv, (int32_t)anc_tok, 7U, 0.0f, out_toks, NULL, NULL, &dbg, err, sizeof(err)) != 0) {
        fprintf(stderr, "draft_block failed: %s\n", err); return 4;
    }
    double c_hf = cosine_sim(o_hf, g_hf, H);
    double c_hi = cosine_sim(o_hi, g_hi, 7 * H);
    double c_l0 = cosine_sim(o_l0, g_l0, 7 * H);
    double c_l4 = cosine_sim(o_l4, g_l4, 7 * H);
    printf("l4_slots=[");
    for (int s = 0; s < 7; ++s) printf("%.5f%s", cosine_sim(o_l4 + s * H, g_l4 + s * H, H), s < 6 ? "," : "]\n");
    printf("cos_hf=%.6f cos_hi=%.6f cos_l0=%.6f cos_l4=%.6f toks=[%d,%d,%d,%d,%d,%d,%d] vk_val=%u/%u\n",
           c_hf, c_hi, c_l0, c_l4,
           out_toks[0], out_toks[1], out_toks[2], out_toks[3], out_toks[4], out_toks[5], out_toks[6],
           vk.validation_errors, vk.validation_warnings);

    int fail = (c_l4 < 0.995 || vk.validation_errors != 0 || vk.validation_warnings != 0) ? 1 : 0;
    printf("%s\n", fail ? "DS2 GPU TEST FAILED" : "DS2 GPU TEST PASSED (0 failures)");

    CloseHandle(hf);
    sc_vk_slab_free(&vk, &lm_slab);
    sc_vk_slab_free(&vk, &kv_slab);
    sc_vk_slab_free(&vk, &ssm_slab);
    sc_vk_slab_free(&vk, &tbl_slab);
    sc_ds2_vk_free(&ds);
    sc_vk_destroy(&vk);
    sc_gguf_free(gi);
    return fail;
}
