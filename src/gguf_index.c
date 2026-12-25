#include "scoria_gguf.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

/* GGUF v3 binary constants */
#define GGUF_MAGIC_U32 0x46554747U /* "GGUF" little-endian */
#define GGUF_VERSION_3 3U

enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12
};

#define SC_RBUF_CAP 65536U

typedef struct {
    FILE    *fp;
    uint8_t *buf;
    size_t   pos;
    size_t   len;
    uint64_t offset;
} sc_reader_t;

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool rd_open(sc_reader_t *r, const char *path, uint64_t *out_fsize) {
    memset(r, 0, sizeof(*r));
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &fad)) return false;
    *out_fsize = ((uint64_t)fad.nFileSizeHigh << 32) | (uint64_t)fad.nFileSizeLow;
#else
    *out_fsize = 0;
#endif
    r->fp = fopen(path, "rb");
    if (!r->fp) return false;
    r->buf = (uint8_t *)malloc(SC_RBUF_CAP);
    if (!r->buf) {
        fclose(r->fp);
        r->fp = NULL;
        return false;
    }
#ifndef _WIN32
    fseek(r->fp, 0, SEEK_END);
    *out_fsize = (uint64_t)ftell(r->fp);
    fseek(r->fp, 0, SEEK_SET);
#endif
    return true;
}

static void rd_close(sc_reader_t *r) {
    if (r->fp) fclose(r->fp);
    free(r->buf);
    memset(r, 0, sizeof(*r));
}

static bool rd_read(sc_reader_t *r, void *dst, size_t n) {
    uint8_t *out = (uint8_t *)dst;
    while (n > 0) {
        size_t avail = r->len - r->pos;
        if (avail == 0) {
            r->len = fread(r->buf, 1, SC_RBUF_CAP, r->fp);
            r->pos = 0;
            avail = r->len;
            if (avail == 0) return false;
        }
        size_t take = n < avail ? n : avail;
        if (out) {
            memcpy(out, r->buf + r->pos, take);
            out += take;
        }
        r->pos += take;
        r->offset += take;
        n -= take;
    }
    return true;
}

static bool rd_skip(sc_reader_t *r, uint64_t n) {
    while (n > 0) {
        size_t avail = r->len - r->pos;
        if (avail == 0) {
            if (n >= SC_RBUF_CAP) {
#ifdef _WIN32
                if (_fseeki64(r->fp, (int64_t)n, SEEK_CUR) != 0) return false;
#else
                if (fseeko(r->fp, (off_t)n, SEEK_CUR) != 0) return false;
#endif
                r->offset += n;
                return true;
            }
            r->len = fread(r->buf, 1, SC_RBUF_CAP, r->fp);
            r->pos = 0;
            avail = r->len;
            if (avail == 0) return false;
        }
        size_t take = n < (uint64_t)avail ? (size_t)n : avail;
        r->pos += take;
        r->offset += take;
        n -= take;
    }
    return true;
}

static bool rd_u16(sc_reader_t *r, uint16_t *v) { return rd_read(r, v, 2); }
static bool rd_u32(sc_reader_t *r, uint32_t *v) { return rd_read(r, v, 4); }
static bool rd_i32(sc_reader_t *r, int32_t  *v) { return rd_read(r, v, 4); }
static bool rd_u64(sc_reader_t *r, uint64_t *v) { return rd_read(r, v, 8); }
static bool rd_f32(sc_reader_t *r, float    *v) { return rd_read(r, v, 4); }

static bool rd_str_trunc(sc_reader_t *r, char *dst, size_t cap) {
    uint64_t slen = 0;
    if (!rd_u64(r, &slen)) return false;
    size_t keep = (cap > 0 && slen < cap - 1) ? (size_t)slen : (cap > 0 ? cap - 1 : 0);
    if (keep > 0 && !rd_read(r, dst, keep)) return false;
    if (cap > 0) dst[keep] = '\0';
    if (slen > keep && !rd_skip(r, slen - keep)) return false;
    return true;
}

static size_t scalar_size(uint32_t vt) {
    switch (vt) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:   return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8;
        default:                return 0;
    }
}

static bool skip_value(sc_reader_t *r, uint32_t vt) {
    size_t sz = scalar_size(vt);
    if (sz > 0) return rd_skip(r, sz);
    if (vt == GGUF_TYPE_STRING) {
        uint64_t slen = 0;
        return rd_u64(r, &slen) && rd_skip(r, slen);
    }
    if (vt == GGUF_TYPE_ARRAY) {
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!rd_u32(r, &elem_type) || !rd_u64(r, &count)) return false;
        size_t esz = scalar_size(elem_type);
        if (esz > 0) return rd_skip(r, count * (uint64_t)esz);
        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_value(r, elem_type)) return false;
        }
        return true;
    }
    return false;
}

static bool rd_uint_as_u32(sc_reader_t *r, uint32_t vt, uint32_t *out) {
    uint8_t  u8  = 0;
    uint16_t u16 = 0;
    uint32_t u32 = 0;
    int32_t  i32 = 0;
    uint64_t u64 = 0;
    switch (vt) {
        case GGUF_TYPE_UINT8:  if (!rd_read(r, &u8, 1)) return false; *out = u8; return true;
        case GGUF_TYPE_UINT16: if (!rd_u16(r, &u16)) return false;    *out = u16; return true;
        case GGUF_TYPE_UINT32: if (!rd_u32(r, &u32)) return false;    *out = u32; return true;
        case GGUF_TYPE_INT32:  if (!rd_i32(r, &i32)) return false;    *out = (uint32_t)i32; return true;
        case GGUF_TYPE_UINT64: if (!rd_u64(r, &u64)) return false;    *out = (uint32_t)u64; return true;
        default:               return false;
    }
}

static bool rd_i32_array(sc_reader_t *r, uint32_t vt, int32_t *dst, uint32_t cap, uint32_t *out_n) {
    if (vt != GGUF_TYPE_ARRAY) return false;
    uint32_t et = 0;
    uint64_t n = 0;
    if (!rd_u32(r, &et) || !rd_u64(r, &n)) return false;
    if (et != GGUF_TYPE_INT32 && et != GGUF_TYPE_UINT32) return false;
    uint32_t keep = (n < cap) ? (uint32_t)n : cap;
    for (uint32_t i = 0; i < keep; ++i) {
        if (!rd_i32(r, &dst[i])) return false;
    }
    if (n > keep && !rd_skip(r, (n - keep) * 4ULL)) return false;
    if (out_n) *out_n = keep;
    return true;
}

static bool rd_u64_array(sc_reader_t *r, uint32_t vt, uint64_t *dst, uint32_t cap) {
    if (vt != GGUF_TYPE_ARRAY) return false;
    uint32_t et = 0;
    uint64_t n = 0;
    if (!rd_u32(r, &et) || !rd_u64(r, &n)) return false;
    if (et != GGUF_TYPE_UINT64 && et != GGUF_TYPE_INT64) return false;
    uint32_t keep = (n < cap) ? (uint32_t)n : cap;
    for (uint32_t i = 0; i < keep; ++i) {
        if (!rd_u64(r, &dst[i])) return false;
    }
    if (n > keep && !rd_skip(r, (n - keep) * 8ULL)) return false;
    return true;
}

static bool rd_bool_array(sc_reader_t *r, uint32_t vt, uint8_t *dst, uint32_t cap) {
    if (vt != GGUF_TYPE_ARRAY) return false;
    uint32_t et = 0;
    uint64_t n = 0;
    if (!rd_u32(r, &et) || !rd_u64(r, &n)) return false;
    if (et == GGUF_TYPE_BOOL) {
        uint32_t keep = (n < cap) ? (uint32_t)n : cap;
        if (keep > 0 && !rd_read(r, dst, keep)) return false;
        if (n > keep && !rd_skip(r, n - keep)) return false;
        return true;
    }
    if (et == GGUF_TYPE_INT32 || et == GGUF_TYPE_UINT32) {
        uint32_t keep = (n < cap) ? (uint32_t)n : cap;
        for (uint32_t i = 0; i < keep; ++i) {
            int32_t v = 0;
            if (!rd_i32(r, &v)) return false;
            dst[i] = (v != 0) ? 1U : 0U;
        }
        if (n > keep && !rd_skip(r, (n - keep) * 4ULL)) return false;
        return true;
    }
    return false;
}

static bool handle_kv(
    sc_reader_t     *r,
    const char      *key,
    uint32_t         vt,
    sc_hparams_t    *hp,
    sc_shard_meta_t *sm,
    uint8_t          shard_id
) {
    /* Split metadata (present on both shards) */
    if (strcmp(key, "split.no") == 0)            return rd_uint_as_u32(r, vt, &sm->split_no);
    if (strcmp(key, "split.count") == 0)         return rd_uint_as_u32(r, vt, &sm->split_count);
    if (strcmp(key, "split.tensors.count") == 0) return rd_uint_as_u32(r, vt, &sm->split_tensors_count);

    if (strcmp(key, "general.alignment") == 0) {
        uint32_t al = 0;
        if (!rd_uint_as_u32(r, vt, &al)) return false;
        hp->alignment = al;
        return true;
    }

    if (shard_id != 0) return skip_value(r, vt);

    if (strcmp(key, "general.architecture") == 0 && vt == GGUF_TYPE_STRING)
        return rd_str_trunc(r, hp->arch, sizeof(hp->arch));

    if (strcmp(key, "qwen4exp.block_count") == 0)                   return rd_uint_as_u32(r, vt, &hp->n_layers);
    if (strcmp(key, "qwen4exp.context_length") == 0)                return rd_uint_as_u32(r, vt, &hp->context_length);
    if (strcmp(key, "qwen4exp.embedding_length") == 0)              return rd_uint_as_u32(r, vt, &hp->hidden_size);
    if (strcmp(key, "qwen4exp.attention.head_count") == 0)          return rd_uint_as_u32(r, vt, &hp->n_heads_q);
    if (strcmp(key, "qwen4exp.attention.head_count_kv") == 0)       return rd_uint_as_u32(r, vt, &hp->n_heads_kv);
    if (strcmp(key, "qwen4exp.attention.key_length") == 0)          return rd_uint_as_u32(r, vt, &hp->key_length);
    if (strcmp(key, "qwen4exp.attention.value_length") == 0)        return rd_uint_as_u32(r, vt, &hp->value_length);
    if (strcmp(key, "qwen4exp.expert_count") == 0)                  return rd_uint_as_u32(r, vt, &hp->n_experts);
    if (strcmp(key, "qwen4exp.expert_used_count") == 0)             return rd_uint_as_u32(r, vt, &hp->n_experts_used);
    if (strcmp(key, "qwen4exp.expert_feed_forward_length") == 0)    return rd_uint_as_u32(r, vt, &hp->moe_ff_dim);
    if (strcmp(key, "qwen4exp.expert_shared_feed_forward_length") == 0)
        return rd_uint_as_u32(r, vt, &hp->shared_ff_dim);
    if (strcmp(key, "qwen4exp.nextn_predict_layers") == 0)          return rd_uint_as_u32(r, vt, &hp->nextn_predict_layers);
    if (strcmp(key, "qwen4exp.full_attention_interval") == 0)       return rd_uint_as_u32(r, vt, &hp->full_attn_interval);
    if (strcmp(key, "qwen4exp.hyper_connection.count") == 0)        return rd_uint_as_u32(r, vt, &hp->hc_count);
    if (strcmp(key, "qwen4exp.hyper_connection.low_rank") == 0)     return rd_uint_as_u32(r, vt, &hp->hc_low_rank);

    if (strcmp(key, "qwen4exp.rope.dimension_count") == 0)          return rd_uint_as_u32(r, vt, &hp->rope_dim);
    if (strcmp(key, "qwen4exp.rope.dimension_sections") == 0)       return rd_i32_array(r, vt, hp->rope_sections, 4, NULL);
    if (strcmp(key, "qwen4exp.rope.freq_base") == 0 && vt == GGUF_TYPE_FLOAT32)
        return rd_f32(r, &hp->rope_freq_base);
    if (strcmp(key, "qwen4exp.attention.layer_norm_rms_epsilon") == 0 && vt == GGUF_TYPE_FLOAT32)
        return rd_f32(r, &hp->rms_eps);

    if (strcmp(key, "qwen4exp.attention.indexer.head_count") == 0)  return rd_uint_as_u32(r, vt, &hp->idx_head_count);
    if (strcmp(key, "qwen4exp.attention.indexer.key_length") == 0)  return rd_uint_as_u32(r, vt, &hp->idx_key_length);
    if (strcmp(key, "qwen4exp.attention.indexer.top_k") == 0)       return rd_uint_as_u32(r, vt, &hp->idx_top_k);

    if (strcmp(key, "qwen4exp.ssm.conv_kernel") == 0)               return rd_uint_as_u32(r, vt, &hp->ssm_conv_kernel);
    if (strcmp(key, "qwen4exp.exl3") == 0) {
        if (vt != GGUF_TYPE_BOOL) return false;
        uint8_t b = 0;
        if (!rd_read(r, &b, 1)) return false;
        hp->is_exl3 = (b != 0);
        return true;
    }
    if (strcmp(key, "qwen4exp.ssm.state_size") == 0)                return rd_uint_as_u32(r, vt, &hp->ssm_state_size);
    if (strcmp(key, "qwen4exp.ssm.group_count") == 0)               return rd_uint_as_u32(r, vt, &hp->ssm_group_count);
    if (strcmp(key, "qwen4exp.ssm.time_step_rank") == 0)            return rd_uint_as_u32(r, vt, &hp->ssm_time_step_rank);
    if (strcmp(key, "qwen4exp.ssm.inner_size") == 0)                return rd_uint_as_u32(r, vt, &hp->ssm_inner_size);

    if (strcmp(key, "qwen4exp.attention.recurrent_layers") == 0)
        return rd_bool_array(r, vt, hp->recurrent_layers, SC_N_LAYERS);
    if (strcmp(key, "qwen4exp.attention.compress_ratios") == 0)
        return rd_i32_array(r, vt, hp->compress_ratios, SC_N_LAYERS, NULL);

    if (strcmp(key, "qwen4exp.ple.layers") == 0)
        return rd_i32_array(r, vt, hp->ple_layers, 4, &hp->n_ple_layers);
    if (strcmp(key, "qwen4exp.ple.ngram_size") == 0)                return rd_uint_as_u32(r, vt, &hp->ple_ngram_size);
    if (strcmp(key, "qwen4exp.ple.heads_per_ngram") == 0)           return rd_uint_as_u32(r, vt, &hp->ple_heads_per_ngram);
    if (strcmp(key, "qwen4exp.ple.conv_kernel") == 0)               return rd_uint_as_u32(r, vt, &hp->ple_conv_kernel);
    if (strcmp(key, "qwen4exp.embedding_length_per_layer_input") == 0)
        return rd_uint_as_u32(r, vt, &hp->ple_dim);
    if (strcmp(key, "qwen4exp.ple.eos_token_id") == 0)              return rd_uint_as_u32(r, vt, &hp->ple_eos_token_id);
    if (strcmp(key, "qwen4exp.ple.image_token_id") == 0)            return rd_uint_as_u32(r, vt, &hp->ple_image_token_id);
    if (strcmp(key, "qwen4exp.ple.layer_multipliers") == 0)
        return rd_u64_array(r, vt, hp->ple_layer_multipliers, SC_PLE_NGRAM_SIZE);
    if (strcmp(key, "qwen4exp.ple.head_offsets") == 0)
        return rd_u64_array(r, vt, hp->ple_head_offsets, SC_PLE_N_HEADS);
    if (strcmp(key, "qwen4exp.ple.head_vocab_sizes") == 0)
        return rd_u64_array(r, vt, hp->ple_head_vocab_sizes, SC_PLE_N_HEADS);

    if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0)            return rd_uint_as_u32(r, vt, &hp->bos_token_id);
    if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0)            return rd_uint_as_u32(r, vt, &hp->eos_token_id);
    if (strcmp(key, "tokenizer.ggml.padding_token_id") == 0)        return rd_uint_as_u32(r, vt, &hp->pad_token_id);

    if (strcmp(key, "tokenizer.ggml.tokens") == 0 && vt == GGUF_TYPE_ARRAY) {
        uint32_t et = 0;
        uint64_t n = 0;
        if (!rd_u32(r, &et) || !rd_u64(r, &n)) return false;
        hp->vocab_size = (uint32_t)n;
        for (uint64_t i = 0; i < n; ++i) {
            if (!skip_value(r, et)) return false;
        }
        return true;
    }

    return skip_value(r, vt);
}

static uint64_t fnv1a_64(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

static bool ht_insert(sc_gguf_index_t *idx, uint32_t t_idx) {
    uint32_t mask = SC_TENSOR_HT_CAP - 1U;
    uint32_t slot = (uint32_t)(fnv1a_64(idx->tensors[t_idx].name) & mask);
    for (uint32_t i = 0; i < SC_TENSOR_HT_CAP; ++i) {
        int16_t cur = idx->ht[slot];
        if (cur < 0) {
            idx->ht[slot] = (int16_t)t_idx;
            return true;
        }
        if (strcmp(idx->tensors[cur].name, idx->tensors[t_idx].name) == 0) return false;
        slot = (slot + 1U) & mask;
    }
    return false;
}

static bool parse_expert_name(const char *name, uint32_t *out_layer, uint32_t *out_proj) {
    if (strncmp(name, "blk.", 4) != 0) return false;
    char *end = NULL;
    unsigned long layer = strtoul(name + 4, &end, 10);
    if (!end || *end != '.' || layer >= SC_N_LAYERS) return false;
    const char *rest = end + 1;
    uint32_t proj = 0;
    if (strcmp(rest, "ffn_gate_exps.weight") == 0)      proj = SC_EXP_GATE;
    else if (strcmp(rest, "ffn_up_exps.weight") == 0)   proj = SC_EXP_UP;
    else if (strcmp(rest, "ffn_down_exps.weight") == 0) proj = SC_EXP_DOWN;
    else return false;
    *out_layer = (uint32_t)layer;
    *out_proj  = proj;
    return true;
}

static bool parse_router_name(const char *name, uint32_t *out_layer) {
    if (strncmp(name, "blk.", 4) != 0) return false;
    char *end = NULL;
    unsigned long layer = strtoul(name + 4, &end, 10);
    if (!end || *end != '.' || layer >= SC_N_LAYERS) return false;
    if (strcmp(end + 1, "ffn_gate_inp.weight") != 0) return false;
    *out_layer = (uint32_t)layer;
    return true;
}

static int parse_shard(
    sc_gguf_index_t *idx,
    const char      *path,
    uint8_t          shard_id,
    bool             header_only,
    char            *err_buf,
    size_t           err_cap
) {
    sc_reader_t r;
    sc_shard_meta_t *sm = &idx->shards[shard_id];
    if (!rd_open(&r, path, &sm->file_size)) {
        set_err(err_buf, err_cap, "failed to open shard %u: %s", shard_id, path);
        return -1;
    }

    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_u32(&r, &magic) || !rd_u32(&r, &version) || !rd_u64(&r, &n_tensors) || !rd_u64(&r, &n_kv)) {
        set_err(err_buf, err_cap, "truncated GGUF header in shard %u", shard_id);
        rd_close(&r);
        return -2;
    }
    if (magic != GGUF_MAGIC_U32 || version != GGUF_VERSION_3) {
        set_err(err_buf, err_cap, "invalid GGUF magic/version in shard %u (0x%08x v%u)", shard_id, magic, version);
        rd_close(&r);
        return -3;
    }
    if (idx->n_tensors + n_tensors > SC_MAX_TENSORS) {
        set_err(err_buf, err_cap, "tensor count exceeds SC_MAX_TENSORS (%u)", SC_MAX_TENSORS);
        rd_close(&r);
        return -4;
    }

    char key[128];
    for (uint64_t i = 0; i < n_kv; ++i) {
        uint32_t vt = 0;
        if (!rd_str_trunc(&r, key, sizeof(key)) || !rd_u32(&r, &vt)) {
            set_err(err_buf, err_cap, "failed reading KV header %llu in shard %u",
                    (unsigned long long)i, shard_id);
            rd_close(&r);
            return -5;
        }
        if (!handle_kv(&r, key, vt, &idx->hp, sm, shard_id)) {
            set_err(err_buf, err_cap, "failed parsing KV '%s' (vt=%u) in shard %u", key, vt, shard_id);
            rd_close(&r);
            return -6;
        }
    }

    uint32_t first_idx = idx->n_tensors;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        sc_tensor_info_t *t = &idx->tensors[idx->n_tensors];
        memset(t, 0, sizeof(*t));
        if (!rd_str_trunc(&r, t->name, sizeof(t->name)) || !rd_u32(&r, &t->n_dims)) {
            set_err(err_buf, err_cap, "failed reading tensor %llu header in shard %u",
                    (unsigned long long)i, shard_id);
            rd_close(&r);
            return -7;
        }
        if (t->n_dims == 0 || t->n_dims > 4) {
            set_err(err_buf, err_cap, "invalid n_dims=%u for '%s'", t->n_dims, t->name);
            rd_close(&r);
            return -8;
        }
        for (uint32_t d = 0; d < t->n_dims; ++d) {
            if (!rd_u64(&r, &t->dims[d])) {
                set_err(err_buf, err_cap, "failed reading dims for '%s'", t->name);
                rd_close(&r);
                return -9;
            }
        }
        if (!rd_u32(&r, &t->ggml_type) || !rd_u64(&r, &t->rel_off)) {
            set_err(err_buf, err_cap, "failed reading type/offset for '%s'", t->name);
            rd_close(&r);
            return -10;
        }
        t->nbytes = sc_tensor_nbytes(t->ggml_type, t->dims, t->n_dims);
        if (t->nbytes == 0) {
            set_err(err_buf, err_cap, "unsupported type %u or bad dims for '%s'", t->ggml_type, t->name);
            rd_close(&r);
            return -11;
        }
        t->shard_id = shard_id;
        if (!ht_insert(idx, idx->n_tensors)) {
            set_err(err_buf, err_cap, "duplicate tensor name '%s'", t->name);
            rd_close(&r);
            return -12;
        }
        idx->n_tensors++;
    }

    uint64_t align = idx->hp.alignment ? idx->hp.alignment : SC_GGUF_DEFAULT_ALIGN;
    sm->data_offset = (r.offset + (align - 1ULL)) & ~(align - 1ULL);
    sm->n_tensors = (uint32_t)n_tensors;
    sm->tensor_data_end = sm->data_offset;
    rd_close(&r);

    /* Finalize absolute file offsets, expert_loc table, and PLE descriptor */
    for (uint32_t i = first_idx; i < idx->n_tensors; ++i) {
        sc_tensor_info_t *t = &idx->tensors[i];
        t->file_off = sm->data_offset + t->rel_off;
        uint64_t end = t->file_off + t->nbytes;
        if (end > sm->tensor_data_end) sm->tensor_data_end = end;

        uint32_t layer = 0, proj = 0;
        if (parse_expert_name(t->name, &layer, &proj)) {
            uint32_t exp_cnt = (t->n_dims == 3) ? (uint32_t)t->dims[2] : 0U;
            bool is_mtp_layer = (idx->hp.nextn_predict_layers > 0U &&
                                 idx->hp.n_layers > idx->hp.nextn_predict_layers &&
                                 layer >= idx->hp.n_layers - idx->hp.nextn_predict_layers);
            uint32_t want_exp = idx->hp.n_experts ? idx->hp.n_experts : SC_N_EXPERTS;
            if (t->n_dims != 3 || exp_cnt == 0U || exp_cnt > SC_N_EXPERTS ||
                exp_cnt < idx->hp.n_experts_used ||
                (!is_mtp_layer && exp_cnt != want_exp) ||
                (t->nbytes % exp_cnt) != 0ULL ||
                (idx->layer_n_experts[layer] != 0U && idx->layer_n_experts[layer] != exp_cnt)) {
                set_err(err_buf, err_cap, "unexpected expert tensor shape '%s'", t->name);
                return -13;
            }
            idx->layer_n_experts[layer] = exp_cnt;
            uint32_t slice_bytes = (uint32_t)(t->nbytes / exp_cnt);
            for (uint32_t e = 0; e < exp_cnt; ++e) {
                uint64_t foff = t->file_off + (uint64_t)e * (uint64_t)slice_bytes;
                idx->expert_loc[layer][e][proj] =
                    sc_make_slice_loc(foff, slice_bytes, shard_id, (uint8_t)t->ggml_type);
            }
            idx->expert_tensors_found++;
        } else if (strcmp(t->name, "per_layer_token_embd.weight") == 0) {
            if (t->n_dims != 2 || t->dims[1] == 0) {
                set_err(err_buf, err_cap, "unexpected PLE tensor shape");
                return -14;
            }
            idx->ple_table.file_off    = t->file_off;
            idx->ple_table.total_bytes = t->nbytes;
            idx->ple_table.n_rows      = t->dims[1];
            idx->ple_table.row_dim     = (uint32_t)t->dims[0];
            idx->ple_table.row_bytes   = (uint32_t)(t->nbytes / t->dims[1]);
            idx->ple_table.shard_id    = shard_id;
            idx->ple_table.ggml_type   = (uint8_t)t->ggml_type;
            idx->ple_table.present     = true;
        }
    }

    if (!header_only && sm->tensor_data_end > sm->file_size) {
        set_err(err_buf, err_cap, "shard %u truncated: need %llu B, file is %llu B",
                shard_id, (unsigned long long)sm->tensor_data_end, (unsigned long long)sm->file_size);
        return -15;
    }

    return 0;
}

int sc_gguf_load(
    sc_gguf_index_t **out_idx,
    const char       *shard1_path,
    const char       *shard2_path,
    bool              header_only,
    char             *err_buf,
    size_t            err_cap
) {
    if (!out_idx || !shard1_path || !shard2_path) {
        set_err(err_buf, err_cap, "invalid arguments to sc_gguf_load");
        return -1;
    }
    *out_idx = NULL;

    sc_gguf_index_t *idx = (sc_gguf_index_t *)calloc(1, sizeof(sc_gguf_index_t));
    if (!idx) {
        set_err(err_buf, err_cap, "out of memory allocating sc_gguf_index_t");
        return -1;
    }
    for (uint32_t i = 0; i < SC_TENSOR_HT_CAP; ++i) idx->ht[i] = -1;
    idx->hp.alignment = SC_GGUF_DEFAULT_ALIGN;

    int rc = parse_shard(idx, shard1_path, 0, header_only, err_buf, err_cap);
    if (rc != 0) {
        free(idx);
        return rc;
    }
    rc = parse_shard(idx, shard2_path, 1, header_only, err_buf, err_cap);
    if (rc != 0) {
        free(idx);
        return rc;
    }

    if (idx->hp.is_exl3) {
        for (uint32_t il = 0; il < idx->hp.n_layers && il < SC_N_LAYERS; ++il) {
            if (idx->layer_n_experts[il] == 0U) idx->layer_n_experts[il] = idx->hp.n_experts;
        }
    }

    for (uint32_t i = 0; i < idx->n_tensors; ++i) {
        uint32_t layer = 0;
        if (parse_router_name(idx->tensors[i].name, &layer)) {
            uint32_t le = idx->layer_n_experts[layer] ? idx->layer_n_experts[layer] : idx->hp.n_experts;
            if (le > 0U && (idx->tensors[i].n_dims < 2U || idx->tensors[i].dims[1] != le)) {
                set_err(err_buf, err_cap, "router '%s' rows (%llu) != layer experts (%u)",
                        idx->tensors[i].name, (unsigned long long)idx->tensors[i].dims[1], le);
                free(idx);
                return -16;
            }
        }
    }

    *out_idx = idx;
    return 0;
}

void sc_gguf_free(sc_gguf_index_t *idx) {
    free(idx);
}

const sc_tensor_info_t *sc_gguf_find_tensor(const sc_gguf_index_t *idx, const char *name) {
    if (!idx || !name) return NULL;
    uint32_t mask = SC_TENSOR_HT_CAP - 1U;
    uint32_t slot = (uint32_t)(fnv1a_64(name) & mask);
    for (uint32_t i = 0; i < SC_TENSOR_HT_CAP; ++i) {
        int16_t cur = idx->ht[slot];
        if (cur < 0) return NULL;
        if (strcmp(idx->tensors[cur].name, name) == 0) return &idx->tensors[cur];
        slot = (slot + 1U) & mask;
    }
    return NULL;
}

sc_slice_loc_t sc_gguf_ple_row_loc(const sc_gguf_index_t *idx, uint32_t row_id) {
    sc_slice_loc_t empty = {0};
    if (!idx || !idx->ple_table.present || (uint64_t)row_id >= idx->ple_table.n_rows) return empty;
    uint64_t foff = idx->ple_table.file_off + (uint64_t)row_id * (uint64_t)idx->ple_table.row_bytes;
    return sc_make_slice_loc(foff, idx->ple_table.row_bytes,
                             idx->ple_table.shard_id, idx->ple_table.ggml_type);
}
