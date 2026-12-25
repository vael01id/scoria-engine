#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include "scoria_http.h"

#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SC_HTTP_MAX_HDR_BYTES   (64U * 1024U)
#define SC_HTTP_MAX_BODY_BYTES  (32U * 1024U * 1024U)
#define SC_HTTP_MAX_JSON_DEPTH  64
#define SC_HTTP_IO_TIMEOUT_MS   30000

/* ========================= Dynamic String Buffer ========================= */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
    bool   oom;
} sb_t;

static void sb_init(sb_t *sb) {
    sb->data = NULL;
    sb->len  = 0;
    sb->cap  = 0;
    sb->oom  = false;
}

static void sb_free(sb_t *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len  = 0;
    sb->cap  = 0;
    sb->oom  = false;
}

static void sb_clear(sb_t *sb) {
    sb->len = 0;
    if (sb->data) sb->data[0] = '\0';
}

static bool sb_reserve(sb_t *sb, size_t add) {
    if (sb->oom) return false;
    if (add > SIZE_MAX - sb->len - 1U) { sb->oom = true; return false; }
    size_t need = sb->len + add + 1U;
    if (need <= sb->cap) return true;
    size_t ncap = sb->cap ? sb->cap : 256U;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2U) { ncap = need; break; }
        ncap *= 2U;
    }
    char *nd = (char *)realloc(sb->data, ncap);
    if (!nd) { sb->oom = true; return false; }
    sb->data = nd;
    sb->cap  = ncap;
    return true;
}

static void sb_append(sb_t *sb, const char *s, size_t n) {
    if (n == 0 || !sb_reserve(sb, n)) return;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sb_append_str(sb_t *sb, const char *s) {
    if (s) sb_append(sb, s, strlen(s));
}

static void sb_append_ch(sb_t *sb, char c) {
    if (!sb_reserve(sb, 1U)) return;
    sb->data[sb->len++] = c;
    sb->data[sb->len] = '\0';
}

static void sb_append_u64(sb_t *sb, uint64_t v) {
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)v);
    if (n > 0) sb_append(sb, tmp, (size_t)n);
}

static void sb_append_i64(sb_t *sb, int64_t v) {
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%lld", (long long)v);
    if (n > 0) sb_append(sb, tmp, (size_t)n);
}

static void sb_append_json_escaped(sb_t *sb, const char *s, size_t n) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  sb_append(sb, "\\\"", 2U); break;
            case '\\': sb_append(sb, "\\\\", 2U); break;
            case '\b': sb_append(sb, "\\b",  2U); break;
            case '\f': sb_append(sb, "\\f",  2U); break;
            case '\n': sb_append(sb, "\\n",  2U); break;
            case '\r': sb_append(sb, "\\r",  2U); break;
            case '\t': sb_append(sb, "\\t",  2U); break;
            default:
                if (c < 0x20U) {
                    char esc[6] = { '\\', 'u', '0', '0', hex[(c >> 4) & 0xFU], hex[c & 0xFU] };
                    sb_append(sb, esc, 6U);
                } else {
                    sb_append_ch(sb, (char)c);
                }
                break;
        }
    }
}

static void sb_append_json_str(sb_t *sb, const char *s, size_t n) {
    sb_append_ch(sb, '"');
    if (s && n > 0) sb_append_json_escaped(sb, s, n);
    sb_append_ch(sb, '"');
}

static char *dup_slice(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1U);
    if (!p) return NULL;
    if (n > 0 && s) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

/* ========================= Multi-Turn Prefix Cache ========================= */

uint64_t sc_prefix_hash_tokens(const int32_t *tokens, size_t n_tokens) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t *p = (const uint8_t *)tokens;
    size_t n_bytes = n_tokens * sizeof(int32_t);
    for (size_t i = 0; i < n_bytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int sc_prefix_cache_init(sc_prefix_cache_t *cache, size_t max_slots,
                         void (*snap_free)(void *ctx, void *snap), void *snap_free_ctx) {
    if (!cache) return -1;
    memset(cache, 0, sizeof(*cache));
    if (max_slots == 0) max_slots = SC_HTTP_DEFAULT_CACHE_SLOTS;
    cache->slots = (sc_prefix_slot_t *)calloc(max_slots, sizeof(sc_prefix_slot_t));
    if (!cache->slots) return -1;
    cache->max_slots     = max_slots;
    cache->snap_free     = snap_free;
    cache->snap_free_ctx = snap_free_ctx;
    return 0;
}

void sc_prefix_cache_free(sc_prefix_cache_t *cache) {
    if (!cache) return;
    if (cache->slots) {
        for (size_t i = 0; i < cache->max_slots; ++i) {
            if (cache->slots[i].engine_snap && cache->snap_free) {
                cache->snap_free(cache->snap_free_ctx, cache->slots[i].engine_snap);
            }
            free(cache->slots[i].prefix_tokens);
        }
        free(cache->slots);
    }
    memset(cache, 0, sizeof(*cache));
}

size_t sc_prefix_cache_lookup(sc_prefix_cache_t *cache,
                              const int32_t *prompt_tokens, size_t n_prompt,
                              void **out_snap) {
    if (out_snap) *out_snap = NULL;
    if (!cache || !cache->slots || !prompt_tokens || n_prompt == 0) return 0;

    size_t best_len = 0;
    size_t best_idx = (size_t)-1;

    for (size_t i = 0; i < cache->max_slots; ++i) {
        const sc_prefix_slot_t *s = &cache->slots[i];
        if (!s->engine_snap || s->n_tokens == 0 || s->n_tokens > n_prompt) continue;
        if (s->n_tokens <= best_len) continue;
        uint64_t h = sc_prefix_hash_tokens(prompt_tokens, s->n_tokens);
        if (h != s->fnv64_hash_prefix) continue;
        if (memcmp(prompt_tokens, s->prefix_tokens, s->n_tokens * sizeof(int32_t)) != 0) continue;
        best_len = s->n_tokens;
        best_idx = i;
    }

    if (best_idx != (size_t)-1) {
        cache->slots[best_idx].last_used_seq = ++cache->seq;
        cache->hits++;
        if (out_snap) *out_snap = cache->slots[best_idx].engine_snap;
        return best_len;
    }

    cache->misses++;
    return 0;
}

int sc_prefix_cache_put(sc_prefix_cache_t *cache,
                        const int32_t *tokens, size_t n_tokens,
                        void *engine_snap) {
    if (!cache || !cache->slots || !tokens || n_tokens == 0 || !engine_snap) {
        if (engine_snap && cache && cache->snap_free) {
            cache->snap_free(cache->snap_free_ctx, engine_snap);
        }
        return -1;
    }

    uint64_t h = sc_prefix_hash_tokens(tokens, n_tokens);

    /* Update in place if same snapshot pointer or identical token prefix exists */
    size_t target = (size_t)-1;
    for (size_t i = 0; i < cache->max_slots; ++i) {
        sc_prefix_slot_t *s = &cache->slots[i];
        if (!s->engine_snap) continue;
        bool same_snap = (s->engine_snap == engine_snap);
        bool same_toks = (s->n_tokens == n_tokens && s->fnv64_hash_prefix == h &&
                          memcmp(s->prefix_tokens, tokens, n_tokens * sizeof(int32_t)) == 0);
        if (same_snap || same_toks) {
            target = i;
            break;
        }
    }

    int32_t *copy = (int32_t *)malloc(n_tokens * sizeof(int32_t));
    if (!copy) {
        if (cache->snap_free) {
            bool owned_by_slot = false;
            for (size_t i = 0; i < cache->max_slots; ++i) {
                if (cache->slots[i].engine_snap == engine_snap) { owned_by_slot = true; break; }
            }
            if (!owned_by_slot) cache->snap_free(cache->snap_free_ctx, engine_snap);
        }
        return -1;
    }
    memcpy(copy, tokens, n_tokens * sizeof(int32_t));

    if (target != (size_t)-1) {
        sc_prefix_slot_t *s = &cache->slots[target];
        if (s->engine_snap && s->engine_snap != engine_snap && cache->snap_free) {
            cache->snap_free(cache->snap_free_ctx, s->engine_snap);
        }
        free(s->prefix_tokens);
        s->prefix_tokens     = copy;
        s->n_tokens          = n_tokens;
        s->fnv64_hash_prefix = h;
        s->engine_snap       = engine_snap;
        s->last_used_seq     = ++cache->seq;
        return 0;
    }

    /* Prefer empty slot */
    for (size_t i = 0; i < cache->max_slots; ++i) {
        if (!cache->slots[i].engine_snap) {
            target = i;
            break;
        }
    }

    /* Evict LRU slot if full (protect long conversation >=512 tok from tiny <256 tok title/helper reqs) */
    if (target == (size_t)-1) {
        target = 0;
        for (size_t i = 1; i < cache->max_slots; ++i) {
            if (cache->slots[i].last_used_seq < cache->slots[target].last_used_seq) {
                target = i;
            }
        }
        sc_prefix_slot_t *v = &cache->slots[target];
        if (n_tokens < 256U && v->n_tokens >= 512U) {
            if (engine_snap && engine_snap != v->engine_snap && cache->snap_free) {
                cache->snap_free(cache->snap_free_ctx, engine_snap);
            }
            free(copy);
            return 0;
        }
        if (v->engine_snap && cache->snap_free) {
            cache->snap_free(cache->snap_free_ctx, v->engine_snap);
        }
        free(v->prefix_tokens);
        cache->evictions++;
    }

    sc_prefix_slot_t *dst = &cache->slots[target];
    dst->prefix_tokens     = copy;
    dst->n_tokens          = n_tokens;
    dst->fnv64_hash_prefix = h;
    dst->engine_snap       = engine_snap;
    dst->last_used_seq     = ++cache->seq;
    return 0;
}

/* ========================= Minimal JSON Parser ========================= */

typedef struct {
    const char *p;
    const char *end;
} jcur_t;

static void j_ws(jcur_t *c) {
    while (c->p < c->end) {
        char ch = *c->p;
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') c->p++;
        else break;
    }
}

static bool j_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        char ch = p[i];
        uint32_t d;
        if (ch >= '0' && ch <= '9') d = (uint32_t)(ch - '0');
        else if (ch >= 'a' && ch <= 'f') d = 10U + (uint32_t)(ch - 'a');
        else if (ch >= 'A' && ch <= 'F') d = 10U + (uint32_t)(ch - 'A');
        else return false;
        v = (v << 4) | d;
    }
    *out = v;
    return true;
}

static void sb_append_utf8(sb_t *sb, uint32_t cp) {
    char buf[4];
    if (cp <= 0x7FU) {
        buf[0] = (char)cp;
        sb_append(sb, buf, 1U);
    } else if (cp <= 0x7FFU) {
        buf[0] = (char)(0xC0U | (cp >> 6));
        buf[1] = (char)(0x80U | (cp & 0x3FU));
        sb_append(sb, buf, 2U);
    } else if (cp <= 0xFFFFU) {
        buf[0] = (char)(0xE0U | (cp >> 12));
        buf[1] = (char)(0x80U | ((cp >> 6) & 0x3FU));
        buf[2] = (char)(0x80U | (cp & 0x3FU));
        sb_append(sb, buf, 3U);
    } else if (cp <= 0x10FFFFU) {
        buf[0] = (char)(0xF0U | (cp >> 18));
        buf[1] = (char)(0x80U | ((cp >> 12) & 0x3FU));
        buf[2] = (char)(0x80U | ((cp >> 6) & 0x3FU));
        buf[3] = (char)(0x80U | (cp & 0x3FU));
        sb_append(sb, buf, 4U);
    }
}

static bool j_parse_string(jcur_t *c, sb_t *out) {
    j_ws(c);
    if (c->p >= c->end || *c->p != '"') return false;
    c->p++;
    if (out) sb_clear(out);

    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p++;
        if (ch == '"') return !out || !out->oom;
        if (ch < 0x20U) return false;
        if (ch != '\\') {
            if (out) sb_append_ch(out, (char)ch);
            continue;
        }
        if (c->p >= c->end) return false;
        char esc = *c->p++;
        switch (esc) {
            case '"':  if (out) sb_append_ch(out, '"');  break;
            case '\\': if (out) sb_append_ch(out, '\\'); break;
            case '/':  if (out) sb_append_ch(out, '/');  break;
            case 'b':  if (out) sb_append_ch(out, '\b'); break;
            case 'f':  if (out) sb_append_ch(out, '\f'); break;
            case 'n':  if (out) sb_append_ch(out, '\n'); break;
            case 'r':  if (out) sb_append_ch(out, '\r'); break;
            case 't':  if (out) sb_append_ch(out, '\t'); break;
            case 'u': {
                if (c->end - c->p < 4) return false;
                uint32_t cp = 0;
                if (!j_hex4(c->p, &cp)) return false;
                c->p += 4;
                if (cp >= 0xD800U && cp <= 0xDBFFU && c->end - c->p >= 6 &&
                    c->p[0] == '\\' && c->p[1] == 'u') {
                    uint32_t lo = 0;
                    if (j_hex4(c->p + 2, &lo) && lo >= 0xDC00U && lo <= 0xDFFFU) {
                        c->p += 6;
                        cp = 0x10000U + ((cp - 0xD800U) << 10) + (lo - 0xDC00U);
                    }
                }
                if (out) sb_append_utf8(out, cp);
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

static bool j_parse_number(jcur_t *c, double *out_val) {
    j_ws(c);
    const char *start = c->p;
    if (c->p < c->end && *c->p == '-') c->p++;
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
    if (*c->p == '0') {
        c->p++;
    } else {
        while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    }
    if (c->p < c->end && *c->p == '.') {
        c->p++;
        if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
        while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    }
    if (c->p < c->end && (*c->p == 'e' || *c->p == 'E')) {
        c->p++;
        if (c->p < c->end && (*c->p == '+' || *c->p == '-')) c->p++;
        if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
        while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
    }
    if (out_val) {
        size_t len = (size_t)(c->p - start);
        char tmp[64];
        if (len >= sizeof(tmp)) return false;
        memcpy(tmp, start, len);
        tmp[len] = '\0';
        *out_val = strtod(tmp, NULL);
    }
    return true;
}

static bool j_skip_value(jcur_t *c, int depth, const char **out_start, size_t *out_len) {
    if (depth > SC_HTTP_MAX_JSON_DEPTH) return false;
    j_ws(c);
    if (c->p >= c->end) return false;
    const char *start = c->p;
    char ch = *c->p;

    if (ch == '"') {
        if (!j_parse_string(c, NULL)) return false;
    } else if (ch == '{') {
        c->p++;
        j_ws(c);
        if (c->p < c->end && *c->p == '}') {
            c->p++;
        } else {
            for (;;) {
                if (!j_parse_string(c, NULL)) return false;
                j_ws(c);
                if (c->p >= c->end || *c->p != ':') return false;
                c->p++;
                if (!j_skip_value(c, depth + 1, NULL, NULL)) return false;
                j_ws(c);
                if (c->p >= c->end) return false;
                if (*c->p == ',') { c->p++; continue; }
                if (*c->p == '}') { c->p++; break; }
                return false;
            }
        }
    } else if (ch == '[') {
        c->p++;
        j_ws(c);
        if (c->p < c->end && *c->p == ']') {
            c->p++;
        } else {
            for (;;) {
                if (!j_skip_value(c, depth + 1, NULL, NULL)) return false;
                j_ws(c);
                if (c->p >= c->end) return false;
                if (*c->p == ',') { c->p++; continue; }
                if (*c->p == ']') { c->p++; break; }
                return false;
            }
        }
    } else if (ch == 't') {
        if (c->end - c->p < 4 || memcmp(c->p, "true", 4) != 0) return false;
        c->p += 4;
    } else if (ch == 'f') {
        if (c->end - c->p < 5 || memcmp(c->p, "false", 5) != 0) return false;
        c->p += 5;
    } else if (ch == 'n') {
        if (c->end - c->p < 4 || memcmp(c->p, "null", 4) != 0) return false;
        c->p += 4;
    } else if (ch == '-' || isdigit((unsigned char)ch)) {
        if (!j_parse_number(c, NULL)) return false;
    } else {
        return false;
    }

    if (out_start) *out_start = start;
    if (out_len)   *out_len   = (size_t)(c->p - start);
    return true;
}

static bool j_is_valid_json_obj_or_arr(const char *s, size_t n) {
    jcur_t c = { s, s + n };
    j_ws(&c);
    if (c.p >= c.end || (*c.p != '{' && *c.p != '[')) return false;
    if (!j_skip_value(&c, 0, NULL, NULL)) return false;
    j_ws(&c);
    return c.p == c.end;
}

/* ========================= Chat Completion Request ========================= */

typedef struct {
    char *id;
    char *name;
    char *arguments;
    bool  args_is_json;
} req_tool_call_t;

typedef struct {
    char            *role;
    char            *content;
    char            *reasoning_content;
    char            *tool_call_id;
    req_tool_call_t *tool_calls;
    size_t           n_tool_calls;
} req_msg_t;

typedef struct {
    req_msg_t       *msgs;
    size_t           n_msgs;
    char           **tools_raw;
    size_t           n_tools;
    sc_chat_params_t params;
    char            *stop_storage[SC_HTTP_MAX_STOP_SEQS];
    char             reasoning_effort[16];
} chat_req_t;

static void chat_req_free(chat_req_t *r) {
    if (!r) return;
    for (size_t i = 0; i < r->n_msgs; ++i) {
        free(r->msgs[i].role);
        free(r->msgs[i].content);
        free(r->msgs[i].reasoning_content);
        free(r->msgs[i].tool_call_id);
        for (size_t k = 0; k < r->msgs[i].n_tool_calls; ++k) {
            free(r->msgs[i].tool_calls[k].id);
            free(r->msgs[i].tool_calls[k].name);
            free(r->msgs[i].tool_calls[k].arguments);
        }
        free(r->msgs[i].tool_calls);
    }
    free(r->msgs);
    for (size_t i = 0; i < r->n_tools; ++i) free(r->tools_raw[i]);
    free(r->tools_raw);
    for (uint32_t i = 0; i < r->params.n_stop && i < SC_HTTP_MAX_STOP_SEQS; ++i) {
        free(r->stop_storage[i]);
    }
    memset(r, 0, sizeof(*r));
}

static bool parse_req_tool_call(jcur_t *c, req_tool_call_t *tc) {
    memset(tc, 0, sizeof(*tc));
    j_ws(c);
    if (c->p >= c->end || *c->p != '{') return false;
    c->p++;
    sb_t key, val;
    sb_init(&key);
    sb_init(&val);
    bool ok = false;

    j_ws(c);
    if (c->p < c->end && *c->p == '}') { c->p++; ok = true; goto done; }

    for (;;) {
        if (!j_parse_string(c, &key)) goto done;
        j_ws(c);
        if (c->p >= c->end || *c->p != ':') goto done;
        c->p++;
        j_ws(c);

        if (key.data && strcmp(key.data, "id") == 0) {
            if (c->p < c->end && *c->p == '"') {
                if (!j_parse_string(c, &val)) goto done;
                free(tc->id);
                tc->id = dup_slice(val.data ? val.data : "", val.len);
            } else if (!j_skip_value(c, 0, NULL, NULL)) goto done;
        } else if (key.data && strcmp(key.data, "function") == 0 && c->p < c->end && *c->p == '{') {
            c->p++;
            j_ws(c);
            if (c->p < c->end && *c->p == '}') {
                c->p++;
            } else {
                sb_t fkey;
                sb_init(&fkey);
                bool fok = false;
                for (;;) {
                    if (!j_parse_string(c, &fkey)) { sb_free(&fkey); goto done; }
                    j_ws(c);
                    if (c->p >= c->end || *c->p != ':') { sb_free(&fkey); goto done; }
                    c->p++;
                    j_ws(c);
                    if (fkey.data && strcmp(fkey.data, "name") == 0) {
                        if (!j_parse_string(c, &val)) { sb_free(&fkey); goto done; }
                        free(tc->name);
                        tc->name = dup_slice(val.data ? val.data : "", val.len);
                    } else if (fkey.data && strcmp(fkey.data, "arguments") == 0) {
                        if (c->p < c->end && *c->p == '"') {
                            if (!j_parse_string(c, &val)) { sb_free(&fkey); goto done; }
                            free(tc->arguments);
                            tc->arguments = dup_slice(val.data ? val.data : "", val.len);
                            tc->args_is_json = tc->arguments &&
                                j_is_valid_json_obj_or_arr(tc->arguments, val.len);
                        } else {
                            const char *rs = NULL; size_t rl = 0;
                            if (!j_skip_value(c, 0, &rs, &rl)) { sb_free(&fkey); goto done; }
                            free(tc->arguments);
                            tc->arguments = dup_slice(rs, rl);
                            tc->args_is_json = true;
                        }
                    } else {
                        if (!j_skip_value(c, 0, NULL, NULL)) { sb_free(&fkey); goto done; }
                    }
                    j_ws(c);
                    if (c->p >= c->end) { sb_free(&fkey); goto done; }
                    if (*c->p == ',') { c->p++; continue; }
                    if (*c->p == '}') { c->p++; fok = true; break; }
                    sb_free(&fkey);
                    goto done;
                }
                sb_free(&fkey);
                if (!fok) goto done;
            }
        } else {
            if (!j_skip_value(c, 0, NULL, NULL)) goto done;
        }

        j_ws(c);
        if (c->p >= c->end) goto done;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; ok = true; break; }
        goto done;
    }

done:
    sb_free(&key);
    sb_free(&val);
    return ok;
}

static bool parse_content_parts(jcur_t *c, sb_t *out) {
    /* Handles OpenAI content array: [{"type":"text","text":"..."}, ...] */
    sb_clear(out);
    if (c->p >= c->end || *c->p != '[') return false;
    c->p++;
    j_ws(c);
    if (c->p < c->end && *c->p == ']') { c->p++; return true; }

    sb_t key, val;
    sb_init(&key);
    sb_init(&val);
    bool ok = false;

    for (;;) {
        j_ws(c);
        if (c->p < c->end && *c->p == '{') {
            c->p++;
            j_ws(c);
            if (c->p < c->end && *c->p == '}') {
                c->p++;
            } else {
                for (;;) {
                    if (!j_parse_string(c, &key)) goto done;
                    j_ws(c);
                    if (c->p >= c->end || *c->p != ':') goto done;
                    c->p++;
                    j_ws(c);
                    if (key.data && strcmp(key.data, "text") == 0 && c->p < c->end && *c->p == '"') {
                        if (!j_parse_string(c, &val)) goto done;
                        if (val.data && val.len > 0) sb_append(out, val.data, val.len);
                    } else {
                        if (!j_skip_value(c, 0, NULL, NULL)) goto done;
                    }
                    j_ws(c);
                    if (c->p >= c->end) goto done;
                    if (*c->p == ',') { c->p++; continue; }
                    if (*c->p == '}') { c->p++; break; }
                    goto done;
                }
            }
        } else {
            if (!j_skip_value(c, 0, NULL, NULL)) goto done;
        }

        j_ws(c);
        if (c->p >= c->end) goto done;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == ']') { c->p++; ok = true; break; }
        goto done;
    }

done:
    sb_free(&key);
    sb_free(&val);
    return ok && !out->oom;
}

static bool parse_req_message(jcur_t *c, req_msg_t *m) {
    memset(m, 0, sizeof(*m));
    j_ws(c);
    if (c->p >= c->end || *c->p != '{') return false;
    c->p++;
    sb_t key, val;
    sb_init(&key);
    sb_init(&val);
    bool ok = false;

    j_ws(c);
    if (c->p < c->end && *c->p == '}') { c->p++; ok = true; goto done; }

    for (;;) {
        if (!j_parse_string(c, &key)) goto done;
        j_ws(c);
        if (c->p >= c->end || *c->p != ':') goto done;
        c->p++;
        j_ws(c);

        if (key.data && strcmp(key.data, "role") == 0) {
            if (!j_parse_string(c, &val)) goto done;
            free(m->role);
            m->role = dup_slice(val.data ? val.data : "", val.len);
        } else if (key.data && strcmp(key.data, "content") == 0) {
            if (c->p < c->end && *c->p == '"') {
                if (!j_parse_string(c, &val)) goto done;
                free(m->content);
                m->content = dup_slice(val.data ? val.data : "", val.len);
            } else if (c->p < c->end && *c->p == '[') {
                if (!parse_content_parts(c, &val)) goto done;
                free(m->content);
                m->content = dup_slice(val.data ? val.data : "", val.len);
            } else if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) {
                c->p += 4;
                free(m->content);
                m->content = NULL;
            } else {
                goto done;
            }
        } else if (key.data && strcmp(key.data, "reasoning_content") == 0) {
            if (c->p < c->end && *c->p == '"') {
                if (!j_parse_string(c, &val)) goto done;
                free(m->reasoning_content);
                m->reasoning_content = dup_slice(val.data ? val.data : "", val.len);
            } else if (!j_skip_value(c, 0, NULL, NULL)) goto done;
        } else if (key.data && strcmp(key.data, "tool_call_id") == 0) {
            if (c->p < c->end && *c->p == '"') {
                if (!j_parse_string(c, &val)) goto done;
                free(m->tool_call_id);
                m->tool_call_id = dup_slice(val.data ? val.data : "", val.len);
            } else if (!j_skip_value(c, 0, NULL, NULL)) goto done;
        } else if (key.data && strcmp(key.data, "tool_calls") == 0 && c->p < c->end && *c->p == '[') {
            c->p++;
            j_ws(c);
            if (c->p < c->end && *c->p == ']') {
                c->p++;
            } else {
                for (;;) {
                    req_tool_call_t *nt = (req_tool_call_t *)realloc(
                        m->tool_calls, (m->n_tool_calls + 1U) * sizeof(req_tool_call_t));
                    if (!nt) goto done;
                    m->tool_calls = nt;
                    memset(&m->tool_calls[m->n_tool_calls], 0, sizeof(req_tool_call_t));
                    m->n_tool_calls++;
                    if (!parse_req_tool_call(c, &m->tool_calls[m->n_tool_calls - 1U])) goto done;
                    j_ws(c);
                    if (c->p >= c->end) goto done;
                    if (*c->p == ',') { c->p++; continue; }
                    if (*c->p == ']') { c->p++; break; }
                    goto done;
                }
            }
        } else {
            if (!j_skip_value(c, 0, NULL, NULL)) goto done;
        }

        j_ws(c);
        if (c->p >= c->end) goto done;
        if (*c->p == ',') { c->p++; continue; }
        if (*c->p == '}') { c->p++; ok = true; break; }
        goto done;
    }

done:
    sb_free(&key);
    sb_free(&val);
    return ok && m->role != NULL;
}

static bool parse_chat_request(const char *body, size_t body_len,
                               int32_t default_max_tokens,
                               float default_repeat_penalty,
                               float default_presence_penalty,
                               chat_req_t *r) {
    memset(r, 0, sizeof(*r));
    r->params.max_tokens       = default_max_tokens;
    r->params.temperature      = 0.7f;
    r->params.top_p            = 0.9f;
    r->params.top_k            = 40;
    r->params.repeat_penalty   = default_repeat_penalty;
    r->params.presence_penalty = default_presence_penalty;
    r->params.stream           = false;

    jcur_t c = { body, body + body_len };
    j_ws(&c);
    if (c.p >= c.end || *c.p != '{') return false;
    c.p++;

    sb_t key, val;
    sb_init(&key);
    sb_init(&val);
    bool ok = false;
    int  enable_thinking = -1;

    j_ws(&c);
    if (c.p < c.end && *c.p == '}') { c.p++; goto done; }

    for (;;) {
        if (!j_parse_string(&c, &key)) goto done;
        j_ws(&c);
        if (c.p >= c.end || *c.p != ':') goto done;
        c.p++;
        j_ws(&c);

        if (key.data && strcmp(key.data, "messages") == 0) {
            if (c.p >= c.end || *c.p != '[') goto done;
            c.p++;
            j_ws(&c);
            if (c.p < c.end && *c.p == ']') {
                c.p++;
            } else {
                for (;;) {
                    req_msg_t *nm = (req_msg_t *)realloc(
                        r->msgs, (r->n_msgs + 1U) * sizeof(req_msg_t));
                    if (!nm) goto done;
                    r->msgs = nm;
                    memset(&r->msgs[r->n_msgs], 0, sizeof(req_msg_t));
                    if (!parse_req_message(&c, &r->msgs[r->n_msgs])) {
                        r->n_msgs++; /* ensure partial allocations freed on error */
                        goto done;
                    }
                    r->n_msgs++;
                    j_ws(&c);
                    if (c.p >= c.end) goto done;
                    if (*c.p == ',') { c.p++; continue; }
                    if (*c.p == ']') { c.p++; break; }
                    goto done;
                }
            }
        } else if (key.data && strcmp(key.data, "tools") == 0) {
            if (c.p < c.end && *c.p == '[') {
                c.p++;
                j_ws(&c);
                if (c.p < c.end && *c.p == ']') {
                    c.p++;
                } else {
                    for (;;) {
                        const char *ts = NULL; size_t tl = 0;
                        if (!j_skip_value(&c, 0, &ts, &tl)) goto done;
                        char **nt = (char **)realloc(
                            r->tools_raw, (r->n_tools + 1U) * sizeof(char *));
                        if (!nt) goto done;
                        r->tools_raw = nt;
                        r->tools_raw[r->n_tools] = dup_slice(ts, tl);
                        if (!r->tools_raw[r->n_tools]) goto done;
                        r->n_tools++;
                        j_ws(&c);
                        if (c.p >= c.end) goto done;
                        if (*c.p == ',') { c.p++; continue; }
                        if (*c.p == ']') { c.p++; break; }
                        goto done;
                    }
                }
            } else if (!j_skip_value(&c, 0, NULL, NULL)) {
                goto done;
            }
        } else if (key.data && (strcmp(key.data, "max_tokens") == 0 ||
                                strcmp(key.data, "max_completion_tokens") == 0)) {
            if (c.end - c.p >= 4 && memcmp(c.p, "null", 4) == 0) {
                c.p += 4;
            } else {
                double dv = 0.0;
                if (!j_parse_number(&c, &dv)) goto done;
                r->params.max_tokens = (dv > 0.0) ? (int32_t)dv : default_max_tokens;
            }
        } else if (key.data && strcmp(key.data, "temperature") == 0) {
            if (c.end - c.p >= 4 && memcmp(c.p, "null", 4) == 0) {
                c.p += 4;
            } else {
                double dv = 0.0;
                if (!j_parse_number(&c, &dv)) goto done;
                r->params.temperature = (float)dv;
            }
        } else if (key.data && strcmp(key.data, "top_p") == 0) {
            if (c.end - c.p >= 4 && memcmp(c.p, "null", 4) == 0) {
                c.p += 4;
            } else {
                double dv = 0.0;
                if (!j_parse_number(&c, &dv)) goto done;
                r->params.top_p = (float)dv;
            }
        } else if (key.data && strcmp(key.data, "top_k") == 0) {
            if (c.end - c.p >= 4 && memcmp(c.p, "null", 4) == 0) {
                c.p += 4;
            } else {
                double dv = 0.0;
                if (!j_parse_number(&c, &dv)) goto done;
                r->params.top_k = (int32_t)dv;
            }
        } else if (key.data && (strcmp(key.data, "repeat_penalty") == 0 ||
                                strcmp(key.data, "repetition_penalty") == 0)) {
            if (c.end - c.p >= 4 && memcmp(c.p, "null", 4) == 0) {
                c.p += 4;
            } else {
                double dv = 0.0;
                if (!j_parse_number(&c, &dv)) goto done;
                r->params.repeat_penalty = (float)dv;
            }
        } else if (key.data && strcmp(key.data, "presence_penalty") == 0) {
            if (c.end - c.p >= 4 && memcmp(c.p, "null", 4) == 0) {
                c.p += 4;
            } else {
                double dv = 0.0;
                if (!j_parse_number(&c, &dv)) goto done;
                r->params.presence_penalty = (float)dv;
            }
        } else if (key.data && strcmp(key.data, "stream") == 0) {
            if (c.end - c.p >= 4 && memcmp(c.p, "true", 4) == 0) {
                c.p += 4;
                r->params.stream = true;
            } else if (c.end - c.p >= 5 && memcmp(c.p, "false", 5) == 0) {
                c.p += 5;
                r->params.stream = false;
            } else {
                goto done;
            }
        } else if (key.data && strcmp(key.data, "stop") == 0) {
            if (c.p < c.end && *c.p == '"') {
                if (!j_parse_string(&c, &val)) goto done;
                if (val.len > 0 && r->params.n_stop < SC_HTTP_MAX_STOP_SEQS) {
                    char *s = dup_slice(val.data, val.len);
                    if (!s) goto done;
                    r->stop_storage[r->params.n_stop] = s;
                    r->params.stop[r->params.n_stop]  = s;
                    r->params.n_stop++;
                }
            } else if (c.p < c.end && *c.p == '[') {
                c.p++;
                j_ws(&c);
                if (c.p < c.end && *c.p == ']') {
                    c.p++;
                } else {
                    for (;;) {
                        if (!j_parse_string(&c, &val)) goto done;
                        if (val.len > 0 && r->params.n_stop < SC_HTTP_MAX_STOP_SEQS) {
                            char *s = dup_slice(val.data, val.len);
                            if (!s) goto done;
                            r->stop_storage[r->params.n_stop] = s;
                            r->params.stop[r->params.n_stop]  = s;
                            r->params.n_stop++;
                        }
                        j_ws(&c);
                        if (c.p >= c.end) goto done;
                        if (*c.p == ',') { c.p++; continue; }
                        if (*c.p == ']') { c.p++; break; }
                        goto done;
                    }
                }
            } else if (c.end - c.p >= 4 && memcmp(c.p, "null", 4) == 0) {
                c.p += 4;
            } else {
                goto done;
            }
        } else if (key.data && strcmp(key.data, "reasoning_effort") == 0) {
            if (c.end - c.p >= 4 && memcmp(c.p, "null", 4) == 0) {
                c.p += 4;
            } else if (j_parse_string(&c, &val)) {
                const char *ev = val.data ? val.data : "";
                if (strcmp(ev, "xhigh") != 0 && strcmp(ev, "high") != 0 &&
                    strcmp(ev, "low") != 0 && strcmp(ev, "off") != 0) goto done;
                snprintf(r->reasoning_effort, sizeof(r->reasoning_effort), "%s", ev);
            } else {
                goto done;
            }
        } else if (key.data && strcmp(key.data, "chat_template_kwargs") == 0) {
            if (c.end - c.p >= 4 && memcmp(c.p, "null", 4) == 0) {
                c.p += 4;
            } else if (c.p < c.end && *c.p == '{') {
                c.p++;
                j_ws(&c);
                if (c.p < c.end && *c.p == '}') {
                    c.p++;
                } else {
                    for (;;) {
                        if (!j_parse_string(&c, &val)) goto done;
                        j_ws(&c);
                        if (c.p >= c.end || *c.p != ':') goto done;
                        c.p++;
                        j_ws(&c);
                        if (val.data && strcmp(val.data, "reasoning_effort") == 0) {
                            if (c.end - c.p >= 4 && memcmp(c.p, "null", 4) == 0) {
                                c.p += 4;
                            } else if (j_parse_string(&c, &val)) {
                                const char *ev = val.data ? val.data : "";
                                if (strcmp(ev, "xhigh") != 0 && strcmp(ev, "high") != 0 &&
                                    strcmp(ev, "low") != 0 && strcmp(ev, "off") != 0) goto done;
                                snprintf(r->reasoning_effort, sizeof(r->reasoning_effort), "%s", ev);
                            } else {
                                goto done;
                            }
                        } else if (val.data && strcmp(val.data, "enable_thinking") == 0) {
                            if (c.end - c.p >= 4 && memcmp(c.p, "null", 4) == 0) {
                                c.p += 4;
                            } else if (c.end - c.p >= 4 && memcmp(c.p, "true", 4) == 0) {
                                c.p += 4;
                                enable_thinking = 1;
                            } else if (c.end - c.p >= 5 && memcmp(c.p, "false", 5) == 0) {
                                c.p += 5;
                                enable_thinking = 0;
                            } else {
                                goto done;
                            }
                        } else {
                            if (!j_skip_value(&c, 0, NULL, NULL)) goto done;
                        }
                        j_ws(&c);
                        if (c.p >= c.end) goto done;
                        if (*c.p == ',') { c.p++; continue; }
                        if (*c.p == '}') { c.p++; break; }
                        goto done;
                    }
                }
            } else {
                goto done;
            }
        } else {
            if (!j_skip_value(&c, 0, NULL, NULL)) goto done;
        }

        j_ws(&c);
        if (c.p >= c.end) goto done;
        if (*c.p == ',') { c.p++; continue; }
        if (*c.p == '}') { c.p++; ok = true; break; }
        goto done;
    }

    if (ok) {
        j_ws(&c);
        if (c.p != c.end || r->n_msgs == 0) ok = false;
    }
    if (ok) {
        if (enable_thinking == 0) {
            if (r->reasoning_effort[0] != '\0' && strcmp(r->reasoning_effort, "off") != 0) {
                ok = false;
            } else {
                snprintf(r->reasoning_effort, sizeof(r->reasoning_effort), "off");
            }
        } else if (enable_thinking == 1) {
            if (strcmp(r->reasoning_effort, "off") == 0) {
                ok = false;
            } else if (r->reasoning_effort[0] == '\0') {
                snprintf(r->reasoning_effort, sizeof(r->reasoning_effort), "high");
            }
        }
    }

done:
    sb_free(&key);
    sb_free(&val);
    if (!ok) chat_req_free(r);
    return ok;
}

/* ========================= Qwen4 ChatML Renderer ========================= */

static bool render_qwen4_chatml(const chat_req_t *r, bool no_think, sb_t *out) {
    sb_clear(out);
    size_t i = 0;
    bool has_sys = (r->n_msgs > 0 && strcmp(r->msgs[0].role, "system") == 0);
    bool has_effort = (r->reasoning_effort[0] != '\0');
    bool gen_no_think = has_effort ? (strcmp(r->reasoning_effort, "off") == 0) : no_think;

    if (has_effort || has_sys || r->n_tools > 0) {
        sb_append_str(out, "<|im_start|>system\n");
        bool sys_written = false;
        if (has_effort) {
            sb_append_str(out, "Reasoning effort is set to ");
            sb_append_str(out, r->reasoning_effort);
            sb_append_ch(out, '.');
            sys_written = true;
        } else if (has_sys) {
            if (r->msgs[0].content && r->msgs[0].content[0] != '\0') {
                sb_append_str(out, r->msgs[0].content);
                sys_written = true;
            }
            i = 1;
        }
        if (r->n_tools > 0) {
            if (sys_written) sb_append_str(out, "\n\n");
            sb_append_str(out,
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>\n");
            for (size_t t = 0; t < r->n_tools; ++t) {
                sb_append_str(out, r->tools_raw[t]);
                sb_append_ch(out, '\n');
            }
            sb_append_str(out,
                "</tools>\n\n"
                "For each function call, return a json object with function name and arguments "
                "within <tool_call></tool_call> XML tags:\n"
                "<tool_call>\n"
                "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
                "</tool_call>");
        }
        sb_append_str(out, "<|im_end|>\n");
    }

    while (i < r->n_msgs) {
        const req_msg_t *m = &r->msgs[i];
        if (strcmp(m->role, "tool") == 0) {
            sb_append_str(out, "<|im_start|>user\n");
            bool first = true;
            while (i < r->n_msgs && strcmp(r->msgs[i].role, "tool") == 0) {
                if (!first) sb_append_ch(out, '\n');
                sb_append_str(out, "<tool_response>\n");
                if (r->msgs[i].content) sb_append_str(out, r->msgs[i].content);
                sb_append_str(out, "\n</tool_response>");
                first = false;
                i++;
            }
            sb_append_str(out, "<|im_end|>\n");
        } else if (strcmp(m->role, "assistant") == 0) {
            /* Official Qwen4 ChatML template always wraps assistant turns with <think>...</think> */
            sb_append_str(out, "<|im_start|>assistant\n<think>");
            if (m->reasoning_content && m->reasoning_content[0] != '\0') {
                sb_append_str(out, m->reasoning_content);
            }
            sb_append_str(out, "</think>");
            bool wrote_body = false;
            if (m->content && m->content[0] != '\0') {
                sb_append_str(out, m->content);
                wrote_body = true;
            }
            for (size_t k = 0; k < m->n_tool_calls; ++k) {
                const req_tool_call_t *tc = &m->tool_calls[k];
                if (wrote_body || k > 0) sb_append_ch(out, '\n');
                sb_append_str(out, "<tool_call>\n{\"name\": ");
                sb_append_json_str(out, tc->name ? tc->name : "",
                                   tc->name ? strlen(tc->name) : 0U);
                sb_append_str(out, ", \"arguments\": ");
                if (tc->arguments && tc->args_is_json) {
                    sb_append_str(out, tc->arguments);
                } else {
                    const char *a = tc->arguments ? tc->arguments : "{}";
                    sb_append_json_str(out, a, strlen(a));
                }
                sb_append_str(out, "}\n</tool_call>");
            }
            sb_append_str(out, "<|im_end|>\n");
            i++;
        } else {
            sb_append_str(out, "<|im_start|>");
            sb_append_str(out, m->role);
            sb_append_ch(out, '\n');
            if (m->content) sb_append_str(out, m->content);
            sb_append_str(out, "<|im_end|>\n");
            i++;
        }
    }

    sb_append_str(out, gen_no_think ? "<|im_start|>assistant\n<think></think>"
                                    : "<|im_start|>assistant\n<think>");
    return !out->oom;
}

/* ========================= Socket I/O Helpers ========================= */

static bool send_all(SOCKET sock, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        size_t rem = len - sent;
        int chunk = (rem > (size_t)INT_MAX) ? INT_MAX : (int)rem;
        int n = send(sock, buf + sent, chunk, 0);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool socket_is_disconnected(SOCKET sock) {
    if (sock == INVALID_SOCKET) return true;
    fd_set rfds, efds;
    FD_ZERO(&rfds);
    FD_ZERO(&efds);
    FD_SET(sock, &rfds);
    FD_SET(sock, &efds);
    struct timeval tv = { 0, 0 };
    int rc = select(0, &rfds, NULL, &efds, &tv);
    if (rc <= 0) return false;
    if (FD_ISSET(sock, &efds)) return true;
    if (FD_ISSET(sock, &rfds)) {
        char b = 0;
        int r = recv(sock, &b, 1, MSG_PEEK);
        if (r == 0) return true; /* peer closed (FIN) */
        if (r == SOCKET_ERROR && WSAGetLastError() != WSAEWOULDBLOCK) return true; /* RST / error */
    }
    return false;
}

static bool send_http_chunk(SOCKET sock, const char *data, size_t len) {
    if (len == 0) return true;
    char hdr[32];
    int hlen = snprintf(hdr, sizeof(hdr), "%zx\r\n", len);
    if (hlen <= 0) return false;
    return send_all(sock, hdr, (size_t)hlen) &&
           send_all(sock, data, len) &&
           send_all(sock, "\r\n", 2U);
}

static void send_json_response(SOCKET sock, int code, const char *status,
                               const char *body, size_t body_len) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "\r\n",
        code, status, body_len);
    if (hlen > 0) {
        if (send_all(sock, hdr, (size_t)hlen) && body_len > 0) {
            (void)send_all(sock, body, body_len);
        }
    }
}

static void send_error_json(SOCKET sock, int code, const char *status, const char *msg) {
    sb_t sb;
    sb_init(&sb);
    sb_append_str(&sb, "{\"error\":{\"message\":");
    sb_append_json_str(&sb, msg, strlen(msg));
    sb_append_str(&sb, ",\"type\":\"invalid_request_error\"}}");
    if (!sb.oom && sb.data) send_json_response(sock, code, status, sb.data, sb.len);
    sb_free(&sb);
}

/* ========================= Server Struct ========================= */

struct sc_http_server {
    SOCKET             listen_sock;
    uint16_t           bound_port;
    char               bind_addr[64];
    char               model_name[128];
    int32_t            default_max_tokens;
    float              default_repeat_penalty;
    float              default_presence_penalty;
    int32_t            eos_token_id;
    bool               no_think;
    volatile LONG      stop_flag;
    volatile int32_t  *external_stop_flag;
    bool               wsa_started;
    uint64_t           req_seq;
    sc_http_engine_cb_t cb;
    sc_prefix_cache_t  cache;
    CRITICAL_SECTION   cache_lock;
};

/* ========================= Streaming <think> / <tool_call> Parser ========================= */

typedef enum {
    PARSE_TEXT = 0,
    PARSE_THINK = 1,
    PARSE_TOOL_CALL = 2
} parse_state_t;

typedef struct {
    char *id;
    char *name;
    char *arguments;
} parsed_tool_call_t;

typedef struct {
    sc_http_server_t       *srv;
    SOCKET                  sock;
    const sc_chat_params_t *params;
    char                    resp_id[64];
    uint64_t                req_num;
    int64_t                 created;
    size_t                  n_prompt_tokens;
    size_t                  n_completion_tokens;
    int32_t                *gen_tokens;
    size_t                  gen_cap;

    bool                    stream_hdr_sent;
    bool                    client_err;
    bool                    stalled;
    bool                    hit_eos;
    bool                    hit_stop;
    bool                    hit_length;
    ULONGLONG               last_progress_ms;
    ULONGLONG               stall_timeout_ms;

    sb_t                    stop_buf;
    size_t                  max_stop_len;

    parse_state_t           state;
    char                    pend[16];
    size_t                  pend_len;
    sb_t                    tool_buf;

    char                    utf8_text[4];
    size_t                  utf8_text_len;
    char                    utf8_think[4];
    size_t                  utf8_think_len;
    sb_t                    delta_text;
    sb_t                    delta_think;

    sb_t                    acc_text;
    sb_t                    acc_think;
    parsed_tool_call_t     *tool_calls;
    size_t                  n_tool_calls;
    size_t                  cap_tool_calls;
} gen_ctx_t;

static void gen_ctx_free(gen_ctx_t *gc) {
    free(gc->gen_tokens);
    sb_free(&gc->stop_buf);
    sb_free(&gc->tool_buf);
    sb_free(&gc->delta_text);
    sb_free(&gc->delta_think);
    sb_free(&gc->acc_text);
    sb_free(&gc->acc_think);
    for (size_t i = 0; i < gc->n_tool_calls; ++i) {
        free(gc->tool_calls[i].id);
        free(gc->tool_calls[i].name);
        free(gc->tool_calls[i].arguments);
    }
    free(gc->tool_calls);
}

static size_t utf8_complete_prefix(const char *s, size_t n) {
    if (n == 0) return 0;
    size_t back = 0;
    while (back < n && back < 3U && (((unsigned char)s[n - 1U - back]) & 0xC0U) == 0x80U) {
        back++;
    }
    size_t pos = n - 1U - back;
    unsigned char b0 = (unsigned char)s[pos];
    size_t need = 1U;
    if ((b0 & 0x80U) == 0x00U)      need = 1U;
    else if ((b0 & 0xE0U) == 0xC0U) need = 2U;
    else if ((b0 & 0xF0U) == 0xE0U) need = 3U;
    else if ((b0 & 0xF8U) == 0xF0U) need = 4U;
    else                            return n; /* invalid lead byte: don't stall */
    return (n - pos < need) ? pos : n;
}

static bool sse_send_chunk(gen_ctx_t *gc, const char *json, size_t json_len) {
    if (gc->client_err) return false;
    sb_t frame;
    sb_init(&frame);
    sb_append_str(&frame, "data: ");
    sb_append(&frame, json, json_len);
    sb_append_str(&frame, "\n\n");
    bool ok = !frame.oom && send_http_chunk(gc->sock, frame.data, frame.len);
    sb_free(&frame);
    if (!ok) gc->client_err = true;
    return ok;
}

static void sse_start_if_needed(gen_ctx_t *gc) {
    if (!gc->params->stream || gc->stream_hdr_sent || gc->client_err) return;
    static const char hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "\r\n";
    if (!send_all(gc->sock, hdr, sizeof(hdr) - 1U)) {
        gc->client_err = true;
        return;
    }
    gc->stream_hdr_sent = true;

    sb_t j;
    sb_init(&j);
    sb_append_str(&j, "{\"id\":");
    sb_append_json_str(&j, gc->resp_id, strlen(gc->resp_id));
    sb_append_str(&j, ",\"object\":\"chat.completion.chunk\",\"created\":");
    sb_append_i64(&j, gc->created);
    sb_append_str(&j, ",\"model\":");
    sb_append_json_str(&j, gc->srv->model_name, strlen(gc->srv->model_name));
    sb_append_str(&j, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}");
    if (!j.oom) (void)sse_send_chunk(gc, j.data, j.len);
    sb_free(&j);
}

static void flush_delta_channel(gen_ctx_t *gc, bool is_think, bool flush_all_utf8) {
    sb_t   *delta = is_think ? &gc->delta_think : &gc->delta_text;
    char   *hold  = is_think ? gc->utf8_think   : gc->utf8_text;
    size_t *hlen  = is_think ? &gc->utf8_think_len : &gc->utf8_text_len;

    if (delta->len == 0 && (!flush_all_utf8 || *hlen == 0)) return;

    sb_t comb;
    sb_init(&comb);
    if (*hlen > 0) sb_append(&comb, hold, *hlen);
    if (delta->len > 0) sb_append(&comb, delta->data, delta->len);
    sb_clear(delta);
    *hlen = 0;

    if (comb.oom || comb.len == 0) { sb_free(&comb); return; }

    size_t emit_len = flush_all_utf8 ? comb.len : utf8_complete_prefix(comb.data, comb.len);
    size_t rem = comb.len - emit_len;
    if (rem > 0 && rem <= 4U) {
        memcpy(hold, comb.data + emit_len, rem);
        *hlen = rem;
    }

    if (emit_len > 0) {
        if (gc->params->stream) {
            sse_start_if_needed(gc);
            sb_t j;
            sb_init(&j);
            sb_append_str(&j, "{\"id\":");
            sb_append_json_str(&j, gc->resp_id, strlen(gc->resp_id));
            sb_append_str(&j, ",\"object\":\"chat.completion.chunk\",\"created\":");
            sb_append_i64(&j, gc->created);
            sb_append_str(&j, ",\"model\":");
            sb_append_json_str(&j, gc->srv->model_name, strlen(gc->srv->model_name));
            sb_append_str(&j, is_think
                ? ",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":"
                : ",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
            sb_append_json_str(&j, comb.data, emit_len);
            sb_append_str(&j, "},\"finish_reason\":null}]}");
            if (!j.oom) (void)sse_send_chunk(gc, j.data, j.len);
            sb_free(&j);
        } else {
            sb_append(is_think ? &gc->acc_think : &gc->acc_text, comb.data, emit_len);
        }
    }

    sb_free(&comb);
}

static bool parse_tool_call_payload(const char *raw, size_t raw_len,
                                    char **out_name, char **out_args) {
    *out_name = NULL;
    *out_args = NULL;
    jcur_t c = { raw, raw + raw_len };
    j_ws(&c);
    if (c.p >= c.end || *c.p != '{') return false;
    c.p++;

    sb_t key, val;
    sb_init(&key);
    sb_init(&val);
    bool ok = false;

    j_ws(&c);
    if (c.p < c.end && *c.p == '}') { c.p++; goto done; }

    for (;;) {
        if (!j_parse_string(&c, &key)) goto done;
        j_ws(&c);
        if (c.p >= c.end || *c.p != ':') goto done;
        c.p++;
        j_ws(&c);

        if (key.data && strcmp(key.data, "name") == 0) {
            if (!j_parse_string(&c, &val)) goto done;
            free(*out_name);
            *out_name = dup_slice(val.data ? val.data : "", val.len);
        } else if (key.data && strcmp(key.data, "arguments") == 0) {
            if (c.p < c.end && *c.p == '"') {
                if (!j_parse_string(&c, &val)) goto done;
                free(*out_args);
                *out_args = dup_slice(val.data ? val.data : "", val.len);
            } else {
                const char *rs = NULL; size_t rl = 0;
                if (!j_skip_value(&c, 0, &rs, &rl)) goto done;
                free(*out_args);
                *out_args = dup_slice(rs, rl);
            }
        } else {
            if (!j_skip_value(&c, 0, NULL, NULL)) goto done;
        }

        j_ws(&c);
        if (c.p >= c.end) goto done;
        if (*c.p == ',') { c.p++; continue; }
        if (*c.p == '}') { c.p++; ok = true; break; }
        goto done;
    }

done:
    sb_free(&key);
    sb_free(&val);
    if (!ok || !*out_name || (*out_name)[0] == '\0') {
        free(*out_name); *out_name = NULL;
        free(*out_args); *out_args = NULL;
        return false;
    }
    if (!*out_args) *out_args = dup_slice("{}", 2U);
    return *out_args != NULL;
}

static bool is_json_primitive_or_container(const char *s, size_t n) {
    if (n == 0) return false;
    if ((n == 4 && memcmp(s, "true", 4) == 0) ||
        (n == 5 && memcmp(s, "false", 5) == 0) ||
        (n == 4 && memcmp(s, "null", 4) == 0)) return true;
    if ((s[0] == '{' && s[n - 1] == '}') || (s[0] == '[' && s[n - 1] == ']')) return true;
    size_t i = (s[0] == '-') ? 1U : 0U;
    if (i >= n || s[i] < '0' || s[i] > '9') return false;
    bool dot = false;
    for (; i < n; ++i) {
        if (s[i] >= '0' && s[i] <= '9') continue;
        if (s[i] == '.' && !dot) { dot = true; continue; }
        return false;
    }
    return true;
}

static bool parse_qwen4_xml_tool_call(const char *raw, size_t raw_len,
                                      char **out_name, char **out_args) {
    const char *p = raw, *end = raw + raw_len;
    const char *fn = NULL;
    for (const char *q = p; q + 10 <= end; ++q) {
        if (memcmp(q, "<function=", 10) == 0) { fn = q + 10; break; }
    }
    if (!fn) return false;
    const char *fn_gt = memchr(fn, '>', (size_t)(end - fn));
    if (!fn_gt || fn_gt == fn) return false;
    const char *ns = fn, *ne = fn_gt;
    while (ns < ne && (*ns == ' ' || *ns == '\t' || *ns == '\r' || *ns == '\n')) ns++;
    while (ne > ns && (ne[-1] == ' ' || ne[-1] == '\t' || ne[-1] == '\r' || ne[-1] == '\n')) ne--;
    if (ns == ne) return false;

    sb_t jb;
    sb_init(&jb);
    sb_append_ch(&jb, '{');
    size_t n_params = 0;
    const char *cur = fn_gt + 1;
    while (cur + 11 <= end) {
        const char *pk = NULL;
        for (const char *q = cur; q + 11 <= end; ++q) {
            if (memcmp(q, "<parameter=", 11) == 0) { pk = q + 11; break; }
        }
        if (!pk) break;
        const char *pk_gt = memchr(pk, '>', (size_t)(end - pk));
        if (!pk_gt) break;
        const char *ks = pk, *ke = pk_gt;
        while (ks < ke && (*ks == ' ' || *ks == '\t' || *ks == '\r' || *ks == '\n')) ks++;
        while (ke > ks && (ke[-1] == ' ' || ke[-1] == '\t' || ke[-1] == '\r' || ke[-1] == '\n')) ke--;
        const char *vs = pk_gt + 1;
        const char *ve = NULL;
        for (const char *q = vs; q + 12 <= end; ++q) {
            if (memcmp(q, "</parameter>", 12) == 0) { ve = q; break; }
        }
        if (!ve) break;
        if (vs < ve && (*vs == '\r' || *vs == '\n')) {
            if (*vs == '\r' && vs + 1 < ve && vs[1] == '\n') vs += 2;
            else vs++;
        }
        if (ve > vs && (ve[-1] == '\n' || ve[-1] == '\r')) {
            if (ve[-1] == '\n' && ve - 1 > vs && ve[-2] == '\r') ve -= 2;
            else ve--;
        }
        if (n_params > 0) sb_append_ch(&jb, ',');
        sb_append_json_str(&jb, ks, (size_t)(ke - ks));
        sb_append_ch(&jb, ':');
        const char *ts = vs, *te = ve;
        while (ts < te && (*ts == ' ' || *ts == '\t')) ts++;
        while (te > ts && (te[-1] == ' ' || te[-1] == '\t')) te--;
        if (is_json_primitive_or_container(ts, (size_t)(te - ts))) {
            sb_append(&jb, ts, (size_t)(te - ts));
        } else {
            sb_append_json_str(&jb, vs, (size_t)(ve - vs));
        }
        n_params++;
        cur = ve + 12;
    }
    sb_append_ch(&jb, '}');
    if (jb.oom) { sb_free(&jb); return false; }
    *out_name = dup_slice(ns, (size_t)(ne - ns));
    *out_args = dup_slice(jb.data, jb.len);
    sb_free(&jb);
    if (!*out_name || !*out_args) {
        free(*out_name); *out_name = NULL;
        free(*out_args); *out_args = NULL;
        return false;
    }
    return true;
}

static bool try_emit_parsed_tool_call(gen_ctx_t *gc, const char *raw, size_t raw_len) {
    char *name = NULL, *args = NULL;
    if (!parse_tool_call_payload(raw, raw_len, &name, &args) &&
        !parse_qwen4_xml_tool_call(raw, raw_len, &name, &args)) {
        return false;
    }

    char id_buf[48];
    size_t idx = gc->n_tool_calls;
    snprintf(id_buf, sizeof(id_buf), "call_%llu_%zu",
             (unsigned long long)gc->req_num, idx);

    if (gc->n_tool_calls == gc->cap_tool_calls) {
        size_t ncap = gc->cap_tool_calls ? gc->cap_tool_calls * 2U : 4U;
        parsed_tool_call_t *nt = (parsed_tool_call_t *)realloc(
            gc->tool_calls, ncap * sizeof(parsed_tool_call_t));
        if (!nt) { free(name); free(args); return false; }
        gc->tool_calls = nt;
        gc->cap_tool_calls = ncap;
    }

    char *id_copy = dup_slice(id_buf, strlen(id_buf));
    if (!id_copy) { free(name); free(args); return false; }
    gc->tool_calls[idx].id        = id_copy;
    gc->tool_calls[idx].name      = name;
    gc->tool_calls[idx].arguments = args;
    gc->n_tool_calls++;

    if (gc->params->stream) {
        sse_start_if_needed(gc);
        sb_t j;
        sb_init(&j);
        sb_append_str(&j, "{\"id\":");
        sb_append_json_str(&j, gc->resp_id, strlen(gc->resp_id));
        sb_append_str(&j, ",\"object\":\"chat.completion.chunk\",\"created\":");
        sb_append_i64(&j, gc->created);
        sb_append_str(&j, ",\"model\":");
        sb_append_json_str(&j, gc->srv->model_name, strlen(gc->srv->model_name));
        sb_append_str(&j, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":");
        sb_append_u64(&j, (uint64_t)idx);
        sb_append_str(&j, ",\"id\":");
        sb_append_json_str(&j, id_copy, strlen(id_copy));
        sb_append_str(&j, ",\"type\":\"function\",\"function\":{\"name\":");
        sb_append_json_str(&j, name, strlen(name));
        sb_append_str(&j, ",\"arguments\":");
        sb_append_json_str(&j, args, strlen(args));
        sb_append_str(&j, "}}]},\"finish_reason\":null}]}");
        if (!j.oom) (void)sse_send_chunk(gc, j.data, j.len);
        sb_free(&j);
    }
    return true;
}

static void emit_parsed_tool_call(gen_ctx_t *gc, const char *raw, size_t raw_len) {
    if (!try_emit_parsed_tool_call(gc, raw, raw_len)) {
        /* Fallback: preserve unparseable payload as content instead of dropping it */
        sb_append_str(&gc->delta_text, "<tool_call>");
        sb_append(&gc->delta_text, raw, raw_len);
        sb_append_str(&gc->delta_text, "</tool_call>");
        flush_delta_channel(gc, false, false);
    }
}

static bool is_prefix_of(const char *pend, size_t n, const char *tag, size_t tlen) {
    return n <= tlen && memcmp(pend, tag, n) == 0;
}

static void parser_feed(gen_ctx_t *gc, const char *s, size_t n) {
    static const char TAG_THINK_OPEN[]  = "<think>";
    static const char TAG_THINK_CLOSE[] = "</think>";
    static const char TAG_TOOL_OPEN[]   = "<tool_call>";
    static const char TAG_TOOL_CLOSE[]  = "</tool_call>";

    const size_t L_TO = sizeof(TAG_THINK_OPEN) - 1U;
    const size_t L_TC = sizeof(TAG_THINK_CLOSE) - 1U;
    const size_t L_FO = sizeof(TAG_TOOL_OPEN) - 1U;
    const size_t L_FC = sizeof(TAG_TOOL_CLOSE) - 1U;

    for (size_t i = 0; i < n; ++i) {
        gc->pend[gc->pend_len++] = s[i];

        while (gc->pend_len > 0) {
            if (gc->state == PARSE_TEXT) {
                if (gc->pend_len == L_TO && memcmp(gc->pend, TAG_THINK_OPEN, L_TO) == 0) {
                    flush_delta_channel(gc, false, true);
                    gc->pend_len = 0;
                    gc->state = PARSE_THINK;
                    break;
                }
                if (gc->pend_len == L_FO && memcmp(gc->pend, TAG_TOOL_OPEN, L_FO) == 0) {
                    flush_delta_channel(gc, false, true);
                    gc->pend_len = 0;
                    sb_clear(&gc->tool_buf);
                    gc->state = PARSE_TOOL_CALL;
                    break;
                }
                if (is_prefix_of(gc->pend, gc->pend_len, TAG_THINK_OPEN, L_TO) ||
                    is_prefix_of(gc->pend, gc->pend_len, TAG_TOOL_OPEN, L_FO)) {
                    break;
                }
                sb_append_ch(&gc->delta_text, gc->pend[0]);
                memmove(gc->pend, gc->pend + 1, --gc->pend_len);
            } else if (gc->state == PARSE_THINK) {
                if (gc->pend_len == L_TC && memcmp(gc->pend, TAG_THINK_CLOSE, L_TC) == 0) {
                    flush_delta_channel(gc, true, true);
                    gc->pend_len = 0;
                    gc->state = PARSE_TEXT;
                    break;
                }
                if (is_prefix_of(gc->pend, gc->pend_len, TAG_THINK_CLOSE, L_TC)) {
                    break;
                }
                sb_append_ch(&gc->delta_think, gc->pend[0]);
                memmove(gc->pend, gc->pend + 1, --gc->pend_len);
            } else { /* PARSE_TOOL_CALL */
                if (gc->pend_len == L_FC && memcmp(gc->pend, TAG_TOOL_CLOSE, L_FC) == 0) {
                    gc->pend_len = 0;
                    gc->state = PARSE_TEXT;
                    emit_parsed_tool_call(gc, gc->tool_buf.data ? gc->tool_buf.data : "",
                                          gc->tool_buf.len);
                    sb_clear(&gc->tool_buf);
                    break;
                }
                if (is_prefix_of(gc->pend, gc->pend_len, TAG_TOOL_CLOSE, L_FC)) {
                    break;
                }
                sb_append_ch(&gc->tool_buf, gc->pend[0]);
                memmove(gc->pend, gc->pend + 1, --gc->pend_len);
            }
        }
    }
}

static void parser_finish(gen_ctx_t *gc) {
    /* Flush any buffered stop-sequence holdback */
    if (gc->stop_buf.len > 0 && !gc->hit_stop) {
        parser_feed(gc, gc->stop_buf.data, gc->stop_buf.len);
        sb_clear(&gc->stop_buf);
    }

    if (gc->pend_len > 0) {
        if (gc->state == PARSE_TEXT) {
            sb_append(&gc->delta_text, gc->pend, gc->pend_len);
        } else if (gc->state == PARSE_THINK) {
            sb_append(&gc->delta_think, gc->pend, gc->pend_len);
        } else {
            sb_append(&gc->tool_buf, gc->pend, gc->pend_len);
        }
        gc->pend_len = 0;
    }

    if (gc->state == PARSE_TOOL_CALL && gc->tool_buf.len > 0) {
        /* Salvage complete JSON/XML tool call when closing tag was omitted or stripped by stop */
        if (gc->hit_length || !try_emit_parsed_tool_call(gc, gc->tool_buf.data, gc->tool_buf.len)) {
            sb_append_str(&gc->delta_text, "<tool_call>");
            sb_append(&gc->delta_text, gc->tool_buf.data, gc->tool_buf.len);
        }
        sb_clear(&gc->tool_buf);
        gc->state = PARSE_TEXT;
    }

    flush_delta_channel(gc, true, true);
    flush_delta_channel(gc, false, true);
}

static void feed_with_stop_filter(gen_ctx_t *gc, const char *piece, size_t len) {
    if (len == 0) return;
    if (gc->params->n_stop == 0) {
        parser_feed(gc, piece, len);
        return;
    }

    sb_append(&gc->stop_buf, piece, len);
    if (gc->stop_buf.oom) return;

    /* Find earliest stop sequence match */
    size_t best_pos = SIZE_MAX;
    for (uint32_t i = 0; i < gc->params->n_stop; ++i) {
        const char *st = gc->params->stop[i];
        if (!st || st[0] == '\0') continue;
        const char *hit = strstr(gc->stop_buf.data, st);
        if (hit) {
            size_t pos = (size_t)(hit - gc->stop_buf.data);
            if (pos < best_pos) best_pos = pos;
        }
    }

    if (best_pos != SIZE_MAX) {
        if (best_pos > 0) parser_feed(gc, gc->stop_buf.data, best_pos);
        sb_clear(&gc->stop_buf);
        gc->hit_stop = true;
        return;
    }

    size_t keep = gc->max_stop_len > 1U ? gc->max_stop_len - 1U : 0U;
    if (gc->stop_buf.len > keep) {
        size_t safe = gc->stop_buf.len - keep;
        parser_feed(gc, gc->stop_buf.data, safe);
        memmove(gc->stop_buf.data, gc->stop_buf.data + safe, keep);
        gc->stop_buf.len = keep;
        gc->stop_buf.data[keep] = '\0';
    }
}

static bool server_token_emit(void *vctx, int32_t token_id,
                              const char *piece, size_t piece_len) {
    gen_ctx_t *gc = (gen_ctx_t *)vctx;
    if (gc->client_err || gc->hit_eos || gc->hit_stop || gc->hit_length) return false;
    if (InterlockedCompareExchange((volatile LONG *)&gc->srv->stop_flag, 0, 0) != 0 ||
        (gc->srv->external_stop_flag && *gc->srv->external_stop_flag != 0) ||
        socket_is_disconnected(gc->sock)) {
        gc->client_err = true;
        return false;
    }
    ULONGLONG now_ms = GetTickCount64();
    if (gc->stall_timeout_ms > 0ULL && now_ms - gc->last_progress_ms > gc->stall_timeout_ms) {
        fprintf(stderr, "[scoria http] req#%llu stall watchdog tripped (%llums > %llums)\n",
                (unsigned long long)gc->req_num,
                (unsigned long long)(now_ms - gc->last_progress_ms),
                (unsigned long long)gc->stall_timeout_ms);
        gc->stalled    = true;
        gc->client_err = true;
        return false;
    }
    gc->last_progress_ms = now_ms;
    if (token_id < 0) return true; /* cancel-poll sentinel during chunked prefill */

    if (gc->srv->eos_token_id > 0 && token_id == gc->srv->eos_token_id) {
        gc->hit_eos = true;
        return false;
    }
    if (gc->params->max_tokens > 0 &&
        (int32_t)gc->n_completion_tokens >= gc->params->max_tokens) {
        gc->hit_length = true;
        return false;
    }

    if (gc->n_completion_tokens == gc->gen_cap) {
        size_t ncap = gc->gen_cap ? gc->gen_cap * 2U : 256U;
        int32_t *ng = (int32_t *)realloc(gc->gen_tokens, ncap * sizeof(int32_t));
        if (ng) {
            gc->gen_tokens = ng;
            gc->gen_cap = ncap;
        }
    }
    if (gc->n_completion_tokens < gc->gen_cap) {
        gc->gen_tokens[gc->n_completion_tokens] = token_id;
    }
    gc->n_completion_tokens++;

    char  stack_dec[256];
    char *heap_dec = NULL;
    const char *txt = piece;
    size_t txt_len  = piece_len;

    if (!txt && gc->srv->cb.on_decode) {
        int rc = gc->srv->cb.on_decode(gc->srv->cb.ctx, &token_id, 1U,
                                       stack_dec, sizeof(stack_dec));
        if (rc >= 0) {
            txt = stack_dec;
            txt_len = (size_t)rc;
        } else if (rc != INT32_MIN) {
            size_t need = (size_t)(-(int64_t)rc) + 1U;
            heap_dec = (char *)malloc(need);
            if (heap_dec) {
                int rc2 = gc->srv->cb.on_decode(gc->srv->cb.ctx, &token_id, 1U, heap_dec, need);
                if (rc2 >= 0) {
                    txt = heap_dec;
                    txt_len = (size_t)rc2;
                }
            }
        }
    }

    if (txt && txt_len > 0) {
        feed_with_stop_filter(gc, txt, txt_len);
        flush_delta_channel(gc, true, false);
        flush_delta_channel(gc, false, false);
    }

    free(heap_dec);

    if (gc->hit_stop || gc->client_err) return false;
    if (gc->params->max_tokens > 0 &&
        (int32_t)gc->n_completion_tokens >= gc->params->max_tokens) {
        gc->hit_length = true;
        return false;
    }
    return true;
}

/* ========================= HTTP Endpoint Handlers ========================= */

static void handle_health(sc_http_server_t *srv, SOCKET sock) {
    sb_t sb;
    sb_init(&sb);
    sb_append_str(&sb, "{\"status\":\"ok\",\"model\":");
    sb_append_json_str(&sb, srv->model_name, strlen(srv->model_name));
    sb_append_ch(&sb, '}');
    if (!sb.oom) send_json_response(sock, 200, "OK", sb.data, sb.len);
    sb_free(&sb);
}

static void handle_models(sc_http_server_t *srv, SOCKET sock) {
    sb_t sb;
    sb_init(&sb);
    sb_append_str(&sb, "{\"object\":\"list\",\"data\":[{\"id\":");
    sb_append_json_str(&sb, srv->model_name, strlen(srv->model_name));
    sb_append_str(&sb, ",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"scoria\"}]}");
    if (!sb.oom) send_json_response(sock, 200, "OK", sb.data, sb.len);
    sb_free(&sb);
}

static int encode_prompt_all(const sc_http_engine_cb_t *cb, const char *text, size_t len,
                             int32_t **out_ids, size_t *out_n) {
    *out_ids = NULL;
    *out_n   = 0;
    if (!cb->on_encode) return -1;

    size_t cap = len + 64U;
    if (cap < 256U) cap = 256U;
    int32_t *ids = (int32_t *)malloc(cap * sizeof(int32_t));
    if (!ids) return -1;

    int rc = cb->on_encode(cb->ctx, text, len, ids, cap);
    if (rc < 0 && rc != INT32_MIN) {
        size_t need = (size_t)(-(int64_t)rc) + 16U;
        int32_t *nids = (int32_t *)realloc(ids, need * sizeof(int32_t));
        if (!nids) { free(ids); return -1; }
        ids = nids;
        rc = cb->on_encode(cb->ctx, text, len, ids, need);
    }
    if (rc < 0) {
        free(ids);
        return -1;
    }
    *out_ids = ids;
    *out_n   = (size_t)rc;
    return 0;
}

static void handle_chat_completions(sc_http_server_t *srv, SOCKET sock,
                                    const char *body, size_t body_len) {
    chat_req_t req;
    if (!parse_chat_request(body, body_len, srv->default_max_tokens,
                            srv->default_repeat_penalty, srv->default_presence_penalty, &req)) {
        send_error_json(sock, 400, "Bad Request", "Invalid chat completion JSON payload");
        return;
    }

    if (socket_is_disconnected(sock)) {
        chat_req_free(&req);
        return;
    }

    sb_t prompt;
    sb_init(&prompt);
    if (!render_qwen4_chatml(&req, srv->no_think, &prompt)) {
        sb_free(&prompt);
        chat_req_free(&req);
        send_error_json(sock, 500, "Internal Server Error", "Out of memory rendering prompt");
        return;
    }

    int32_t *prompt_ids = NULL;
    size_t   n_prompt   = 0;
    if (encode_prompt_all(&srv->cb, prompt.data ? prompt.data : "", prompt.len,
                          &prompt_ids, &n_prompt) != 0) {
        sb_free(&prompt);
        chat_req_free(&req);
        send_error_json(sock, 500, "Internal Server Error", "Tokenizer encode failed");
        return;
    }
    sb_free(&prompt);

    void  *prefix_snap    = NULL;
    size_t prefix_hit_len = 0;
    EnterCriticalSection(&srv->cache_lock);
    prefix_hit_len = sc_prefix_cache_lookup(&srv->cache, prompt_ids, n_prompt, &prefix_snap);
    LeaveCriticalSection(&srv->cache_lock);

    gen_ctx_t gc;
    memset(&gc, 0, sizeof(gc));
    gc.srv             = srv;
    gc.sock            = sock;
    gc.params          = &req.params;
    gc.state           = srv->no_think ? PARSE_TEXT : PARSE_THINK;
    gc.req_num         = ++srv->req_seq;
    gc.created         = (int64_t)time(NULL);
    gc.n_prompt_tokens = n_prompt;
    gc.last_progress_ms = GetTickCount64();
    {
        const char *st_env = getenv("SCORIA_STALL_TIMEOUT_MS");
        gc.stall_timeout_ms = (st_env && st_env[0]) ? (ULONGLONG)_strtoui64(st_env, NULL, 10) : 120000ULL;
    }
    snprintf(gc.resp_id, sizeof(gc.resp_id), "chatcmpl-%llu", (unsigned long long)gc.req_num);

    for (uint32_t i = 0; i < req.params.n_stop; ++i) {
        size_t sl = strlen(req.params.stop[i]);
        if (sl > gc.max_stop_len) gc.max_stop_len = sl;
    }

    if (socket_is_disconnected(sock)) {
        free(prompt_ids);
        chat_req_free(&req);
        return;
    }

    if (req.params.stream) sse_start_if_needed(&gc);

    void  *new_snap       = NULL;
    size_t new_prefix_len = 0;
    int gen_rc = srv->cb.on_generate(
        srv->cb.ctx,
        prompt_ids, n_prompt,
        &req.params,
        prefix_hit_len, prefix_snap,
        server_token_emit, &gc,
        &new_snap, &new_prefix_len);

    if (new_snap != NULL && (gen_rc == 0 || gc.client_err)) {
        size_t store_len = new_prefix_len > 0 ? new_prefix_len : n_prompt;
        if (store_len <= n_prompt) {
            EnterCriticalSection(&srv->cache_lock);
            (void)sc_prefix_cache_put(&srv->cache, prompt_ids, store_len, new_snap);
            LeaveCriticalSection(&srv->cache_lock);
        } else if (store_len <= n_prompt + gc.n_completion_tokens && gc.gen_tokens != NULL) {
            int32_t *comb = (int32_t *)malloc(store_len * sizeof(int32_t));
            if (comb) {
                memcpy(comb, prompt_ids, n_prompt * sizeof(int32_t));
                memcpy(comb + n_prompt, gc.gen_tokens, (store_len - n_prompt) * sizeof(int32_t));
                EnterCriticalSection(&srv->cache_lock);
                (void)sc_prefix_cache_put(&srv->cache, comb, store_len, new_snap);
                LeaveCriticalSection(&srv->cache_lock);
                free(comb);
            } else if (srv->cb.on_snap_free && new_snap != prefix_snap) {
                srv->cb.on_snap_free(srv->cb.ctx, new_snap);
            }
        } else if (srv->cb.on_snap_free && new_snap != prefix_snap) {
            srv->cb.on_snap_free(srv->cb.ctx, new_snap);
        }
    } else if (new_snap != NULL && new_snap != prefix_snap && srv->cb.on_snap_free) {
        srv->cb.on_snap_free(srv->cb.ctx, new_snap);
    }

    free(prompt_ids);

    if (gen_rc != 0) {
        if (!req.params.stream) {
            send_error_json(sock, 500, "Internal Server Error", "Generation failed");
        } else if (gc.stream_hdr_sent && (!gc.client_err || (gc.stalled && !socket_is_disconnected(sock)))) {
            (void)send_http_chunk(sock, "data: [DONE]\n\n", 14U);
            (void)send_all(sock, "0\r\n\r\n", 5U);
        }
        gen_ctx_free(&gc);
        chat_req_free(&req);
        return;
    }

    parser_finish(&gc);

    const char *finish_reason = "stop";
    if (gc.n_tool_calls > 0 && !gc.hit_length) finish_reason = "tool_calls";
    else if (gc.hit_length) finish_reason = "length";

    if (gen_rc == 0) {
        fprintf(stderr, "[scoria http] req#%llu prompt=%zu (cached=%zu) gen=%zu%s\n",
                (unsigned long long)gc.req_num, n_prompt, prefix_hit_len,
                gc.n_completion_tokens, gc.client_err ? " [aborted]" : "");
    }

    if (req.params.stream) {
        sse_start_if_needed(&gc);
        if (!gc.client_err) {
            sb_t j;
            sb_init(&j);
            sb_append_str(&j, "{\"id\":");
            sb_append_json_str(&j, gc.resp_id, strlen(gc.resp_id));
            sb_append_str(&j, ",\"object\":\"chat.completion.chunk\",\"created\":");
            sb_append_i64(&j, gc.created);
            sb_append_str(&j, ",\"model\":");
            sb_append_json_str(&j, srv->model_name, strlen(srv->model_name));
            sb_append_str(&j, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
            sb_append_json_str(&j, finish_reason, strlen(finish_reason));
            sb_append_str(&j, "}],\"usage\":{\"prompt_tokens\":");
            sb_append_u64(&j, (uint64_t)gc.n_prompt_tokens);
            sb_append_str(&j, ",\"completion_tokens\":");
            sb_append_u64(&j, (uint64_t)gc.n_completion_tokens);
            sb_append_str(&j, ",\"total_tokens\":");
            sb_append_u64(&j, (uint64_t)(gc.n_prompt_tokens + gc.n_completion_tokens));
            sb_append_str(&j, ",\"prompt_cache_hit_tokens\":");
            sb_append_u64(&j, (uint64_t)prefix_hit_len);
            sb_append_str(&j, ",\"prompt_cache_miss_tokens\":");
            sb_append_u64(&j, (uint64_t)(gc.n_prompt_tokens > prefix_hit_len ? gc.n_prompt_tokens - prefix_hit_len : 0U));
            sb_append_str(&j, ",\"prompt_tokens_details\":{\"cached_tokens\":");
            sb_append_u64(&j, (uint64_t)prefix_hit_len);
            sb_append_str(&j, "}}}");
            if (!j.oom) (void)sse_send_chunk(&gc, j.data, j.len);
            sb_free(&j);
            if (!gc.client_err) {
                (void)send_http_chunk(sock, "data: [DONE]\n\n", 14U);
                (void)send_all(sock, "0\r\n\r\n", 5U);
            }
        }
    } else {
        sb_t resp;
        sb_init(&resp);
        sb_append_str(&resp, "{\"id\":");
        sb_append_json_str(&resp, gc.resp_id, strlen(gc.resp_id));
        sb_append_str(&resp, ",\"object\":\"chat.completion\",\"created\":");
        sb_append_i64(&resp, gc.created);
        sb_append_str(&resp, ",\"model\":");
        sb_append_json_str(&resp, srv->model_name, strlen(srv->model_name));
        sb_append_str(&resp, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\"");

        if (gc.acc_think.len > 0) {
            sb_append_str(&resp, ",\"reasoning_content\":");
            sb_append_json_str(&resp, gc.acc_think.data, gc.acc_think.len);
        }

        sb_append_str(&resp, ",\"content\":");
        if (gc.acc_text.len > 0) {
            sb_append_json_str(&resp, gc.acc_text.data, gc.acc_text.len);
        } else if (gc.n_tool_calls > 0) {
            sb_append_str(&resp, "null");
        } else {
            sb_append_str(&resp, "\"\"");
        }

        if (gc.n_tool_calls > 0) {
            sb_append_str(&resp, ",\"tool_calls\":[");
            for (size_t i = 0; i < gc.n_tool_calls; ++i) {
                if (i > 0) sb_append_ch(&resp, ',');
                sb_append_str(&resp, "{\"id\":");
                sb_append_json_str(&resp, gc.tool_calls[i].id, strlen(gc.tool_calls[i].id));
                sb_append_str(&resp, ",\"type\":\"function\",\"function\":{\"name\":");
                sb_append_json_str(&resp, gc.tool_calls[i].name, strlen(gc.tool_calls[i].name));
                sb_append_str(&resp, ",\"arguments\":");
                sb_append_json_str(&resp, gc.tool_calls[i].arguments,
                                   strlen(gc.tool_calls[i].arguments));
                sb_append_str(&resp, "}}");
            }
            sb_append_ch(&resp, ']');
        }

        sb_append_str(&resp, "},\"finish_reason\":");
        sb_append_json_str(&resp, finish_reason, strlen(finish_reason));
        sb_append_str(&resp, "}],\"usage\":{\"prompt_tokens\":");
        sb_append_u64(&resp, (uint64_t)gc.n_prompt_tokens);
        sb_append_str(&resp, ",\"completion_tokens\":");
        sb_append_u64(&resp, (uint64_t)gc.n_completion_tokens);
        sb_append_str(&resp, ",\"total_tokens\":");
        sb_append_u64(&resp, (uint64_t)(gc.n_prompt_tokens + gc.n_completion_tokens));
        sb_append_str(&resp, ",\"prompt_cache_hit_tokens\":");
        sb_append_u64(&resp, (uint64_t)prefix_hit_len);
        sb_append_str(&resp, ",\"prompt_cache_miss_tokens\":");
        sb_append_u64(&resp, (uint64_t)(gc.n_prompt_tokens > prefix_hit_len ? gc.n_prompt_tokens - prefix_hit_len : 0U));
        sb_append_str(&resp, ",\"prompt_tokens_details\":{\"cached_tokens\":");
        sb_append_u64(&resp, (uint64_t)prefix_hit_len);
        sb_append_str(&resp, "}}}");

        if (!resp.oom) send_json_response(sock, 200, "OK", resp.data, resp.len);
        sb_free(&resp);
    }

    gen_ctx_free(&gc);
    chat_req_free(&req);
}

/* ========================= HTTP/1.1 Request Reader ========================= */

static bool decode_chunked_body(SOCKET sock, sb_t *raw, size_t body_off, sb_t *out) {
    sb_clear(out);
    size_t pos = body_off;
    char tmp[4096];

    for (;;) {
        const char *crlf = NULL;
        for (;;) {
            if (pos < raw->len) {
                const char *p = raw->data + pos;
                size_t rem = raw->len - pos;
                for (size_t i = 0; i + 1U < rem; ++i) {
                    if (p[i] == '\r' && p[i + 1U] == '\n') { crlf = p + i; break; }
                }
            }
            if (crlf) break;
            if (raw->len > SC_HTTP_MAX_BODY_BYTES) return false;
            int n = recv(sock, tmp, (int)sizeof(tmp), 0);
            if (n <= 0) return false;
            sb_append(raw, tmp, (size_t)n);
            if (raw->oom) return false;
        }

        char *endp = NULL;
        unsigned long long csz = strtoull(raw->data + pos, &endp, 16);
        if (endp == raw->data + pos || csz > SC_HTTP_MAX_BODY_BYTES) return false;
        pos = (size_t)(crlf - raw->data) + 2U;

        if (csz == 0ULL) return !out->oom;
        if (out->len + (size_t)csz > SC_HTTP_MAX_BODY_BYTES) return false;

        while (raw->len < pos + (size_t)csz + 2U) {
            int n = recv(sock, tmp, (int)sizeof(tmp), 0);
            if (n <= 0) return false;
            sb_append(raw, tmp, (size_t)n);
            if (raw->oom) return false;
        }
        sb_append(out, raw->data + pos, (size_t)csz);
        pos += (size_t)csz + 2U;
    }
}

static void handle_client(sc_http_server_t *srv, SOCKET sock) {
    int nodelay = 1;
    (void)setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, (const char *)&nodelay, sizeof(nodelay));
    DWORD timeout = SC_HTTP_IO_TIMEOUT_MS;
    (void)setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, (const char *)&timeout, sizeof(timeout));
    (void)setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, (const char *)&timeout, sizeof(timeout));

    sb_t raw;
    sb_init(&raw);
    char tmp[4096];
    size_t hdr_end = SIZE_MAX;

    while (hdr_end == SIZE_MAX) {
        if (raw.len >= SC_HTTP_MAX_HDR_BYTES) {
            send_error_json(sock, 400, "Bad Request", "HTTP headers too large");
            sb_free(&raw);
            return;
        }
        int n = recv(sock, tmp, (int)sizeof(tmp), 0);
        if (n <= 0) { sb_free(&raw); return; }
        sb_append(&raw, tmp, (size_t)n);
        if (raw.oom) { sb_free(&raw); return; }
        if (raw.len >= 4U) {
            for (size_t i = 0; i + 3U < raw.len; ++i) {
                if (raw.data[i] == '\r' && raw.data[i + 1U] == '\n' &&
                    raw.data[i + 2U] == '\r' && raw.data[i + 3U] == '\n') {
                    hdr_end = i + 4U;
                    break;
                }
            }
        }
    }

    /* Parse request line: METHOD PATH HTTP/1.x */
    const char *line_end = strstr(raw.data, "\r\n");
    if (!line_end || (size_t)(line_end - raw.data) >= hdr_end) {
        send_error_json(sock, 400, "Bad Request", "Malformed request line");
        sb_free(&raw);
        return;
    }

    char method[16] = {0};
    char path[256]  = {0};
    const char *sp1 = (const char *)memchr(raw.data, ' ', (size_t)(line_end - raw.data));
    if (!sp1) {
        send_error_json(sock, 400, "Bad Request", "Malformed request line");
        sb_free(&raw);
        return;
    }
    size_t mlen = (size_t)(sp1 - raw.data);
    if (mlen == 0 || mlen >= sizeof(method)) {
        send_error_json(sock, 400, "Bad Request", "Unsupported method");
        sb_free(&raw);
        return;
    }
    memcpy(method, raw.data, mlen);

    const char *pstart = sp1 + 1;
    const char *sp2 = (const char *)memchr(pstart, ' ', (size_t)(line_end - pstart));
    size_t plen = sp2 ? (size_t)(sp2 - pstart) : (size_t)(line_end - pstart);
    const char *qmark = (const char *)memchr(pstart, '?', plen);
    if (qmark) plen = (size_t)(qmark - pstart);
    if (plen == 0 || plen >= sizeof(path)) {
        send_error_json(sock, 400, "Bad Request", "Invalid request path");
        sb_free(&raw);
        return;
    }
    memcpy(path, pstart, plen);

    /* Parse headers */
    size_t content_len = 0;
    bool   is_chunked  = false;
    bool   expect_100  = false;
    const char *hp = line_end + 2;
    const char *hend = raw.data + hdr_end - 2U;

    while (hp < hend) {
        const char *eol = strstr(hp, "\r\n");
        if (!eol || eol > hend) break;
        size_t l = (size_t)(eol - hp);
        if (l > 15U && _strnicmp(hp, "Content-Length:", 15U) == 0) {
            const char *v = hp + 15;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            unsigned long long cl = strtoull(v, NULL, 10);
            if (cl > SC_HTTP_MAX_BODY_BYTES) {
                send_error_json(sock, 413, "Payload Too Large", "Body exceeds limit");
                sb_free(&raw);
                return;
            }
            content_len = (size_t)cl;
        } else if (l > 18U && _strnicmp(hp, "Transfer-Encoding:", 18U) == 0) {
            for (const char *v = hp + 18; v + 7 <= eol; ++v) {
                if (_strnicmp(v, "chunked", 7U) == 0) { is_chunked = true; break; }
            }
        } else if (l > 7U && _strnicmp(hp, "Expect:", 7U) == 0) {
            for (const char *v = hp + 7; v + 12 <= eol; ++v) {
                if (_strnicmp(v, "100-continue", 12U) == 0) { expect_100 = true; break; }
            }
        }
        hp = eol + 2;
    }

    if (strcmp(method, "OPTIONS") == 0) {
        static const char opt_resp[] =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n\r\n";
        (void)send_all(sock, opt_resp, sizeof(opt_resp) - 1U);
        sb_free(&raw);
        return;
    }

    if (strcmp(method, "GET") == 0) {
        if (strcmp(path, "/health") == 0) {
            handle_health(srv, sock);
        } else if (strcmp(path, "/v1/models") == 0) {
            handle_models(srv, sock);
        } else {
            send_error_json(sock, 404, "Not Found", "Unknown endpoint");
        }
        sb_free(&raw);
        return;
    }

    if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
        if (expect_100) {
            (void)send_all(sock, "HTTP/1.1 100 Continue\r\n\r\n", 25U);
        }
        if (is_chunked) {
            sb_t body;
            sb_init(&body);
            if (!decode_chunked_body(sock, &raw, hdr_end, &body)) {
                send_error_json(sock, 400, "Bad Request", "Malformed chunked body");
            } else {
                handle_chat_completions(srv, sock, body.data ? body.data : "", body.len);
            }
            sb_free(&body);
        } else {
            while (raw.len < hdr_end + content_len) {
                size_t want = (hdr_end + content_len) - raw.len;
                int chunk = (want < sizeof(tmp)) ? (int)want : (int)sizeof(tmp);
                int n = recv(sock, tmp, chunk, 0);
                if (n <= 0) { sb_free(&raw); return; }
                sb_append(&raw, tmp, (size_t)n);
                if (raw.oom) { sb_free(&raw); return; }
            }
            handle_chat_completions(srv, sock, raw.data + hdr_end, content_len);
        }
        sb_free(&raw);
        return;
    }

    if (strcmp(path, "/health") == 0 || strcmp(path, "/v1/models") == 0 ||
        strcmp(path, "/v1/chat/completions") == 0) {
        send_error_json(sock, 405, "Method Not Allowed", "Method not allowed");
    } else {
        send_error_json(sock, 404, "Not Found", "Unknown endpoint");
    }
    sb_free(&raw);
}

/* ========================= Server Lifecycle API ========================= */

int sc_http_server_create(sc_http_server_t **out_srv,
                          const sc_http_config_t *cfg,
                          const sc_http_engine_cb_t *cb) {
    if (!out_srv || !cb || !cb->on_encode || !cb->on_generate) return -1;
    *out_srv = NULL;

    sc_http_server_t *srv = (sc_http_server_t *)calloc(1U, sizeof(sc_http_server_t));
    if (!srv) return -1;
    srv->listen_sock = INVALID_SOCKET;
    srv->cb = *cb;

    const char *bind_addr = (cfg && cfg->bind_addr && cfg->bind_addr[0]) ? cfg->bind_addr : "127.0.0.1";
    const char *model     = (cfg && cfg->model_name && cfg->model_name[0]) ? cfg->model_name : SC_HTTP_DEFAULT_MODEL;
    snprintf(srv->bind_addr, sizeof(srv->bind_addr), "%s", bind_addr);
    snprintf(srv->model_name, sizeof(srv->model_name), "%s", model);

    srv->default_max_tokens = (cfg && cfg->default_max_tokens > 0)
        ? cfg->default_max_tokens : SC_HTTP_DEFAULT_MAX_TOKENS;
    srv->default_repeat_penalty = (cfg && cfg->default_repeat_penalty > 1.0f)
        ? cfg->default_repeat_penalty : 1.0f;
    srv->default_presence_penalty = (cfg && cfg->default_presence_penalty > 0.0f)
        ? cfg->default_presence_penalty : 0.0f;
    srv->eos_token_id = (cfg && cfg->eos_token_id > 0)
        ? cfg->eos_token_id : SC_HTTP_DEFAULT_EOS_ID;
    srv->no_think = cfg ? cfg->no_think : false;
    srv->external_stop_flag = cfg ? cfg->external_stop_flag : NULL;

    size_t cache_slots = (cfg && cfg->prefix_cache_slots > 0)
        ? cfg->prefix_cache_slots : SC_HTTP_DEFAULT_CACHE_SLOTS;
    if (sc_prefix_cache_init(&srv->cache, cache_slots, cb->on_snap_free, cb->ctx) != 0) {
        free(srv);
        return -1;
    }
    InitializeCriticalSection(&srv->cache_lock);

    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        DeleteCriticalSection(&srv->cache_lock);
        sc_prefix_cache_free(&srv->cache);
        free(srv);
        return -1;
    }
    srv->wsa_started = true;

    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) goto fail;

    int reuse = 1;
    (void)setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *)&reuse, sizeof(reuse));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(cfg ? cfg->port : 0U);
    if (inet_pton(AF_INET, srv->bind_addr, &addr.sin_addr) != 1) {
        closesocket(s);
        goto fail;
    }

    if (bind(s, (struct sockaddr *)&addr, (int)sizeof(addr)) == SOCKET_ERROR) {
        closesocket(s);
        goto fail;
    }
    if (listen(s, SOMAXCONN) == SOCKET_ERROR) {
        closesocket(s);
        goto fail;
    }

    struct sockaddr_in bound;
    int blen = (int)sizeof(bound);
    if (getsockname(s, (struct sockaddr *)&bound, &blen) == SOCKET_ERROR) {
        closesocket(s);
        goto fail;
    }

    srv->listen_sock = s;
    srv->bound_port  = ntohs(bound.sin_port);
    *out_srv = srv;
    return 0;

fail:
    sc_http_server_destroy(srv);
    return -1;
}

uint16_t sc_http_server_port(const sc_http_server_t *srv) {
    return srv ? srv->bound_port : 0U;
}

static bool server_should_stop(const sc_http_server_t *srv) {
    if (InterlockedCompareExchange((volatile LONG *)&srv->stop_flag, 0, 0) != 0) return true;
    if (srv->external_stop_flag && *srv->external_stop_flag != 0) return true;
    return false;
}

int sc_http_server_run(sc_http_server_t *srv) {
    if (!srv || srv->listen_sock == INVALID_SOCKET) return -1;

    while (!server_should_stop(srv)) {
        WSAPOLLFD pfd;
        pfd.fd      = srv->listen_sock;
        pfd.events  = POLLRDNORM;
        pfd.revents = 0;

        int prc = WSAPoll(&pfd, 1U, 20);
        if (prc < 0) {
            if (server_should_stop(srv)) break;
            return -1;
        }
        if (prc == 0) continue;

        if (pfd.revents & POLLRDNORM) {
            SOCKET client = accept(srv->listen_sock, NULL, NULL);
            if (client == INVALID_SOCKET) {
                if (server_should_stop(srv)) break;
                continue;
            }
            handle_client(srv, client);
            shutdown(client, SD_SEND);
            closesocket(client);
        }
    }
    return 0;
}

void sc_http_server_stop(sc_http_server_t *srv) {
    if (!srv) return;
    InterlockedExchange(&srv->stop_flag, 1);
}

const sc_prefix_cache_t *sc_http_server_prefix_cache(const sc_http_server_t *srv) {
    return srv ? &srv->cache : NULL;
}

void sc_http_server_destroy(sc_http_server_t *srv) {
    if (!srv) return;
    InterlockedExchange(&srv->stop_flag, 1);
    if (srv->listen_sock != INVALID_SOCKET) {
        closesocket(srv->listen_sock);
        srv->listen_sock = INVALID_SOCKET;
    }
    EnterCriticalSection(&srv->cache_lock);
    sc_prefix_cache_free(&srv->cache);
    LeaveCriticalSection(&srv->cache_lock);
    DeleteCriticalSection(&srv->cache_lock);
    if (srv->wsa_started) {
        WSACleanup();
        srv->wsa_started = false;
    }
    free(srv);
}
