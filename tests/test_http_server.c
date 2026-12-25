#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include "scoria_http.h"

#include <ctype.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails = 0;

#define CHECK(cond, fmt, ...) do {                                              \
    if (!(cond)) {                                                              \
        fprintf(stderr, "  [FAIL] line %d: " fmt "\n", __LINE__, ##__VA_ARGS__);\
        g_fails++;                                                              \
    }                                                                           \
} while (0)

/* ========================= Deterministic Mock Engine & Tokenizer ========================= */

typedef struct {
    uint64_t magic;
    uint64_t id;
    size_t   prefix_len;
} mock_snap_t;

#define MOCK_SNAP_MAGIC 0x53434F524941534EULL

typedef struct {
    const char *const *pieces;
    size_t             n_pieces;
    bool               emit_eos_at_end;
    bool               create_snap;
    bool               decode_via_cb; /* test piece==NULL path through on_decode */
    DWORD              sleep_before_poll_ms;
    int                force_gen_rc;

    /* Recorded observations from last on_generate call */
    size_t             last_n_prompt;
    size_t             last_prefix_hit_len;
    uint64_t           last_prefix_snap_id;
    sc_chat_params_t   last_params;
    char               last_prompt_text[8192];
    size_t             last_prompt_text_len;
    size_t             last_emitted_count;

    /* Snapshot leak accounting */
    uint64_t           next_snap_id;
    int32_t            snaps_alloc;
    int32_t            snaps_free;
} mock_engine_t;

/* Byte-level mock tokenizer: 1 byte -> 1 token id (1000 + byte), deterministic & lossless */
static int mock_encode(void *vctx, const char *text, size_t len,
                       int32_t *out_ids, size_t max_ids) {
    mock_engine_t *m = (mock_engine_t *)vctx;
    if (len > max_ids) return -(int)len;
    for (size_t i = 0; i < len; ++i) {
        out_ids[i] = 1000 + (int32_t)(unsigned char)text[i];
    }
    size_t cp = len < sizeof(m->last_prompt_text) - 1U ? len : sizeof(m->last_prompt_text) - 1U;
    memcpy(m->last_prompt_text, text, cp);
    m->last_prompt_text[cp] = '\0';
    m->last_prompt_text_len = cp;
    return (int)len;
}

static int mock_decode(void *vctx, const int32_t *ids, size_t n_ids,
                       char *out_buf, size_t max_buf) {
    mock_engine_t *m = (mock_engine_t *)vctx;
    size_t pos = 0;
    for (size_t i = 0; i < n_ids; ++i) {
        int32_t id = ids[i];
        if (id >= 1000 && id < 1256) {
            if (pos < max_buf) out_buf[pos] = (char)(id - 1000);
            pos++;
        } else if (id >= 2000 && (size_t)(id - 2000) < m->n_pieces) {
            const char *s = m->pieces[id - 2000];
            size_t sl = strlen(s);
            if (pos + sl <= max_buf) memcpy(out_buf + pos, s, sl);
            pos += sl;
        } else {
            return INT32_MIN;
        }
    }
    if (pos > max_buf) return -(int)pos;
    if (pos < max_buf) out_buf[pos] = '\0';
    return (int)pos;
}

static void mock_snap_free(void *vctx, void *snap) {
    mock_engine_t *m = (mock_engine_t *)vctx;
    mock_snap_t *s = (mock_snap_t *)snap;
    CHECK(s != NULL && s->magic == MOCK_SNAP_MAGIC, "invalid snap freed");
    if (s) {
        s->magic = 0;
        free(s);
        m->snaps_free++;
    }
}

static int mock_generate(void *vctx,
                         const int32_t *prompt_tokens, size_t n_prompt,
                         const sc_chat_params_t *params,
                         size_t prefix_hit_len, void *prefix_snap,
                         sc_token_emit_fn emit, void *emit_ctx,
                         void **out_new_snap, size_t *out_new_prefix_len) {
    (void)prompt_tokens;
    mock_engine_t *m = (mock_engine_t *)vctx;
    m->last_n_prompt       = n_prompt;
    m->last_prefix_hit_len = prefix_hit_len;
    m->last_prefix_snap_id = 0;
    m->last_params         = *params;
    m->last_emitted_count  = 0;

    if (prefix_snap) {
        mock_snap_t *ps = (mock_snap_t *)prefix_snap;
        CHECK(ps->magic == MOCK_SNAP_MAGIC, "corrupt prefix_snap magic");
        CHECK(ps->prefix_len == prefix_hit_len, "snap prefix_len mismatch");
        m->last_prefix_snap_id = ps->id;
    }

    if (m->sleep_before_poll_ms > 0) {
        Sleep(m->sleep_before_poll_ms);
        (void)emit(emit_ctx, -1, NULL, 0U); /* trigger stall watchdog */
    }

    for (size_t i = 0; i < m->n_pieces; ++i) {
        const char *p = m->pieces[i];
        int32_t tok_id = 2000 + (int32_t)i;
        bool cont = m->decode_via_cb
            ? emit(emit_ctx, tok_id, NULL, 0U)
            : emit(emit_ctx, tok_id, p, strlen(p));
        m->last_emitted_count++;
        if (!cont) break;
    }
    if (m->emit_eos_at_end) {
        (void)emit(emit_ctx, SC_HTTP_DEFAULT_EOS_ID, "<|im_end|>", 10U);
    }

    if (m->create_snap && out_new_snap && out_new_prefix_len) {
        mock_snap_t *ns = (mock_snap_t *)calloc(1U, sizeof(mock_snap_t));
        if (!ns) return -1;
        ns->magic      = MOCK_SNAP_MAGIC;
        ns->id         = ++m->next_snap_id;
        ns->prefix_len = n_prompt;
        m->snaps_alloc++;
        *out_new_snap       = ns;
        *out_new_prefix_len = n_prompt;
    }
    return m->force_gen_rc;
}

/* ========================= Minimal Raw TCP HTTP Client ========================= */

typedef struct {
    int    status_code;
    char  *headers;
    char  *body;
    size_t body_len;
    bool   is_chunked;
} http_resp_t;

static void http_resp_free(http_resp_t *r) {
    free(r->headers);
    free(r->body);
    memset(r, 0, sizeof(*r));
}

static bool tcp_request(uint16_t port, const char *raw_req, size_t req_len, http_resp_t *out) {
    memset(out, 0, sizeof(*out));
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

    if (connect(s, (struct sockaddr *)&addr, (int)sizeof(addr)) == SOCKET_ERROR) {
        closesocket(s);
        return false;
    }

    size_t sent = 0;
    while (sent < req_len) {
        int n = send(s, raw_req + sent, (int)(req_len - sent), 0);
        if (n <= 0) { closesocket(s); return false; }
        sent += (size_t)n;
    }

    size_t cap = 4096U, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) { closesocket(s); return false; }

    for (;;) {
        if (len + 4096U > cap) {
            cap *= 2U;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); closesocket(s); return false; }
            buf = nb;
        }
        int n = recv(s, buf + len, 4095, 0);
        if (n <= 0) break;
        len += (size_t)n;
    }
    buf[len] = '\0';
    closesocket(s);

    const char *sep = strstr(buf, "\r\n\r\n");
    if (!sep) { free(buf); return false; }

    size_t hlen = (size_t)(sep - buf);
    out->headers = (char *)malloc(hlen + 1U);
    memcpy(out->headers, buf, hlen);
    out->headers[hlen] = '\0';

    if (sscanf(out->headers, "HTTP/1.1 %d", &out->status_code) != 1) {
        free(buf);
        http_resp_free(out);
        return false;
    }

    out->is_chunked = (strstr(out->headers, "Transfer-Encoding: chunked") != NULL);

    const char *bstart = sep + 4;
    size_t blen = len - (hlen + 4U);

    if (!out->is_chunked) {
        out->body = (char *)malloc(blen + 1U);
        memcpy(out->body, bstart, blen);
        out->body[blen] = '\0';
        out->body_len = blen;
    } else {
        /* Decode RFC 9112 chunked transfer encoding */
        char *dec = (char *)malloc(blen + 1U);
        size_t dlen = 0, pos = 0;
        bool saw_zero = false;
        while (pos < blen) {
            const char *crlf = strstr(bstart + pos, "\r\n");
            if (!crlf) break;
            unsigned long long csz = strtoull(bstart + pos, NULL, 16);
            pos = (size_t)(crlf - bstart) + 2U;
            if (csz == 0ULL) { saw_zero = true; break; }
            if (pos + (size_t)csz > blen) break;
            memcpy(dec + dlen, bstart + pos, (size_t)csz);
            dlen += (size_t)csz;
            pos += (size_t)csz + 2U;
        }
        dec[dlen] = '\0';
        CHECK(saw_zero, "chunked response missing 0\\r\\n\\r\\n terminator");
        out->body = dec;
        out->body_len = dlen;
    }

    free(buf);
    return true;
}

static bool http_get(uint16_t port, const char *path, http_resp_t *out) {
    char req[512];
    int n = snprintf(req, sizeof(req),
                     "GET %s HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", path);
    return n > 0 && tcp_request(port, req, (size_t)n, out);
}

static bool http_post_json(uint16_t port, const char *path, const char *json, http_resp_t *out) {
    size_t jlen = strlen(json);
    size_t cap  = jlen + 512U;
    char *req = (char *)malloc(cap);
    if (!req) return false;
    int hlen = snprintf(req, cap,
                        "POST %s HTTP/1.1\r\n"
                        "Host: 127.0.0.1\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: %zu\r\n"
                        "Connection: close\r\n\r\n",
                        path, jlen);
    memcpy(req + hlen, json, jlen);
    bool ok = tcp_request(port, req, (size_t)hlen + jlen, out);
    free(req);
    return ok;
}

/* ========================= Strict JSON Validator & Field Extractor for Tests ========================= */

static const char *t_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static const char *t_skip_val(const char *p);

static const char *t_read_str(const char *p, char *out, size_t cap) {
    p = t_ws(p);
    if (*p != '"') return NULL;
    p++;
    size_t o = 0;
    while (*p && *p != '"') {
        if ((unsigned char)*p < 0x20U) return NULL;
        if (*p == '\\') {
            p++;
            char c = 0;
            switch (*p) {
                case '"':  c = '"';  break;
                case '\\': c = '\\'; break;
                case '/':  c = '/';  break;
                case 'b':  c = '\b'; break;
                case 'f':  c = '\f'; break;
                case 'n':  c = '\n'; break;
                case 'r':  c = '\r'; break;
                case 't':  c = '\t'; break;
                case 'u': {
                    if (!isxdigit((unsigned char)p[1]) || !isxdigit((unsigned char)p[2]) ||
                        !isxdigit((unsigned char)p[3]) || !isxdigit((unsigned char)p[4])) return NULL;
                    char hx[5] = { p[1], p[2], p[3], p[4], 0 };
                    c = (char)strtoul(hx, NULL, 16);
                    p += 4;
                    break;
                }
                default: return NULL;
            }
            if (out && o + 1U < cap) out[o++] = c;
            p++;
        } else {
            if (out && o + 1U < cap) out[o++] = *p;
            p++;
        }
    }
    if (*p != '"') return NULL;
    if (out && cap > 0) out[o] = '\0';
    return p + 1;
}

static const char *t_skip_val(const char *p) {
    p = t_ws(p);
    if (*p == '"') return t_read_str(p, NULL, 0);
    if (*p == '{') {
        p = t_ws(p + 1);
        if (*p == '}') return p + 1;
        for (;;) {
            p = t_read_str(p, NULL, 0);
            if (!p) return NULL;
            p = t_ws(p);
            if (*p != ':') return NULL;
            p = t_skip_val(p + 1);
            if (!p) return NULL;
            p = t_ws(p);
            if (*p == ',') { p++; continue; }
            if (*p == '}') return p + 1;
            return NULL;
        }
    }
    if (*p == '[') {
        p = t_ws(p + 1);
        if (*p == ']') return p + 1;
        for (;;) {
            p = t_skip_val(p);
            if (!p) return NULL;
            p = t_ws(p);
            if (*p == ',') { p++; continue; }
            if (*p == ']') return p + 1;
            return NULL;
        }
    }
    if (strncmp(p, "true", 4) == 0)  return p + 4;
    if (strncmp(p, "false", 5) == 0) return p + 5;
    if (strncmp(p, "null", 4) == 0)  return p + 4;
    if (*p == '-' || isdigit((unsigned char)*p)) {
        if (*p == '-') p++;
        if (!isdigit((unsigned char)*p)) return NULL;
        while (isdigit((unsigned char)*p)) p++;
        if (*p == '.') { p++; while (isdigit((unsigned char)*p)) p++; }
        if (*p == 'e' || *p == 'E') {
            p++;
            if (*p == '+' || *p == '-') p++;
            while (isdigit((unsigned char)*p)) p++;
        }
        return p;
    }
    return NULL;
}

static bool t_json_valid(const char *s) {
    const char *e = t_skip_val(s);
    return e != NULL && *t_ws(e) == '\0';
}

/* Extract string value of first occurrence of `"key": "..."` in valid JSON */
static bool t_json_find_str(const char *json, const char *key, char *out, size_t cap) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        p += strlen(pat);
        const char *q = t_ws(p);
        if (*q == ':') {
            q = t_ws(q + 1);
            if (*q == '"') return t_read_str(q, out, cap) != NULL;
        }
    }
    return false;
}

static bool t_json_find_int(const char *json, const char *key, long long *out) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        p += strlen(pat);
        const char *q = t_ws(p);
        if (*q == ':') {
            q = t_ws(q + 1);
            if (*q == '-' || isdigit((unsigned char)*q)) {
                *out = strtoll(q, NULL, 10);
                return true;
            }
        }
    }
    return false;
}

/* ========================= Background Server Thread ========================= */

static DWORD WINAPI server_thread_proc(LPVOID arg) {
    sc_http_server_t *srv = (sc_http_server_t *)arg;
    (void)sc_http_server_run(srv);
    return 0;
}

/* ========================= Test Suite ========================= */

int main(void) {
    mock_engine_t mock;
    memset(&mock, 0, sizeof(mock));

    sc_http_engine_cb_t cb;
    memset(&cb, 0, sizeof(cb));
    cb.ctx          = &mock;
    cb.on_encode    = mock_encode;
    cb.on_decode    = mock_decode;
    cb.on_generate  = mock_generate;
    cb.on_snap_free = mock_snap_free;

    sc_http_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.bind_addr          = "127.0.0.1";
    cfg.port               = 0; /* OS-assigned ephemeral port */
    cfg.prefix_cache_slots = 2;

    sc_http_server_t *srv = NULL;
    if (sc_http_server_create(&srv, &cfg, &cb) != 0) {
        fprintf(stderr, "sc_http_server_create failed\n");
        return 1;
    }
    uint16_t port = sc_http_server_port(srv);
    CHECK(port > 0, "ephemeral port must be > 0");
    printf("Listening on 127.0.0.1:%u\n", (unsigned)port);

    HANDLE th = CreateThread(NULL, 0, server_thread_proc, srv, 0, NULL);
    CHECK(th != NULL, "CreateThread failed");

    /* ---- Test 1: GET /health & GET /v1/models & 404 ---- */
    {
        printf("[TEST 1] GET /health, GET /v1/models, 404...\n");
        http_resp_t r;
        CHECK(http_get(port, "/health", &r), "GET /health failed");
        CHECK(r.status_code == 200, "/health status %d != 200", r.status_code);
        CHECK(t_json_valid(r.body), "/health invalid JSON: %s", r.body);
        CHECK(strcmp(r.body, "{\"status\":\"ok\",\"model\":\"Qwen4-35B-A3B-Uncensored-AD-IQ4_XS\"}") == 0,
              "/health mismatch: %s", r.body);
        http_resp_free(&r);

        CHECK(http_get(port, "/v1/models", &r), "GET /v1/models failed");
        CHECK(r.status_code == 200, "/v1/models status %d != 200", r.status_code);
        CHECK(t_json_valid(r.body), "/v1/models invalid JSON: %s", r.body);
        char id[128] = {0}, obj[64] = {0};
        CHECK(t_json_find_str(r.body, "object", obj, sizeof(obj)) && strcmp(obj, "list") == 0,
              "/v1/models object != list");
        CHECK(t_json_find_str(r.body, "id", id, sizeof(id)) &&
              strcmp(id, SC_HTTP_DEFAULT_MODEL) == 0, "/v1/models id mismatch: %s", id);
        http_resp_free(&r);

        CHECK(http_get(port, "/nonexistent", &r), "GET /nonexistent failed");
        CHECK(r.status_code == 404, "/nonexistent status %d != 404", r.status_code);
        http_resp_free(&r);
    }

    /* ---- Test 2: POST /v1/chat/completions (stream: false) with <think> & <tool_call> ---- */
    {
        printf("[TEST 2] POST /v1/chat/completions (stream: false) <think>+<tool_call>+escaping...\n");
        static const char *pieces[] = {
            "plan</think>",
            "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.c\"}}</tool_call>"
        };
        mock.pieces          = pieces;
        mock.n_pieces        = 2;
        mock.emit_eos_at_end = true;
        mock.create_snap     = false;
        mock.decode_via_cb   = false;

        const char *req_json =
            "{"
            "\"model\":\"Qwen4-35B-A3B-Uncensored-AD-IQ4_XS\","
            "\"temperature\":0.25,\"top_p\":0.85,\"top_k\":20,\"repeat_penalty\":1.12,\"presence_penalty\":0.35,\"max_tokens\":128,\"stream\":false,"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\"}}}],"
            "\"messages\":["
              "{\"role\":\"system\",\"content\":\"You are a coder.\"},"
              "{\"role\":\"user\",\"content\":\"Read a.c\"}"
            "]"
            "}";

        http_resp_t r;
        CHECK(http_post_json(port, "/v1/chat/completions", req_json, &r), "POST stream:false failed");
        CHECK(r.status_code == 200, "status %d != 200 (body=%s)", r.status_code, r.body);
        CHECK(t_json_valid(r.body), "invalid JSON response: %s", r.body);

        /* Verify sampling params & tools injection into Qwen4 ChatML */
        CHECK(mock.last_params.max_tokens == 128, "max_tokens=%d", mock.last_params.max_tokens);
        CHECK(mock.last_params.top_k == 20, "top_k=%d", mock.last_params.top_k);
        CHECK(mock.last_params.repeat_penalty > 1.11f && mock.last_params.repeat_penalty < 1.13f,
              "repeat_penalty=%f", mock.last_params.repeat_penalty);
        CHECK(mock.last_params.presence_penalty > 0.34f && mock.last_params.presence_penalty < 0.36f,
              "presence_penalty=%f", mock.last_params.presence_penalty);
        CHECK(mock.last_params.temperature > 0.24f && mock.last_params.temperature < 0.26f, "temp");
        CHECK(strstr(mock.last_prompt_text, "<|im_start|>system\nYou are a coder.") != NULL, "missing system");
        CHECK(strstr(mock.last_prompt_text, "<tools>\n") != NULL, "missing tools injection");
        CHECK(strstr(mock.last_prompt_text, "\"read_file\"") != NULL, "missing tool def");
        CHECK(strstr(mock.last_prompt_text, "<|im_start|>assistant\n<think>") != NULL, "missing assistant prompt");

        char reasoning[128] = {0}, fn_name[128] = {0}, fn_args[256] = {0};
        char finish[64] = {0}, tc_type[64] = {0}, tc_id[64] = {0};
        long long p_tok = -1, c_tok = -1, t_tok = -1;

        CHECK(t_json_find_str(r.body, "reasoning_content", reasoning, sizeof(reasoning)) &&
              strcmp(reasoning, "plan") == 0, "reasoning_content='%s' != 'plan'", reasoning);
        CHECK(t_json_find_str(r.body, "name", fn_name, sizeof(fn_name)) &&
              strcmp(fn_name, "read_file") == 0, "tool name='%s'", fn_name);
        CHECK(t_json_find_str(r.body, "arguments", fn_args, sizeof(fn_args)) &&
              strcmp(fn_args, "{\"path\":\"a.c\"}") == 0, "tool args='%s'", fn_args);
        CHECK(t_json_valid(fn_args), "unescaped tool arguments must be valid JSON: %s", fn_args);
        CHECK(t_json_find_str(r.body, "type", tc_type, sizeof(tc_type)) &&
              strcmp(tc_type, "function") == 0, "tool type='%s'", tc_type);
        CHECK(strstr(r.body, "\"id\":\"call_") != NULL, "missing generated call_ id: %s", r.body);
        (void)tc_id;
        CHECK(t_json_find_str(r.body, "finish_reason", finish, sizeof(finish)) &&
              strcmp(finish, "tool_calls") == 0, "finish_reason='%s' != 'tool_calls'", finish);
        CHECK(t_json_find_int(r.body, "prompt_tokens", &p_tok) && p_tok == (long long)mock.last_n_prompt,
              "prompt_tokens=%lld", p_tok);
        CHECK(t_json_find_int(r.body, "completion_tokens", &c_tok) && c_tok == 2,
              "completion_tokens=%lld", c_tok);
        CHECK(t_json_find_int(r.body, "total_tokens", &t_tok) && t_tok == p_tok + c_tok,
              "total_tokens=%lld", t_tok);
        http_resp_free(&r);

        /* Escaping stress test (quotes, backslashes, newlines, tabs, decode_via_cb=true) */
        static const char *esc_pieces[] = {
            "line1\n\"quoted\"\\t</think>",
            "say \"hi\"\tC:\\a\\b\n"
        };
        mock.pieces          = esc_pieces;
        mock.n_pieces        = 2;
        mock.decode_via_cb   = true;
        mock.emit_eos_at_end = false;

        const char *esc_req = "{\"messages\":[{\"role\":\"user\",\"content\":\"esc\"}],\"stream\":false}";
        CHECK(http_post_json(port, "/v1/chat/completions", esc_req, &r), "POST esc failed");
        CHECK(r.status_code == 200 && t_json_valid(r.body), "esc invalid JSON: %s", r.body);
        char content[256] = {0};
        CHECK(t_json_find_str(r.body, "reasoning_content", reasoning, sizeof(reasoning)) &&
              strcmp(reasoning, "line1\n\"quoted\"\\t") == 0, "esc reasoning mismatch");
        CHECK(t_json_find_str(r.body, "content", content, sizeof(content)) &&
              strcmp(content, "say \"hi\"\tC:\\a\\b\n") == 0, "esc content mismatch");
        CHECK(t_json_find_str(r.body, "finish_reason", finish, sizeof(finish)) &&
              strcmp(finish, "stop") == 0, "esc finish_reason='%s'", finish);
        http_resp_free(&r);
    }

    /* ---- Test 3: POST /v1/chat/completions (stream: true) with split tags & UTF-8 & stop seq ---- */
    {
        printf("[TEST 3] POST /v1/chat/completions (stream: true) SSE + split tags + UTF-8...\n");
        static const char *split_pieces[] = {
            "step ",
            "1 < 2",
            "</th",
            "ink>Hi ",
            "\xF0\x9F",      /* first 2 bytes of U+1F600 grinning face */
            "\x98\x80 ",     /* last 2 bytes of U+1F600 + space */
            "<tool_",
            "call>{\"na",
            "me\":\"read_file\",",
            "\"arguments\":{\"path\":\"dir\\\\a.c\"}}</tool",
            "_call>"
        };
        mock.pieces          = split_pieces;
        mock.n_pieces        = sizeof(split_pieces) / sizeof(split_pieces[0]);
        mock.emit_eos_at_end = true;
        mock.create_snap     = false;
        mock.decode_via_cb   = false;

        const char *req_json =
            "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"stream test\"}]}";
        http_resp_t r;
        CHECK(http_post_json(port, "/v1/chat/completions", req_json, &r), "POST stream:true failed");
        CHECK(r.status_code == 200, "stream status %d != 200", r.status_code);
        CHECK(strstr(r.headers, "text/event-stream") != NULL, "missing text/event-stream header");
        CHECK(r.is_chunked, "expected Transfer-Encoding: chunked for SSE");

        /* Parse every `data: ...\n\n` SSE frame */
        char acc_reason[512]  = {0};
        char acc_content[512] = {0};
        char tc_name[128]     = {0};
        char tc_args[256]     = {0};
        char last_finish[64]  = {0};
        int  n_frames         = 0;
        int  n_reason_frames  = 0;
        int  n_content_frames = 0;
        int  n_tool_frames    = 0;
        bool saw_done         = false;

        const char *p = r.body;
        while (*p) {
            const char *sep = strstr(p, "\n\n");
            if (!sep) break;
            size_t flen = (size_t)(sep - p);
            CHECK(flen >= 6U && memcmp(p, "data: ", 6U) == 0, "bad SSE frame prefix");
            char *payload = (char *)malloc(flen);
            memcpy(payload, p + 6U, flen - 6U);
            payload[flen - 6U] = '\0';

            if (strcmp(payload, "[DONE]") == 0) {
                saw_done = true;
            } else {
                n_frames++;
                CHECK(t_json_valid(payload), "invalid SSE JSON frame #%d: %s", n_frames, payload);
                char val[256] = {0};
                if (t_json_find_str(payload, "reasoning_content", val, sizeof(val))) {
                    strcat(acc_reason, val);
                    n_reason_frames++;
                }
                if (t_json_find_str(payload, "content", val, sizeof(val))) {
                    strcat(acc_content, val);
                    n_content_frames++;
                }
                if (strstr(payload, "\"tool_calls\":[") != NULL) {
                    n_tool_frames++;
                    CHECK(t_json_find_str(payload, "name", tc_name, sizeof(tc_name)), "sse tool name");
                    CHECK(t_json_find_str(payload, "arguments", tc_args, sizeof(tc_args)), "sse tool args");
                }
                if (t_json_find_str(payload, "finish_reason", val, sizeof(val))) {
                    snprintf(last_finish, sizeof(last_finish), "%s", val);
                }
            }
            free(payload);
            p = sep + 2;
        }

        CHECK(saw_done, "missing data: [DONE]");
        CHECK(n_reason_frames >= 2, "expected incremental reasoning frames, got %d", n_reason_frames);
        CHECK(n_content_frames >= 2, "expected incremental content frames, got %d", n_content_frames);
        CHECK(n_tool_frames == 1, "expected 1 tool_calls frame, got %d", n_tool_frames);
        CHECK(strcmp(acc_reason, "step 1 < 2") == 0, "acc_reason='%s'", acc_reason);
        CHECK(strcmp(acc_content, "Hi \xF0\x9F\x98\x80 ") == 0, "acc_content='%s'", acc_content);
        CHECK(strcmp(tc_name, "read_file") == 0, "sse tc_name='%s'", tc_name);
        CHECK(strcmp(tc_args, "{\"path\":\"dir\\\\a.c\"}") == 0, "sse tc_args='%s'", tc_args);
        CHECK(t_json_valid(tc_args), "sse tool args not valid JSON: %s", tc_args);
        CHECK(strcmp(last_finish, "tool_calls") == 0, "sse finish_reason='%s'", last_finish);
        http_resp_free(&r);

        /* Stop sequence split across tokens */
        static const char *stop_pieces[] = { "</think>Hello ", "STO", "P_NOW ignored", "more" };
        mock.pieces          = stop_pieces;
        mock.n_pieces        = 4;
        mock.emit_eos_at_end = false;
        const char *stop_req =
            "{\"stream\":false,\"stop\":[\"STOP_NOW\"],\"messages\":[{\"role\":\"user\",\"content\":\"go\"}]}";
        CHECK(http_post_json(port, "/v1/chat/completions", stop_req, &r), "POST stop failed");
        CHECK(r.status_code == 200 && t_json_valid(r.body), "stop invalid JSON");
        char sc[128] = {0};
        CHECK(t_json_find_str(r.body, "content", sc, sizeof(sc)) && strcmp(sc, "Hello ") == 0,
              "stop content='%s' != 'Hello '", sc);
        CHECK(mock.last_emitted_count == 3, "stop should abort early (emitted=%zu)", mock.last_emitted_count);
        http_resp_free(&r);

        /* Adversarial overlapping false-start tags & multiple tool calls in one response */
        static const char *adv_pieces[] = {
            "</think>a <", "<th", "ink>x</thin", "y</think>",
            "ok <tool_foo> ",
            "<tool_call>{\"name\":\"f1\",\"arguments\":{\"k\":1}}</tool_call>",
            "<tool_call>{\"name\":\"f2\",\"arguments\":{\"k\":2}}</tool_call>"
        };
        mock.pieces          = adv_pieces;
        mock.n_pieces        = sizeof(adv_pieces) / sizeof(adv_pieces[0]);
        mock.emit_eos_at_end = true;
        const char *adv_req = "{\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"adv\"}]}";
        CHECK(http_post_json(port, "/v1/chat/completions", adv_req, &r), "POST adv failed");
        CHECK(r.status_code == 200 && t_json_valid(r.body), "adv invalid JSON: %s", r.body);
        char ar[128] = {0}, ac[128] = {0}, af[64] = {0};
        CHECK(t_json_find_str(r.body, "reasoning_content", ar, sizeof(ar)) &&
              strcmp(ar, "x</thiny") == 0, "adv reasoning='%s'", ar);
        CHECK(t_json_find_str(r.body, "content", ac, sizeof(ac)) &&
              strcmp(ac, "a <ok <tool_foo> ") == 0, "adv content='%s'", ac);
        CHECK(strstr(r.body, "\"name\":\"f1\"") != NULL && strstr(r.body, "\"name\":\"f2\"") != NULL,
              "adv missing f1/f2 tool_calls: %s", r.body);
        CHECK(t_json_find_str(r.body, "finish_reason", af, sizeof(af)) &&
              strcmp(af, "tool_calls") == 0, "adv finish='%s'", af);
        http_resp_free(&r);

        /* Regression: unclosed <tool_call> with complete JSON (omitted </tool_call> before EOS) */
        static const char *unclosed_tc_pieces[] = {
            "Let me check.</think>\n<tool_call>\n",
            "{\"name\": \"read\", \"arguments\": {\"path\": \"README.md\", \"limit\": 60}}"
        };
        mock.pieces          = unclosed_tc_pieces;
        mock.n_pieces        = sizeof(unclosed_tc_pieces) / sizeof(unclosed_tc_pieces[0]);
        mock.emit_eos_at_end = true;
        const char *utc_req = "{\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"utc\"}]}";
        CHECK(http_post_json(port, "/v1/chat/completions", utc_req, &r), "POST unclosed_tc failed");
        CHECK(r.status_code == 200 && t_json_valid(r.body), "unclosed_tc invalid JSON: %s", r.body);
        char uf[64] = {0};
        CHECK(strstr(r.body, "\"name\":\"read\"") != NULL &&
              strstr(r.body, "\\\"limit\\\": 60") != NULL,
              "unclosed_tc missing read tool_call: %s", r.body);
        CHECK(t_json_find_str(r.body, "finish_reason", uf, sizeof(uf)) &&
              strcmp(uf, "tool_calls") == 0, "unclosed_tc finish='%s'", uf);
        http_resp_free(&r);

        /* Streaming variant: unclosed complete JSON tool call emits delta.tool_calls + tool_calls finish */
        const char *utc_sse = "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"utcs\"}]}";
        CHECK(http_post_json(port, "/v1/chat/completions", utc_sse, &r), "POST unclosed_tc SSE failed");
        CHECK(r.status_code == 200 &&
              strstr(r.body, "\"tool_calls\":[") != NULL &&
              strstr(r.body, "\"name\":\"read\"") != NULL &&
              strstr(r.body, "\"finish_reason\":\"tool_calls\"") != NULL,
              "unclosed_tc SSE wrong: %s", r.body);
        http_resp_free(&r);

        /* Truly invalid/truncated JSON inside unclosed <tool_call> still salvages as text */
        static const char *bad_tc_pieces[] = { "</think><tool_call>{\"name\":\"x\"" };
        mock.pieces          = bad_tc_pieces;
        mock.n_pieces        = 1;
        mock.emit_eos_at_end = true;
        CHECK(http_post_json(port, "/v1/chat/completions", utc_req, &r), "POST bad_tc failed");
        CHECK(r.status_code == 200 &&
              strstr(r.body, "\"finish_reason\":\"stop\"") != NULL &&
              strstr(r.body, "<tool_call>{\\\"name\\\":\\\"x\\\"") != NULL,
              "bad_tc wrong: %s", r.body);
        http_resp_free(&r);
    }

    /* ---- Test 4: Multi-turn Agentic Prefix Cache + LRU Eviction + 0 Leaks ---- */
    {
        printf("[TEST 4] Multi-turn agentic prefix cache + LRU eviction + 0 leaks...\n");
        static const char *ok_pieces[] = { "OK" };
        mock.pieces          = ok_pieces;
        mock.n_pieces        = 1;
        mock.emit_eos_at_end = true;
        mock.create_snap     = true;
        mock.decode_via_cb   = false;
        mock.snaps_alloc     = 0;
        mock.snaps_free      = 0;
        mock.next_snap_id    = 0;

        http_resp_t r;

        /* Turn 1: SysA + U1 -> miss, populates slot 0 (snap 1) */
        const char *turn1 =
            "{\"stream\":false,\"messages\":["
              "{\"role\":\"system\",\"content\":\"SysA agent prompt\"},"
              "{\"role\":\"user\",\"content\":\"Turn 1 question\"}"
            "]}";
        CHECK(http_post_json(port, "/v1/chat/completions", turn1, &r), "Turn 1 failed");
        CHECK(r.status_code == 200, "Turn 1 status %d", r.status_code);
        http_resp_free(&r);

        size_t turn1_prompt_len = mock.last_n_prompt;
        CHECK(turn1_prompt_len > 20U, "turn1_prompt_len=%zu", turn1_prompt_len);
        CHECK(mock.last_prefix_hit_len == 0, "Turn 1 hit=%zu != 0", mock.last_prefix_hit_len);
        CHECK(mock.last_prefix_snap_id == 0, "Turn 1 snap_id != 0");
        CHECK(mock.snaps_alloc == 1 && mock.snaps_free == 0,
              "Turn 1 alloc=%d free=%d", mock.snaps_alloc, mock.snaps_free);

        /* Turn 2: SysA extended with assistant tool_call + tool response -> EXACT hit == turn1_prompt_len! */
        const char *turn2 =
            "{\"stream\":false,\"messages\":["
              "{\"role\":\"system\",\"content\":\"SysA agent prompt\"},"
              "{\"role\":\"user\",\"content\":\"Turn 1 question\"},"
              "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
                "{\"id\":\"call_1_0\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.c\\\"}\"}}"
              "]},"
              "{\"role\":\"tool\",\"tool_call_id\":\"call_1_0\",\"content\":\"int x = 42;\"}"
            "]}";
        CHECK(http_post_json(port, "/v1/chat/completions", turn2, &r), "Turn 2 failed");
        CHECK(r.status_code == 200, "Turn 2 status %d", r.status_code);
        http_resp_free(&r);

        size_t turn2_prompt_len = mock.last_n_prompt;
        CHECK(turn2_prompt_len > turn1_prompt_len, "turn2 must extend turn1");
        CHECK(mock.last_prefix_hit_len == turn1_prompt_len,
              "Turn 2 hit=%zu != turn1_prompt_len=%zu", mock.last_prefix_hit_len, turn1_prompt_len);
        CHECK(mock.last_prefix_snap_id == 1ULL, "Turn 2 snap_id=%llu != 1",
              (unsigned long long)mock.last_prefix_snap_id);
        CHECK(mock.snaps_alloc == 2 && mock.snaps_free == 0,
              "Turn 2 alloc=%d free=%d", mock.snaps_alloc, mock.snaps_free);

        /* Turn 3: Different system prompt SysB -> miss (prefix_hit_len == 0), LRU evicts snap 1! */
        const char *turn3 =
            "{\"stream\":false,\"messages\":["
              "{\"role\":\"system\",\"content\":\"SysB completely different prompt\"},"
              "{\"role\":\"user\",\"content\":\"Hello SysB\"}"
            "]}";
        CHECK(http_post_json(port, "/v1/chat/completions", turn3, &r), "Turn 3 failed");
        CHECK(r.status_code == 200, "Turn 3 status %d", r.status_code);
        http_resp_free(&r);

        size_t turn3_prompt_len = mock.last_n_prompt;
        CHECK(mock.last_prefix_hit_len == 0, "Turn 3 hit=%zu != 0", mock.last_prefix_hit_len);
        CHECK(mock.last_prefix_snap_id == 0, "Turn 3 snap_id != 0");
        CHECK(mock.snaps_alloc == 3 && mock.snaps_free == 1,
              "Turn 3 LRU eviction expected: alloc=%d free=%d", mock.snaps_alloc, mock.snaps_free);

        /* Turn 4: Extend SysA Turn 2 -> still cached in slot 1 (snap 2), hits turn2_prompt_len! */
        const char *turn4 =
            "{\"stream\":false,\"messages\":["
              "{\"role\":\"system\",\"content\":\"SysA agent prompt\"},"
              "{\"role\":\"user\",\"content\":\"Turn 1 question\"},"
              "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
                "{\"id\":\"call_1_0\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.c\\\"}\"}}"
              "]},"
              "{\"role\":\"tool\",\"tool_call_id\":\"call_1_0\",\"content\":\"int x = 42;\"},"
              "{\"role\":\"assistant\",\"content\":\"x is 42\"},"
              "{\"role\":\"user\",\"content\":\"Thanks!\"}"
            "]}";
        CHECK(http_post_json(port, "/v1/chat/completions", turn4, &r), "Turn 4 failed");
        CHECK(r.status_code == 200, "Turn 4 status %d", r.status_code);
        http_resp_free(&r);

        CHECK(mock.last_prefix_hit_len == turn2_prompt_len,
              "Turn 4 hit=%zu != turn2_prompt_len=%zu", mock.last_prefix_hit_len, turn2_prompt_len);
        CHECK(mock.last_prefix_snap_id == 2ULL, "Turn 4 snap_id=%llu != 2",
              (unsigned long long)mock.last_prefix_snap_id);
        /* Inserting snap 4 evicts LRU = snap 3 (since snap 2 was just hit!) */
        CHECK(mock.snaps_alloc == 4 && mock.snaps_free == 2,
              "Turn 4 LRU eviction expected: alloc=%d free=%d", mock.snaps_alloc, mock.snaps_free);

        const sc_prefix_cache_t *pc = sc_http_server_prefix_cache(srv);
        CHECK(pc->max_slots == 2, "max_slots=%zu", pc->max_slots);
        CHECK(pc->hits >= 2 && pc->evictions == 2,
              "cache stats hits=%llu misses=%llu evictions=%llu",
              (unsigned long long)pc->hits, (unsigned long long)pc->misses,
              (unsigned long long)pc->evictions);
        (void)turn3_prompt_len;
    }

    /* Test chat_template_kwargs.reasoning_effort & enable_thinking (Track 2) */
    {
        http_resp_t r;
        mock.create_snap = false;
        const char *req_default =
            "{\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
        CHECK(http_post_json(port, "/v1/chat/completions", req_default, &r), "effort default failed");
        CHECK(r.status_code == 200, "effort default status %d", r.status_code);
        http_resp_free(&r);
        CHECK(strstr(mock.last_prompt_text, "Reasoning effort is set to") == NULL,
              "default omitted must stay byte-identical (got: %s)", mock.last_prompt_text);

        const char *req_low =
            "{\"stream\":false,\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"},"
            "\"messages\":[{\"role\":\"system\",\"content\":\"Be brief\"},{\"role\":\"user\",\"content\":\"Hi\"}]}";
        CHECK(http_post_json(port, "/v1/chat/completions", req_low, &r), "effort low failed");
        CHECK(r.status_code == 200, "effort low status %d", r.status_code);
        http_resp_free(&r);
        CHECK(strstr(mock.last_prompt_text, "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>system\nBe brief<|im_end|>\n") != NULL,
              "effort low prompt mismatch: %s", mock.last_prompt_text);
        CHECK(strstr(mock.last_prompt_text, "<|im_start|>assistant\n<think>") != NULL &&
              strstr(mock.last_prompt_text, "<think></think>") == NULL,
              "effort low should keep <think> open");

        const char *req_off =
            "{\"stream\":false,\"chat_template_kwargs\":{\"enable_thinking\":false},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
        CHECK(http_post_json(port, "/v1/chat/completions", req_off, &r), "effort off failed");
        CHECK(r.status_code == 200, "effort off status %d", r.status_code);
        http_resp_free(&r);
        CHECK(strstr(mock.last_prompt_text, "Reasoning effort is set to off.<|im_end|>\n") != NULL,
              "effort off system mismatch: %s", mock.last_prompt_text);
        CHECK(strstr(mock.last_prompt_text, "<think></think>") != NULL,
              "effort off should close <think></think>");

        const char *req_top =
            "{\"stream\":false,\"reasoning_effort\":\"high\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
        CHECK(http_post_json(port, "/v1/chat/completions", req_top, &r), "top-level effort high failed");
        CHECK(r.status_code == 200, "top-level effort high status %d", r.status_code);
        http_resp_free(&r);
        CHECK(strstr(mock.last_prompt_text, "Reasoning effort is set to high.<|im_end|>\n") != NULL,
              "top-level effort high prompt mismatch: %s", mock.last_prompt_text);

        const char *req_bad =
            "{\"stream\":false,\"chat_template_kwargs\":{\"enable_thinking\":false,\"reasoning_effort\":\"xhigh\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
        CHECK(http_post_json(port, "/v1/chat/completions", req_bad, &r), "effort conflict req failed");
        CHECK(r.status_code == 400, "effort conflict expected 400, got %d", r.status_code);
        http_resp_free(&r);
    }

    /* ---- Test 5: Stall watchdog + abort-safe parked prefix cache ---- */
    {
        printf("[TEST 5] Stall watchdog + abort-safe parked prefix cache...\n");
        _putenv_s("SCORIA_STALL_TIMEOUT_MS", "40");
        static const char *pieces[] = { "ok" };
        mock.pieces               = pieces;
        mock.n_pieces             = 1;
        mock.emit_eos_at_end      = true;
        mock.create_snap          = true;
        mock.sleep_before_poll_ms = 80;
        mock.force_gen_rc         = -1;

        const char *req_stall =
            "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"CE10 stall retry prefix test payload.\"}]}";
        http_resp_t r;
        CHECK(http_post_json(port, "/v1/chat/completions", req_stall, &r), "CE10 stall req failed");
        http_resp_free(&r);
        CHECK(mock.last_emitted_count == 1, "stall watchdog should stop emit early");

        _putenv_s("SCORIA_STALL_TIMEOUT_MS", "");
        mock.sleep_before_poll_ms = 0;
        mock.force_gen_rc         = 0;
        mock.create_snap          = false;
        const char *req_retry =
            "{\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"CE10 stall retry prefix test payload.\"},{\"role\":\"assistant\",\"content\":\"x\"}]}";
        CHECK(http_post_json(port, "/v1/chat/completions", req_retry, &r), "CE10 retry req failed");
        CHECK(r.status_code == 200, "CE10 retry status %d", r.status_code);
        CHECK(mock.last_prefix_hit_len > 0, "abort-safe parked prefix cache missed on retry (hit=%zu)", mock.last_prefix_hit_len);
        http_resp_free(&r);
    }

    /* Clean shutdown & verify 0 leaked snapshots */
    sc_http_server_stop(srv);
    DWORD wr = WaitForSingleObject(th, 5000);
    CHECK(wr == WAIT_OBJECT_0, "server thread did not exit cleanly (wr=%lu)", (unsigned long)wr);
    CloseHandle(th);

    sc_http_server_destroy(srv);
    CHECK(mock.snaps_alloc == mock.snaps_free && mock.snaps_alloc == 5,
          "snapshot leak check failed: alloc=%d free=%d", mock.snaps_alloc, mock.snaps_free);

    if (g_fails == 0) {
        printf("ALL HTTP SERVER TESTS PASSED (0 failures, %d/%d snapshots freed)\n",
               mock.snaps_free, mock.snaps_alloc);
        return 0;
    } else {
        fprintf(stderr, "HTTP SERVER TESTS FAILED: %d failure(s)\n", g_fails);
        return 1;
    }
}
