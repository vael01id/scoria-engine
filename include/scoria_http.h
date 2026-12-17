#ifndef SCORIA_HTTP_H
#define SCORIA_HTTP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SC_HTTP_DEFAULT_MODEL        "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS"
#define SC_HTTP_DEFAULT_CACHE_SLOTS  2U
#define SC_HTTP_DEFAULT_MAX_TOKENS   2048
#define SC_HTTP_DEFAULT_EOS_ID       248046
#define SC_HTTP_MAX_STOP_SEQS        8U

/* Sampling & request parameters parsed from POST /v1/chat/completions */
typedef struct {
    int32_t     max_tokens;
    float       temperature;
    float       top_p;
    int32_t     top_k;
    float       repeat_penalty;
    float       presence_penalty;
    bool        stream;
    uint32_t    n_stop;
    const char *stop[SC_HTTP_MAX_STOP_SEQS];
} sc_chat_params_t;

/* Per-token callback invoked by on_generate.
 * If piece != NULL, server consumes (piece, piece_len) directly; otherwise calls cb.on_decode.
 * Returns true to continue, false to stop (EOS, stop seq, max_tokens, or client disconnect). */
typedef bool (*sc_token_emit_fn)(void *emit_ctx, int32_t token_id,
                                 const char *piece, size_t piece_len);

/* Backend-agnostic engine + tokenizer callbacks (no Vulkan/GGUF/WinSock deps in header) */
typedef struct {
    void *ctx;

    /* Encode UTF-8 ChatML prompt (parse_special=true).
     * Returns token count >= 0, -(needed) if max_ids too small, or INT32_MIN on error. */
    int (*on_encode)(void *ctx, const char *text, size_t len,
                     int32_t *out_ids, size_t max_ids);

    /* Decode token IDs to UTF-8 text (special tokens rendered as text).
     * Returns byte length >= 0, -(needed) if max_buf too small, or INT32_MIN on error. */
    int (*on_decode)(void *ctx, const int32_t *ids, size_t n_ids,
                     char *out_buf, size_t max_buf);

    /* Prefill prompt_tokens[prefix_hit_len..n_prompt) (restoring prefix_snap when prefix_hit_len > 0)
     * and stream generated tokens via emit(). Optionally returns an owned snapshot (*out_new_snap)
     * covering *out_new_prefix_len tokens (cache takes ownership and frees via on_snap_free).
     * Returns 0 on success, negative on error. */
    int (*on_generate)(void *ctx,
                       const int32_t *prompt_tokens, size_t n_prompt,
                       const sc_chat_params_t *params,
                       size_t prefix_hit_len, void *prefix_snap,
                       sc_token_emit_fn emit, void *emit_ctx,
                       void **out_new_snap, size_t *out_new_prefix_len);

    /* Free an engine state snapshot previously returned via *out_new_snap. */
    void (*on_snap_free)(void *ctx, void *snap);
} sc_http_engine_cb_t;

/* Multi-turn agentic prefix cache slot */
typedef struct {
    int32_t *prefix_tokens;
    size_t   n_tokens;
    uint64_t fnv64_hash_prefix;
    void    *engine_snap;
    uint64_t last_used_seq;
} sc_prefix_slot_t;

/* Bounded LRU prefix snapshot cache (default 2 slots -> <= 10.0 GB memory ceiling) */
typedef struct {
    sc_prefix_slot_t *slots;
    size_t            max_slots;
    uint64_t          seq;
    void            (*snap_free)(void *ctx, void *snap);
    void             *snap_free_ctx;
    uint64_t          hits;
    uint64_t          misses;
    uint64_t          evictions;
} sc_prefix_cache_t;

uint64_t sc_prefix_hash_tokens(const int32_t *tokens, size_t n_tokens);
int      sc_prefix_cache_init(sc_prefix_cache_t *cache, size_t max_slots,
                              void (*snap_free)(void *ctx, void *snap), void *snap_free_ctx);
void     sc_prefix_cache_free(sc_prefix_cache_t *cache);

/* Longest exact cached prefix match where slot->n_tokens <= n_prompt.
 * Returns matched prefix length (0 on miss) and sets *out_snap (borrowed pointer or NULL). */
size_t   sc_prefix_cache_lookup(sc_prefix_cache_t *cache,
                                const int32_t *prompt_tokens, size_t n_prompt,
                                void **out_snap);

/* Stores/updates snapshot for tokens[0..n_tokens). Takes ownership of engine_snap; evicts LRU. */
int      sc_prefix_cache_put(sc_prefix_cache_t *cache,
                             const int32_t *tokens, size_t n_tokens,
                             void *engine_snap);

typedef struct {
    const char       *bind_addr;          /* NULL -> "127.0.0.1" */
    uint16_t          port;               /* 0 -> OS ephemeral port */
    const char       *model_name;         /* NULL -> SC_HTTP_DEFAULT_MODEL */
    size_t            prefix_cache_slots; /* 0 -> SC_HTTP_DEFAULT_CACHE_SLOTS (2) */
    int32_t           default_max_tokens; /* <= 0 -> SC_HTTP_DEFAULT_MAX_TOKENS (2048) */
    float             default_repeat_penalty;   /* <= 1.0 -> off (1.0) */
    float             default_presence_penalty; /* <= 0.0 -> off (0.0) */
    int32_t           eos_token_id;       /* <= 0 -> SC_HTTP_DEFAULT_EOS_ID (248046) */
    bool              no_think;           /* true -> pre-close empty <think> block for fast direct replies */
    volatile int32_t *external_stop_flag; /* optional external stop signal (non-zero stops) */
} sc_http_config_t;

typedef struct sc_http_server sc_http_server_t;

int      sc_http_server_create(sc_http_server_t **out_srv,
                               const sc_http_config_t *cfg,
                               const sc_http_engine_cb_t *cb);
uint16_t sc_http_server_port(const sc_http_server_t *srv);
int      sc_http_server_run(sc_http_server_t *srv);
void     sc_http_server_stop(sc_http_server_t *srv);
const sc_prefix_cache_t *sc_http_server_prefix_cache(const sc_http_server_t *srv);
void     sc_http_server_destroy(sc_http_server_t *srv);

#endif /* SCORIA_HTTP_H */
