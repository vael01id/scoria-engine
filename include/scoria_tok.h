#ifndef SCORIA_TOK_H
#define SCORIA_TOK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* GPT-2 byte-level BPE loaded from GGUF tokenizer.* KVs (llama.cpp-exact, pre = qwen4/qwen35). */
typedef struct sc_tok {
    int32_t   n_vocab, n_merges, n_special;
    int32_t   bos_id, eos_id, pad_id;
    bool      ignore_merges;     /* qwen4: whole pre-token that is in vocab skips BPE */
    char      pre[32];           /* tokenizer.ggml.pre */
    char     *tok_blob;          /* token i = tok_blob[tok_off[i] .. tok_off[i+1]) */
    uint32_t *tok_off;
    int32_t  *tok_type;          /* 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte */
    char     *mrg_blob;          /* merge i = "left right", rank i */
    uint32_t *mrg_off;
    int32_t  *tok_ht, *mrg_ht;   /* open-addressing hash tables (-1 = empty) */
    uint32_t  tok_mask, mrg_mask;
    int32_t  *special;           /* control/user-defined/unknown ids, longest text first */
} sc_tok_t;

/* 0 on success, negative on error. Reads only the GGUF KV header (buffered fread, no mmap). */
int  sc_tok_load(sc_tok_t *tok, const char *shard1_path);
void sc_tok_free(sc_tok_t *tok);

/* Returns token count; if > max_ids returns -(needed count). parse_special: match control tokens. */
int  sc_tok_encode(const sc_tok_t *tok, const char *text, size_t len,
                   int32_t *out_ids, size_t max_ids, bool parse_special);

/* Returns byte length (special tokens rendered as text); -(needed) if max_buf too small, INT32_MIN on bad id.
 * NUL-terminates when there is room. */
int  sc_tok_decode(const sc_tok_t *tok, const int32_t *ids, size_t n_ids, char *out_buf, size_t max_buf);

#endif
