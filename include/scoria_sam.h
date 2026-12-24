#ifndef SCORIA_SAM_H
#define SCORIA_SAM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SC_BURST_MIN_MATCH     16U
#define SC_BURST_MIN_K         16U
#define SC_BURST_DEFAULT_K     64U
#define SC_BURST_MAX_K         128U

#define SC_BURST_SAM_MAX_HIST   65536U
#define SC_BURST_SAM_TAIL_KEEP  16384U
#define SC_BURST_SAM_MAX_STATES 65536U /* 65536 * 24 B = 1.50 MiB */
#define SC_BURST_SAM_MAX_EDGES  98304U /* 98304 * 16 B = 1.50 MiB */
#define SC_BURST_SAM_HT_BITS    17U
#define SC_BURST_SAM_HT_SIZE    (1U << SC_BURST_SAM_HT_BITS) /* 131072 * 4 B = 0.50 MiB */
#define SC_BURST_SAM_HT_MASK    (SC_BURST_SAM_HT_SIZE - 1U)
#define SC_BURST_SAM_HT_LIMIT   92000U

typedef struct {
    int32_t  link;
    uint32_t len;
    uint32_t first_pos;
    uint32_t end_pos;
    uint32_t first_edge;
    uint32_t hits;
} sc_burst_sam_state_t; /* 24 B */

typedef struct {
    uint32_t state;
    int32_t  tok;
    uint32_t to;
    uint32_t next_edge;
} sc_burst_sam_edge_t; /* 16 B */

typedef struct sc_burst_sam {
    sc_burst_sam_state_t *states;
    sc_burst_sam_edge_t  *edges;
    uint32_t             *ht;
    int32_t              *hist;
    uint32_t              hist_len;
    uint32_t              hist_cap;
    uint32_t              n_states;
    uint32_t              n_edges;
    uint32_t              ht_used;
    uint32_t              last;
    uint32_t              match_len;
    uint32_t              match_first;
    uint32_t              match_end;
    uint32_t              match_hits;
    /* Forward edit cursor (tracks active source region across edit hunks) */
    uint32_t              last_match_pos;
    uint32_t              cursor_miss_steps;
    bool                  cursor_valid;
    uint32_t              cursor_relocks;
} sc_burst_sam_t;

sc_burst_sam_t *sc_sam_create(void);
void            sc_sam_free(sc_burst_sam_t *sam);
void            sc_sam_reset(sc_burst_sam_t *sam);
void            sc_sam_push(sc_burst_sam_t *sam, int32_t tok);
void            sc_sam_push_batch(sc_burst_sam_t *sam, const int32_t *tokens, size_t n_tokens);
void            sc_sam_on_accept(sc_burst_sam_t *sam, uint32_t match_end_pos, uint32_t n_accepted);

/* Propose verbatim continuation tokens after current suffix.
 * Returns drafted token count (0 if below min_match / min_take / unavailable).
 * Writes matched suffix length to *out_match_len if non-NULL.
 */
uint32_t sc_sam_propose(
    sc_burst_sam_t *sam,
    uint32_t        max_k,
    uint32_t        min_match,
    uint32_t        min_take,
    int32_t        *out_draft,
    uint32_t       *out_match_len,
    uint32_t       *out_match_end
);

#ifdef __cplusplus
}
#endif

#endif /* SCORIA_SAM_H */
