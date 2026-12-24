#include "scoria_sam.h"

#include <stdlib.h>
#include <string.h>

static inline uint32_t bsam_hash(uint32_t state, int32_t tok) {
    uint32_t h = state * 2654435761U ^ (uint32_t)tok * 2246822519U;
    h ^= h >> 16;
    return h & SC_BURST_SAM_HT_MASK;
}

static void bsam_clear_automaton(sc_burst_sam_t *sam) {
    memset(sam->ht, 0, (size_t)SC_BURST_SAM_HT_SIZE * sizeof(uint32_t));
    sam->states[0].link       = -1;
    sam->states[0].len        = 0U;
    sam->states[0].first_pos  = UINT32_MAX;
    sam->states[0].end_pos    = UINT32_MAX;
    sam->states[0].first_edge = 0U;
    sam->states[0].hits       = 0U;
    sam->n_states    = 1U;
    sam->n_edges     = 1U; /* 0 = sentinel */
    sam->ht_used     = 0U;
    sam->last        = 0U;
    sam->match_len   = 0U;
    sam->match_first = UINT32_MAX;
    sam->match_end   = UINT32_MAX;
    sam->match_hits  = 0U;
}

static uint32_t bsam_find_edge(const sc_burst_sam_t *sam, uint32_t state, int32_t tok) {
    uint32_t h = bsam_hash(state, tok);
    for (uint32_t i = 0U; i < SC_BURST_SAM_HT_SIZE; ++i) {
        uint32_t eidx = sam->ht[(h + i) & SC_BURST_SAM_HT_MASK];
        if (eidx == 0U) return 0U;
        if (sam->edges[eidx].state == state && sam->edges[eidx].tok == tok) return eidx;
    }
    return 0U;
}

static bool bsam_add_edge(sc_burst_sam_t *sam, uint32_t state, int32_t tok, uint32_t to) {
    if (sam->n_edges >= SC_BURST_SAM_MAX_EDGES || sam->ht_used >= SC_BURST_SAM_HT_LIMIT) return false;
    uint32_t h = bsam_hash(state, tok);
    for (uint32_t i = 0U; i < SC_BURST_SAM_HT_SIZE; ++i) {
        uint32_t slot = (h + i) & SC_BURST_SAM_HT_MASK;
        uint32_t eidx = sam->ht[slot];
        if (eidx == 0U) {
            eidx = sam->n_edges++;
            sam->edges[eidx].state     = state;
            sam->edges[eidx].tok       = tok;
            sam->edges[eidx].to        = to;
            sam->edges[eidx].next_edge = sam->states[state].first_edge;
            sam->states[state].first_edge = eidx;
            sam->ht[slot] = eidx;
            sam->ht_used++;
            return true;
        }
        if (sam->edges[eidx].state == state && sam->edges[eidx].tok == tok) {
            sam->edges[eidx].to = to;
            return true;
        }
    }
    return false;
}

static bool bsam_push_raw(sc_burst_sam_t *sam, int32_t tok, uint32_t idx) {
    if (sam->n_states >= SC_BURST_SAM_MAX_STATES) return false;
    uint32_t cur = sam->n_states++;
    sam->states[cur].link       = 0;
    sam->states[cur].len        = sam->states[sam->last].len + 1U;
    sam->states[cur].first_pos  = idx;
    sam->states[cur].end_pos    = idx;
    sam->states[cur].first_edge = 0U;
    sam->states[cur].hits       = 1U;

    int32_t p = (int32_t)sam->last;
    while (p != -1 && bsam_find_edge(sam, (uint32_t)p, tok) == 0U) {
        if (!bsam_add_edge(sam, (uint32_t)p, tok, cur)) return false;
        p = sam->states[p].link;
    }

    if (p == -1) {
        sam->states[cur].link = 0;
        sam->match_len   = 0U;
        sam->match_first = UINT32_MAX;
        sam->match_end   = UINT32_MAX;
        sam->match_hits  = 0U;
    } else {
        uint32_t q_eidx = bsam_find_edge(sam, (uint32_t)p, tok);
        uint32_t q      = sam->edges[q_eidx].to;
        uint32_t mlen   = sam->states[p].len + 1U;
        uint32_t mfirst = sam->states[q].first_pos;
        uint32_t mend   = sam->states[q].end_pos;
        uint32_t mhits  = sam->states[q].hits;
        if (mlen == sam->states[q].len) {
            sam->states[cur].link  = (int32_t)q;
            sam->states[q].end_pos = idx;
            if (sam->states[q].hits < 65535U) sam->states[q].hits++;
        } else {
            if (sam->n_states >= SC_BURST_SAM_MAX_STATES) return false;
            uint32_t clone = sam->n_states++;
            sam->states[clone].link       = sam->states[q].link;
            sam->states[clone].len        = mlen;
            sam->states[clone].first_pos  = mfirst;
            sam->states[clone].end_pos    = idx;
            sam->states[clone].first_edge = 0U;
            sam->states[clone].hits       = (mhits < 65535U) ? (mhits + 1U) : 65535U;
            for (uint32_t e = sam->states[q].first_edge; e != 0U; e = sam->edges[e].next_edge) {
                if (!bsam_add_edge(sam, clone, sam->edges[e].tok, sam->edges[e].to)) return false;
            }
            for (; p != -1; p = sam->states[p].link) {
                uint32_t eidx = bsam_find_edge(sam, (uint32_t)p, tok);
                if (eidx == 0U || sam->edges[eidx].to != q) break;
                sam->edges[eidx].to = clone;
            }
            sam->states[q].link   = (int32_t)clone;
            sam->states[cur].link = (int32_t)clone;
        }
        sam->match_len   = mlen;
        sam->match_first = mfirst;
        sam->match_end   = mend;
        sam->match_hits  = mhits;
    }
    sam->last = cur;
    return true;
}

static void bsam_rebuild_tail(sc_burst_sam_t *sam, uint32_t keep) {
    if (keep > sam->hist_len) keep = sam->hist_len;
    if (sam->hist_len > keep) {
        uint32_t drop = sam->hist_len - keep;
        memmove(sam->hist, sam->hist + drop, (size_t)keep * sizeof(int32_t));
        sam->hist_len = keep;
        if (sam->cursor_valid) {
            if (sam->last_match_pos >= drop) sam->last_match_pos -= drop;
            else sam->cursor_valid = false;
        }
    }
    bsam_clear_automaton(sam);
    for (uint32_t i = 0U; i < sam->hist_len; ++i) {
        if (!bsam_push_raw(sam, sam->hist[i], i)) {
            bsam_clear_automaton(sam);
            break;
        }
    }
}

sc_burst_sam_t *sc_sam_create(void) {
    sc_burst_sam_t *sam = (sc_burst_sam_t *)calloc(1U, sizeof(sc_burst_sam_t));
    if (!sam) return NULL;
    sam->hist_cap = SC_BURST_SAM_MAX_HIST;
    sam->states   = (sc_burst_sam_state_t *)malloc((size_t)SC_BURST_SAM_MAX_STATES * sizeof(sc_burst_sam_state_t));
    sam->edges    = (sc_burst_sam_edge_t *)malloc((size_t)SC_BURST_SAM_MAX_EDGES * sizeof(sc_burst_sam_edge_t));
    sam->ht       = (uint32_t *)malloc((size_t)SC_BURST_SAM_HT_SIZE * sizeof(uint32_t));
    sam->hist     = (int32_t *)malloc((size_t)sam->hist_cap * sizeof(int32_t));
    if (!sam->states || !sam->edges || !sam->ht || !sam->hist) {
        sc_sam_free(sam);
        return NULL;
    }
    sc_sam_reset(sam);
    return sam;
}

void sc_sam_free(sc_burst_sam_t *sam) {
    if (!sam) return;
    free(sam->states);
    free(sam->edges);
    free(sam->ht);
    free(sam->hist);
    free(sam);
}

void sc_sam_reset(sc_burst_sam_t *sam) {
    if (!sam) return;
    sam->hist_len          = 0U;
    sam->last_match_pos    = 0U;
    sam->cursor_miss_steps = 0U;
    sam->cursor_valid      = false;
    sam->cursor_relocks    = 0U;
    bsam_clear_automaton(sam);
}

void sc_sam_push(sc_burst_sam_t *sam, int32_t tok) {
    if (!sam) return;
    if (sam->hist_len >= sam->hist_cap) {
        bsam_rebuild_tail(sam, SC_BURST_SAM_TAIL_KEEP);
    }
    uint32_t idx = sam->hist_len++;
    sam->hist[idx] = tok;
    if (sam->n_states + 2U >= SC_BURST_SAM_MAX_STATES ||
        sam->n_edges + 32U >= SC_BURST_SAM_MAX_EDGES ||
        sam->ht_used + 32U >= SC_BURST_SAM_HT_LIMIT ||
        !bsam_push_raw(sam, tok, idx)) {
        bsam_rebuild_tail(sam, (sam->hist_len > SC_BURST_SAM_TAIL_KEEP)
                                   ? SC_BURST_SAM_TAIL_KEEP : sam->hist_len);
    }
}

void sc_sam_push_batch(sc_burst_sam_t *sam, const int32_t *tokens, size_t n_tokens) {
    if (!sam || !tokens) return;
    for (size_t i = 0U; i < n_tokens; ++i) sc_sam_push(sam, tokens[i]);
}

void sc_sam_on_accept(sc_burst_sam_t *sam, uint32_t match_end_pos, uint32_t n_accepted) {
    if (!sam) return;
    uint32_t next_pos = match_end_pos + n_accepted;
    if (next_pos < sam->hist_len) {
        sam->last_match_pos    = next_pos;
        sam->cursor_valid      = true;
        sam->cursor_miss_steps = 0U;
    } else {
        sam->cursor_valid = false;
    }
}

static uint32_t suffix_match_len_at(const int32_t *hist, uint32_t hl, uint32_t end_pos) {
    if (end_pos >= hl) return 0U;
    uint32_t len = 0U;
    while (len <= end_pos && len < hl && len < 256U) {
        if (hist[end_pos - len] != hist[hl - 1U - len]) break;
        len++;
    }
    return len;
}

static uint32_t bsam_adaptive_k(uint32_t max_k, uint32_t match_len, uint32_t hits) {
    if (max_k > SC_BURST_MAX_K) max_k = SC_BURST_MAX_K;
    uint32_t cap = max_k;
    if (match_len < 24U) {
        cap = (hits >= 2U && max_k >= 48U) ? 48U : 32U;
    } else if (match_len < 32U) {
        cap = 64U;
    }
    return (cap < max_k) ? cap : max_k;
}

uint32_t sc_sam_propose(
    sc_burst_sam_t *sam,
    uint32_t        max_k,
    uint32_t        min_match,
    uint32_t        min_take,
    int32_t        *out_draft,
    uint32_t       *out_match_len,
    uint32_t       *out_match_end
) {
    if (out_match_len) *out_match_len = 0U;
    if (out_match_end) *out_match_end = UINT32_MAX;
    if (!sam || !out_draft || max_k == 0U || sam->hist_len < 2U) return 0U;
    if (min_match == 0U) min_match = 1U;
    const uint32_t hl = sam->hist_len;
    const int32_t *h  = sam->hist;

    uint32_t best_end  = UINT32_MAX;
    uint32_t best_len  = 0U;
    uint32_t best_hits = 1U;
    bool     from_cur  = false;

    /* 1. Forward edit cursor check & hunk relock scan around last_match_pos */
    if (sam->cursor_valid && sam->last_match_pos < hl) {
        /* Avoid self-echoing inside the active trailing suffix window */
        const uint32_t guard_tail = (hl > 128U) ? (hl - 128U) : hl;
        uint32_t hi = sam->last_match_pos + 512U;
        if (hi >= hl) hi = hl - 1U;
        if (hi >= guard_tail && sam->last_match_pos < guard_tail) hi = guard_tail - 1U;
        uint32_t lo = (sam->last_match_pos > 16U) ? (sam->last_match_pos - 16U) : 0U;
        const uint32_t anchor_len = (min_match < 6U) ? min_match : 6U;
        const int32_t last_tok = h[hl - 1U];

        /* Fast exact-cursor check first */
        uint32_t exact_ml = suffix_match_len_at(h, hl, sam->last_match_pos);
        if (exact_ml >= anchor_len && sam->last_match_pos + 1U < hl) {
            best_end = sam->last_match_pos;
            best_len = exact_ml;
            from_cur = true;
        }
        if (best_len < min_match && hi >= lo && hl > anchor_len) {
            for (uint32_t pos = lo; pos <= hi; ++pos) {
                if (h[pos] != last_tok) continue;
                if (pos + 1U >= hl) break;
                uint32_t ml = suffix_match_len_at(h, hl, pos);
                if (ml >= anchor_len && ml > best_len) {
                    best_len = ml;
                    best_end = pos;
                    from_cur = true;
                    if (ml >= min_match && pos >= sam->last_match_pos) break;
                }
            }
        }
    }

    /* 2. Global SAM candidates (latest end_pos and earliest first_pos against self-echo tail) */
    uint32_t sam_end  = UINT32_MAX;
    uint32_t sam_len  = 0U;
    uint32_t sam_hits = sam->match_hits;
    if (sam->match_len >= min_match) {
        if (sam->match_end != UINT32_MAX && sam->match_end + 1U < hl) {
            sam_end = sam->match_end;
            sam_len = sam->match_len;
        }
        /* Prefer earliest occurrence when latest has a tiny tail before hl */
        if (sam->match_first != UINT32_MAX && sam->match_first + 1U < hl) {
            uint32_t av_end   = (sam_end != UINT32_MAX) ? (hl - (sam_end + 1U)) : 0U;
            uint32_t av_first = hl - (sam->match_first + 1U);
            if (sam_end == UINT32_MAX || (av_end < min_take && av_first > av_end)) {
                sam_end = sam->match_first;
                sam_len = sam->match_len;
            }
        }
    }

    /* Pick cursor match when it qualifies (prevents jumping away from active edit region) */
    bool use_cur = false;
    if (from_cur && best_len >= min_match && best_end + 1U < hl && (hl - (best_end + 1U)) >= min_take) {
        if (sam_end == UINT32_MAX || sam_len <= best_len + 8U) {
            use_cur = true;
        }
    }
    if (!use_cur) {
        if (sam_end != UINT32_MAX && sam_len >= min_match && (hl - (sam_end + 1U)) >= min_take) {
            best_end  = sam_end;
            best_len  = sam_len;
            best_hits = sam_hits;
            from_cur  = false;
        } else if (!from_cur || best_len < min_match) {
            if (sam->cursor_valid) {
                sam->cursor_miss_steps++;
                if (sam->cursor_miss_steps > 256U) sam->cursor_valid = false;
            }
            return 0U;
        }
    }

    const uint32_t cont  = best_end + 1U;
    if (cont >= hl) return 0U;
    const uint32_t avail = hl - cont;
    if (avail < min_take) {
        if (sam->cursor_valid) {
            sam->cursor_miss_steps++;
            if (sam->cursor_miss_steps > 256U) sam->cursor_valid = false;
        }
        return 0U;
    }

    uint32_t k_cap = bsam_adaptive_k(max_k, best_len, best_hits);
    uint32_t take  = (avail < k_cap) ? avail : k_cap;
    if (take < min_take) return 0U;

    for (uint32_t j = 0U; j < take; ++j) out_draft[j] = h[cont + j];
    if (from_cur && sam->cursor_valid && best_end != sam->last_match_pos) {
        sam->cursor_relocks++;
    }
    sam->last_match_pos    = best_end;
    sam->cursor_valid      = true;
    sam->cursor_miss_steps = 0U;

    if (out_match_len) *out_match_len = best_len;
    if (out_match_end) *out_match_end = best_end;
    return take;
}
