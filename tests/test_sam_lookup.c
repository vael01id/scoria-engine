#include "scoria_sam.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

int main(void) {
    sc_burst_sam_t *sam = sc_sam_create();
    if (!sam) return fail("sc_sam_create");

    /* Build a synthetic source file: preamble + duplicate anchor + hunk target + 100-token tail */
    int32_t src[300];
    uint32_t n = 0U;
    /* Duplicate 8-token anchor at pos 0..7 */
    for (int i = 0; i < 8; ++i) src[n++] = 500 + i;
    /* Earlier filler (100..159) */
    for (int i = 0; i < 60; ++i) src[n++] = 100 + i;
    /* Region A (tokens 1000..1049) */
    for (int i = 0; i < 50; ++i) src[n++] = 1000 + i;
    /* Edit hunk original (2000..2019) */
    for (int i = 0; i < 20; ++i) src[n++] = 2000 + i;
    /* Second occurrence of same 8-token anchor right after edit hunk */
    for (int i = 0; i < 8; ++i) src[n++] = 500 + i;
    /* Long unchanged tail (3000..3119) */
    for (int i = 0; i < 120; ++i) src[n++] = 3000 + i;
    /* Prompt separator */
    for (int i = 0; i < 8; ++i) src[n++] = 9000 + i;

    sc_sam_push_batch(sam, src, n);

    /* Test 1: Short/novel sequence must NOT trigger burst (min_match=16) */
    int32_t draft[SC_BURST_MAX_K];
    uint32_t mlen = 0U, mend = 0U;
    for (int i = 0; i < 10; ++i) sc_sam_push(sam, 7000 + i);
    uint32_t k = sc_sam_propose(sam, 64U, 16U, 16U, draft, &mlen, &mend);
    if (k != 0U) return fail("unexpected burst on novel tokens");

    /* Test 2: Copy 20 tokens of Region A -> should trigger adaptive burst (min_match=16) */
    for (int i = 0; i < 20; ++i) sc_sam_push(sam, 1000 + i);
    k = sc_sam_propose(sam, 64U, 16U, 16U, draft, &mlen, &mend);
    if (k < 16U || mlen < 16U) return fail("expected burst on 20-token verbatim match");
    if (draft[0] != 1020 || draft[1] != 1021) return fail("wrong continuation tokens in Region A");
    /* Simulate accepting 30 tokens (through end of Region A) */
    for (int i = 20; i < 50; ++i) sc_sam_push(sam, 1000 + i);
    sc_sam_on_accept(sam, mend, 30U);

    /* Test 3: Edit hunk diverges for 12 tokens, then emits duplicated 8-token anchor -> relock onto tail! */
    for (int i = 0; i < 12; ++i) sc_sam_push(sam, 8000 + i);
    k = sc_sam_propose(sam, 64U, 16U, 16U, draft, &mlen, &mend);
    if (k != 0U) return fail("unexpected burst during edit hunk");

    for (int i = 0; i < 8; ++i) sc_sam_push(sam, 500 + i);
    /* With min_match=8 (relock probe) cursor must pick the trailing anchor, NOT pos 7! */
    k = sc_sam_propose(sam, 64U, 8U, 16U, draft, &mlen, &mend);
    if (k == 0U || draft[0] != 3000 || draft[1] != 3001) {
        fprintf(stderr, "k=%u mlen=%u mend=%u d0=%d d1=%d\n", k, mlen, mend, draft[0], draft[1]);
        return fail("cursor failed to relock onto trailing anchor after edit hunk");
    }

    /* Test 4: Extend match to 32 tokens inside tail -> max_k=128 burst proposes full remaining tail */
    for (int i = 0; i < 24; ++i) sc_sam_push(sam, 3000 + i);
    k = sc_sam_propose(sam, 128U, 16U, 16U, draft, &mlen, &mend);
    if (k < 64U || mlen < 32U || draft[0] != 3024) {
        fprintf(stderr, "k=%u mlen=%u mend=%u d0=%d\n", k, mlen, mend, draft[0]);
        return fail("expected long burst >=64 on 32-token tail match");
    }
    for (uint32_t j = 0U; j < 96U && j < k; ++j) {
        if (draft[j] != 3024 + (int32_t)j) return fail("tail continuation mismatch");
    }
    if (k > 96U && draft[96] != 9000) return fail("post-tail separator mismatch");

    /* Test 5: Overflow safety (> 65536 pushes must trigger clean tail rebuild without crash) */
    sc_sam_reset(sam);
    for (uint32_t i = 0U; i < 66000U; ++i) sc_sam_push(sam, (int32_t)(i & 1023U));
    if (sam->hist_len > SC_BURST_SAM_MAX_HIST) return fail("hist_len exceeded max");

    sc_sam_free(sam);
    printf("test_sam_lookup: ALL PASSED\n");
    return 0;
}
