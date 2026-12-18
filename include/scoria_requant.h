#ifndef SCORIA_REQUANT_H
#define SCORIA_REQUANT_H

#include "scoria_types.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/*
 * Classify a Shard 1 backbone tensor for on-the-fly startup conversion.
 *  - BF16 tensors (indexer.{q,k}_proj, ple_conv1d) always map to SC_TYPE_F16.
 *  - When hybrid_q4 == true and src_type == SC_TYPE_Q8_0:
 *      * output.weight                          -> SC_TYPE_Q5_K
 *      * attn_qkv_gate.weight, ssm_out.weight   -> SC_TYPE_Q5_K if ssm_q5k_fallback else SC_TYPE_Q4_K
 *      * attn_{q,k,v,output}.weight             -> SC_TYPE_Q4_K
 *      * ffn_{gate,up,down}_shexp.weight        -> SC_TYPE_Q4_K
 *      * all other tensors (hc_*, nextn.*, routers, ple_*, ssm_beta_alpha, norms,
 *        routed *_exps.weight, token_embd.weight) keep src_type unchanged.
 */
sc_ggml_type_t sc_requant_target_type(
    const char *tensor_name,
    uint32_t    src_type,
    bool        hybrid_q4,
    bool        ssm_q5k_fallback
);

sc_ggml_type_t sc_requant_target_type_ex(
    const char *tensor_name,
    uint32_t    src_type,
    bool        hybrid_q4,
    bool        ssm_q5k_fallback,
    bool        lm_q4k
);

/* Exact output payload byte size for dst_type (supports F16 + all 7 GGUF types). Returns 0 on error. */
uint64_t sc_requant_output_bytes(
    sc_ggml_type_t dst_type,
    uint64_t       n_rows,
    uint64_t       row_elems
);

/*
 * Multi-threaded on-the-fly Q8_0 -> Q4_K / Q5_K super-block requantizer.
 * Uses Win32 _beginthreadex across CPU threads (n_threads == 0 auto-detects logical cores).
 * Requires row_elems % 256 == 0 and dst_type in {SC_TYPE_Q4_K, SC_TYPE_Q5_K}.
 * Returns 0 on success, negative on error.
 */
int sc_requant_q8_0_to_qk_mt(
    const void    *src_q8_0,
    void          *dst_qk,
    sc_ggml_type_t dst_type,
    uint64_t       n_rows,
    uint64_t       row_elems,
    uint32_t       n_threads
);

/*
 * Multi-threaded on-the-fly Q8_0 -> 64B-aligned tensor-split Q4_K SOA requantizer.
 * Writes [total_sb * 128 B qs] to dst_qs and [total_sb * 16 B hdr{d, dmin, scales[12]}] to dst_hdr.
 * Requires row_elems % 256 == 0. Returns 0 on success, negative on error.
 */
int sc_requant_q8_0_to_q4_k_soa_mt(
    const void *src_q8_0,
    void       *dst_qs,
    void       *dst_hdr,
    uint64_t    n_rows,
    uint64_t    row_elems,
    uint32_t    n_threads
);

/*
 * Multi-threaded source -> Q2_K (84 B / 256 weights) super-block quantizer for
 * HOBBIT 2-bit shadow expert packs. Supports src_type in {Q4_K, Q5_K, IQ4_XS, Q8_0, F32}.
 * Requires n_elems % 256 == 0. Returns 0 on success, negative on error.
 */
int sc_requant_to_q2_k_mt(
    uint32_t    src_type,
    const void *src_data,
    void       *dst_q2_k,
    uint64_t    n_elems,
    uint32_t    n_threads
);

/*
 * P6-4 KBVQ-MoE antipodal 2-codebook (2x512) K-Means trainer and multi-threaded 2.50-bpw quantizer.
 * samples: n_subblocks_32 * 32 floats; out_cb1024: 2 x 512 packed int8x4 entries.
 */
int sc_kbvq_train_codebook(
    const float *samples,
    size_t       n_subblocks_32,
    uint32_t     out_cb1024[1024]
);

int sc_requant_to_kbvq_mt(
    uint32_t        src_type,
    const void     *src_data,
    const uint32_t  cb1024[1024],
    void           *dst_kbvq,
    uint64_t        n_elems,
    uint32_t        n_threads
);

/*
 * Multi-threaded source -> Q3_S (112 B / 256 weights = 3.50-bpw signed 3-bit) shadow pack quantizer.
 * Supports src_type in {Q4_K, Q5_K, IQ4_XS, Q8_0, F32}. Requires n_elems % 256 == 0.
 */
int sc_requant_to_q3_s_mt(
    uint32_t    src_type,
    const void *src_data,
    void       *dst_q3_s,
    uint64_t    n_elems,
    uint32_t    n_threads
);

/* AVX2/F16C-accelerated BF16 -> IEEE 754 F16 conversion (exact RTE). */
void sc_bf16_to_f16_buf(const uint16_t *src_bf16, uint16_t *dst_f16, size_t n);

/*
 * Convenience single-call backbone tensor converter for engine startup upload.
 * Classifies tensor via sc_requant_target_type and executes Q8_0->Q4_K/Q5_K,
 * BF16->F16, or pass-through copy into dst_data (caller allocates >= sc_requant_output_bytes).
 * Returns 0 on success, negative on error.
 */
int sc_requant_backbone_tensor(
    const char     *tensor_name,
    uint32_t        src_type,
    const void     *src_data,
    void           *dst_data,
    uint64_t        n_rows,
    uint64_t        row_elems,
    bool            hybrid_q4,
    bool            ssm_q5k_fallback,
    uint32_t        n_threads,
    sc_ggml_type_t *out_dst_type,
    uint64_t       *out_dst_bytes
);

#endif /* SCORIA_REQUANT_H */
