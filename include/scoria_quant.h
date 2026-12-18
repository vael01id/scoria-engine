#ifndef SCORIA_QUANT_H
#define SCORIA_QUANT_H

#include "scoria_types.h"

#include <stddef.h>
#include <stdint.h>

/* Exact GGML IQ4_NL / IQ4_XS 4-bit non-linear quantization table (ggml-common.h) */
extern const int8_t sc_kvalues_iq4nl[16];

/* Scalar IEEE 754 binary16 and bfloat16 conversions */
float    sc_fp16_to_fp32(uint16_t h);
uint16_t sc_fp32_to_fp16(float f);
float    sc_bf16_to_fp32(uint16_t b);
uint16_t sc_fp32_to_bf16(float f);

/* Row byte-size helper (covers all 7 active GGUF types + F16 for KV/indexer) */
size_t sc_quant_row_bytes(uint32_t ggml_type, size_t n);

/* Row quantization (for Q8_0 / F16 KV cache and indexer storage) */
void sc_quantize_row_q8_0(const float *src, sc_block_q8_0_t *dst, size_t n);
void sc_quantize_row_f16(const float *src, uint16_t *dst, size_t n);

/* Exact GGML-compatible row dequantization */
void sc_dequant_row_f32(const float *src, float *dst, size_t n);
void sc_dequant_row_f16(const uint16_t *src, float *dst, size_t n);
void sc_dequant_row_bf16(const uint16_t *src, float *dst, size_t n);
void sc_dequant_row_q4_1(const sc_block_q4_1_t *src, float *dst, size_t n);
void sc_dequant_row_q8_0(const sc_block_q8_0_t *src, float *dst, size_t n);
void sc_dequant_row_q2_k(const sc_block_q2_k_t *src, float *dst, size_t n);
void sc_dequant_row_q4_k(const sc_block_q4_k_t *src, float *dst, size_t n);
void sc_dequant_row_q5_k(const sc_block_q5_k_t *src, float *dst, size_t n);
void sc_dequant_row_iq4_xs(const sc_block_iq4_xs_t *src, float *dst, size_t n);
void sc_dequant_row_kbvq(const sc_block_kbvq_t *src, const uint32_t *cb1024, float *dst, size_t n);
void sc_dequant_row_q3_s(const sc_block_q3_s_t *src, float *dst, size_t n);
bool sc_dequant_row(uint32_t ggml_type, const void *src, float *dst, size_t n);

/* AVX2/FMA3/F16C-accelerated dot product: dot(dequant(w), x) */
float sc_vec_dot_f32(const float *w, const float *x, size_t n);
float sc_vec_dot_f16_f32(const uint16_t *w, const float *x, size_t n);
float sc_vec_dot_bf16_f32(const uint16_t *w, const float *x, size_t n);
float sc_vec_dot_q4_1_f32(const sc_block_q4_1_t *w, const float *x, size_t n);
float sc_vec_dot_q8_0_f32(const sc_block_q8_0_t *w, const float *x, size_t n);
float sc_vec_dot_q2_k_f32(const sc_block_q2_k_t *w, const float *x, size_t n);
float sc_vec_dot_q4_k_f32(const sc_block_q4_k_t *w, const float *x, size_t n);
float sc_vec_dot_q5_k_f32(const sc_block_q5_k_t *w, const float *x, size_t n);
float sc_vec_dot_iq4_xs_f32(const sc_block_iq4_xs_t *w, const float *x, size_t n);
float sc_vec_dot_kbvq_f32(const sc_block_kbvq_t *w, const uint32_t *cb1024, const float *x, size_t n);
float sc_vec_dot(uint32_t ggml_type, const void *w, const float *x, size_t n);

#endif /* SCORIA_QUANT_H */
