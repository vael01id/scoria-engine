/* Shared BDA buffer_reference types, quantization dot helpers, and math utilities for Scoria */
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require

/* Primitive BDA buffer views */
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32Buf {
    float d[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer F32Vec4Buf {
    vec4 d[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer U32Vec4Buf {
    uvec4 d[];
};

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U32Vec2Buf {
    uvec2 d[];
};

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U32Vec4A8Buf {
    uvec4 d[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32Vec4A4Buf {
    uvec4 d[];
};

layout(buffer_reference, scalar, buffer_reference_align = 2) buffer F16Buf {
    float16_t d[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32Buf {
    uint d[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer I32Buf {
    int d[];
};

/* Exact GGML block structures matching include/scoria_types.h */
struct BlockQ8_1 {
    float16_t d;
    float16_t s;     /* d * sum(qs) */
    uint      qs[8]; /* 32 x int8 packed as 8 x uint32 */
};                   /* 36 bytes */

struct BlockQ8_0 {
    float16_t d;
    uint16_t  qs[16]; /* 32 x int8 packed as 16 x uint16 (2B-aligned) */
};                    /* 34 bytes */

struct BlockQ4_1 {
    float16_t d;
    float16_t m;
    uint      qs[4]; /* 32 x 4-bit nibbles */
};                   /* 20 bytes */

struct BlockQ4_K {
    float16_t d;
    float16_t dmin;
    uint8_t   scales[12];
    uint      qs[32]; /* 128 B = 256 x 4-bit weights */
};                    /* 144 bytes */

struct BlockQ4_KHdr {
    float16_t d;
    float16_t dmin;
    uint8_t   scales[12];
};                    /* 16 bytes (SOA header region) */

struct BlockQ5_K {
    float16_t d;
    float16_t dmin;
    uint8_t   scales[12];
    uint      qh[8];  /* 32 B = 256 x 1-bit high bits */
    uint      qs[32]; /* 128 B = 256 x 4-bit low bits */
};                    /* 176 bytes */

struct BlockIQ4_XS {
    float16_t d;
    uint16_t  scales_h;
    uint8_t   scales_l[4];
    uint      qs[32]; /* 128 B = 256 x 4-bit non-linear indices */
};                    /* 136 bytes */

struct BlockQ3_S {
    float16_t d;
    uint16_t  pad;
    uint8_t   scales[12];
    uint      qh[8];
    uint      qs[16];
};                    /* 112 bytes (16B-aligned) */

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer BlockQ8_1Buf {
    BlockQ8_1 b[];
};

layout(buffer_reference, scalar, buffer_reference_align = 2) buffer BlockQ8_0Buf {
    BlockQ8_0 b[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer BlockQ4_1Buf {
    BlockQ4_1 b[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer BlockQ4_KBuf {
    BlockQ4_K b[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer BlockQ4_KHdrBuf {
    BlockQ4_KHdr b[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer BlockQ5_KBuf {
    BlockQ5_K b[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer BlockIQ4_XSBuf {
    BlockIQ4_XS b[];
};

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer BlockQ3_SBuf {
    BlockQ3_S b[];
};

/* Exact non-linear LUT from ggml-common.h */
const int KVALUES_IQ4NL[16] = int[16](
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
);

/* 32-bit VALU register IQ4NL lookup (zero LUT array / LDS pressure) */
uint sc_iq4_b(uint n) {
    uint w = ((n & 8u) != 0u)
           ? (((n & 4u) != 0u) ? 0x71594535u : 0x26190D01u)
           : (((n & 4u) != 0u) ? 0xF6EADDCFu : 0xBFAD9881u);
    return bitfieldExtract(w, int((n & 3u) << 3u), 8);
}

uint sc_pack_i8x4(int a, int b, int c, int d) {
    return (uint(a) & 0xFFu)
         | ((uint(b) & 0xFFu) << 8u)
         | ((uint(c) & 0xFFu) << 16u)
         | ((uint(d) & 0xFFu) << 24u);
}

void sc_get_scale_min_k4(uint j, uint8_t sc[12], out uint d, out uint m) {
    if (j < 4u) {
        d = uint(sc[j]) & 63u;
        m = uint(sc[j + 4u]) & 63u;
    } else {
        d = (uint(sc[j + 4u]) & 0xFu) | ((uint(sc[j - 4u]) >> 6u) << 4u);
        m = (uint(sc[j + 4u]) >> 4u)  | ((uint(sc[j])      >> 6u) << 4u);
    }
}

/* Hardware v_dot4_i32_i8 (dotPacked4x8EXT) block dot products */
float sc_dot_q8_0_q8_1(BlockQ8_0 w, BlockQ8_1 x) {
    int acc = 0;
    for (uint u = 0u; u < 8u; ++u) {
        uint wu = uint(w.qs[2u * u]) | (uint(w.qs[2u * u + 1u]) << 16u);
        acc += dotPacked4x8EXT(int(wu), int(x.qs[u]));
    }
    return float(w.d) * float(x.d) * float(acc);
}

float sc_dot_q4_k_q8_1(BlockQ4_K w, BlockQ8_1Buf xbuf, uint x_blk0) {
    float dw   = float(w.d);
    float dmin = float(w.dmin);
    float sum  = 0.0;

    for (uint jg = 0u; jg < 4u; ++jg) {
        uint sc0, mn0, sc1, mn1;
        sc_get_scale_min_k4(2u * jg,      w.scales, sc0, mn0);
        sc_get_scale_min_k4(2u * jg + 1u, w.scales, sc1, mn1);

        BlockQ8_1 x0 = xbuf.b[x_blk0 + 2u * jg];
        BlockQ8_1 x1 = xbuf.b[x_blk0 + 2u * jg + 1u];

        int acc0 = 0;
        int acc1 = 0;
        uint qbase = jg * 8u;
        for (uint u = 0u; u < 8u; ++u) {
            uint qw = w.qs[qbase + u];
            acc0 += dotPacked4x8EXT(int(qw & 0x0F0F0F0Fu),         int(x0.qs[u]));
            acc1 += dotPacked4x8EXT(int((qw >> 4u) & 0x0F0F0F0Fu), int(x1.qs[u]));
        }
        sum += dw * float(sc0) * float(x0.d) * float(acc0) - dmin * float(mn0) * float(x0.s);
        sum += dw * float(sc1) * float(x1.d) * float(acc1) - dmin * float(mn1) * float(x1.s);
    }
    return sum;
}

float sc_dot_q5_k_q8_1(BlockQ5_K w, BlockQ8_1Buf xbuf, uint x_blk0) {
    float dw   = float(w.d);
    float dmin = float(w.dmin);
    float sum  = 0.0;

    for (uint jg = 0u; jg < 4u; ++jg) {
        uint sc0, mn0, sc1, mn1;
        sc_get_scale_min_k4(2u * jg,      w.scales, sc0, mn0);
        sc_get_scale_min_k4(2u * jg + 1u, w.scales, sc1, mn1);

        BlockQ8_1 x0 = xbuf.b[x_blk0 + 2u * jg];
        BlockQ8_1 x1 = xbuf.b[x_blk0 + 2u * jg + 1u];

        int acc0 = 0;
        int acc1 = 0;
        uint qbase = jg * 8u;
        uint sh0   = 2u * jg;
        uint sh1   = 2u * jg + 1u;
        for (uint u = 0u; u < 8u; ++u) {
            uint qw = w.qs[qbase + u];
            uint hw = w.qh[u];
            uint w0 = (qw & 0x0F0F0F0Fu)         | (((hw >> sh0) & 0x01010101u) << 4u);
            uint w1 = ((qw >> 4u) & 0x0F0F0F0Fu) | (((hw >> sh1) & 0x01010101u) << 4u);
            acc0 += dotPacked4x8EXT(int(w0), int(x0.qs[u]));
            acc1 += dotPacked4x8EXT(int(w1), int(x1.qs[u]));
        }
        sum += dw * float(sc0) * float(x0.d) * float(acc0) - dmin * float(mn0) * float(x0.s);
        sum += dw * float(sc1) * float(x1.d) * float(acc1) - dmin * float(mn1) * float(x1.s);
    }
    return sum;
}

float sc_dot_iq4_xs_q8_1(BlockIQ4_XS w, BlockQ8_1Buf xbuf, uint x_blk0) {
    float dw  = float(w.d);
    float sum = 0.0;

    for (uint ib = 0u; ib < 8u; ++ib) {
        uint ls = ((uint(w.scales_l[ib >> 1u]) >> (4u * (ib & 1u))) & 0xFu)
                | (((uint(w.scales_h) >> (2u * ib)) & 3u) << 4u);
        float dl = dw * float(int(ls) - 32);

        BlockQ8_1 x = xbuf.b[x_blk0 + ib];
        int acc = 0;
        uint qbase = ib * 4u;
        for (uint u = 0u; u < 4u; ++u) {
            uint qw = w.qs[qbase + u];
            uint w_lo = sc_pack_i8x4(
                KVALUES_IQ4NL[(qw)       & 0xFu],
                KVALUES_IQ4NL[(qw >> 8u) & 0xFu],
                KVALUES_IQ4NL[(qw >> 16u) & 0xFu],
                KVALUES_IQ4NL[(qw >> 24u) & 0xFu]
            );
            uint w_hi = sc_pack_i8x4(
                KVALUES_IQ4NL[(qw >> 4u)  & 0xFu],
                KVALUES_IQ4NL[(qw >> 12u) & 0xFu],
                KVALUES_IQ4NL[(qw >> 20u) & 0xFu],
                KVALUES_IQ4NL[(qw >> 28u) & 0xFu]
            );
            acc += dotPacked4x8EXT(int(w_lo), int(x.qs[u]));
            acc += dotPacked4x8EXT(int(w_hi), int(x.qs[4u + u]));
        }
        sum += dl * float(x.d) * float(acc);
    }
    return sum;
}

/* Fine-grained 32-element subblock dot helpers (1 Wave32 lane = 1 subblock of 32 elems) */
float sc_dot_q4_k_sub_q8_1(BlockQ4_KBuf wbuf, uint blk, uint is, BlockQ8_1 x) {
    float dw   = float(wbuf.b[blk].d);
    float dmin = float(wbuf.b[blk].dmin);
    uint sc, mn;
    sc_get_scale_min_k4(is, wbuf.b[blk].scales, sc, mn);
    uint jg    = is >> 1u;
    uint hi    = is & 1u;
    uint qbase = jg * 8u;
    int  acc   = 0;
    if (hi == 0u) {
        for (uint u = 0u; u < 8u; ++u) {
            uint qw = wbuf.b[blk].qs[qbase + u];
            acc += dotPacked4x8EXT(int(qw & 0x0F0F0F0Fu), int(x.qs[u]));
        }
    } else {
        for (uint u = 0u; u < 8u; ++u) {
            uint qw = wbuf.b[blk].qs[qbase + u];
            acc += dotPacked4x8EXT(int((qw >> 4u) & 0x0F0F0F0Fu), int(x.qs[u]));
        }
    }
    return dw * float(sc) * float(x.d) * float(acc) - dmin * float(mn) * float(x.s);
}

float sc_dot_q5_k_sub_q8_1(BlockQ5_KBuf wbuf, uint blk, uint is, BlockQ8_1 x) {
    float dw   = float(wbuf.b[blk].d);
    float dmin = float(wbuf.b[blk].dmin);
    uint sc, mn;
    sc_get_scale_min_k4(is, wbuf.b[blk].scales, sc, mn);
    uint jg    = is >> 1u;
    uint hi    = is & 1u;
    uint qbase = jg * 8u;
    uint sh    = is; /* 2*jg + hi */
    int  acc   = 0;
    if (hi == 0u) {
        for (uint u = 0u; u < 8u; ++u) {
            uint qw = wbuf.b[blk].qs[qbase + u];
            uint hw = wbuf.b[blk].qh[u];
            uint w4 = (qw & 0x0F0F0F0Fu) | (((hw >> sh) & 0x01010101u) << 4u);
            acc += dotPacked4x8EXT(int(w4), int(x.qs[u]));
        }
    } else {
        for (uint u = 0u; u < 8u; ++u) {
            uint qw = wbuf.b[blk].qs[qbase + u];
            uint hw = wbuf.b[blk].qh[u];
            uint w4 = ((qw >> 4u) & 0x0F0F0F0Fu) | (((hw >> sh) & 0x01010101u) << 4u);
            acc += dotPacked4x8EXT(int(w4), int(x.qs[u]));
        }
    }
    return dw * float(sc) * float(x.d) * float(acc) - dmin * float(mn) * float(x.s);
}

float sc_dot_iq4_xs_sub_q8_1(BlockIQ4_XSBuf wbuf, uint blk, uint ib, BlockQ8_1 x) {
    float dw = float(wbuf.b[blk].d);
    uint ls  = ((uint(wbuf.b[blk].scales_l[ib >> 1u]) >> (4u * (ib & 1u))) & 0xFu)
             | (((uint(wbuf.b[blk].scales_h) >> (2u * ib)) & 3u) << 4u);
    float dl = dw * float(int(ls) - 32);

    int acc = 0;
    uint qbase = ib * 4u;
    for (uint u = 0u; u < 4u; ++u) {
        uint qw = wbuf.b[blk].qs[qbase + u];
        uint w_lo = sc_pack_i8x4(
            KVALUES_IQ4NL[(qw)        & 0xFu],
            KVALUES_IQ4NL[(qw >> 8u)  & 0xFu],
            KVALUES_IQ4NL[(qw >> 16u) & 0xFu],
            KVALUES_IQ4NL[(qw >> 24u) & 0xFu]
        );
        uint w_hi = sc_pack_i8x4(
            KVALUES_IQ4NL[(qw >> 4u)  & 0xFu],
            KVALUES_IQ4NL[(qw >> 12u) & 0xFu],
            KVALUES_IQ4NL[(qw >> 20u) & 0xFu],
            KVALUES_IQ4NL[(qw >> 28u) & 0xFu]
        );
        acc += dotPacked4x8EXT(int(w_lo), int(x.qs[u]));
        acc += dotPacked4x8EXT(int(w_hi), int(x.qs[4u + u]));
    }
    return dl * float(x.d) * float(acc);
}

/* Exact IEEE-754 round-to-nearest-even FP32 -> FP16 (avoids GPU driver RTZ bias) */
float16_t sc_to_f16_rte(float x) {
    uint b = floatBitsToUint(x);
    uint a = b & 0x7FFFFFFFu;
    if (a >= 0x38800000u && a < 0x47800000u) {
        b = (b + 0x0FFFu + ((b >> 13u) & 1u)) & 0xFFFFE000u;
        return float16_t(uintBitsToFloat(b));
    }
    return float16_t(x);
}

/* Activation helpers */
float sc_sigmoid(float x) {
    return 1.0 / (1.0 + exp(-x));
}

float sc_silu(float x) {
    return x / (1.0 + exp(-x));
}

float sc_softplus(float x) {
    return (x > 20.0) ? x : log(1.0 + exp(x));
}

/* Exact FP64-rounded frequencies pow(1e7, -2*ic/64) for qwen4exp (0-ULP, prevents 64K phase drift) */
const float SC_IMROPE_FREQ_1E7_64[32] = float[32](
    1.0,             0.604296386,     0.365174115,     0.220673412,
    0.133352146,     0.0805842206,    0.0486967526,    0.0294272713,
    0.0177827943,    0.0107460786,    0.00649381615,   0.0039241896,
    0.00237137382,   0.00143301254,   0.000865964335,  0.000523299095,
    0.000316227757,  0.0001910953,    0.0001154782,    6.97830619e-5,
    4.21696495e-5,   2.54829683e-5,   1.5399266e-5,    9.3057206e-6,
    5.62341347e-6,   3.39820826e-6,   2.05352512e-6,   1.24093776e-6,
    7.49894184e-7,   4.5315835e-7,    2.73841977e-7,   1.65481708e-7
);

/* Interleaved M-RoPE (IMRoPE) angle for NeoX pair index ic in [0, rope_dim/2).
 * sections = [11, 11, 10, 0], rope_dim = 64, theta_base = 1e7. */
float sc_imrope_angle(
    uint  ic,
    uint  rope_dim,
    float theta_base,
    int   pos_t,
    int   pos_h,
    int   pos_w,
    uint  sec0,
    uint  sec1,
    uint  sec2
) {
    uint sect_dims = sec0 + sec1 + sec2;
    uint sector    = (sect_dims > 0u) ? (ic % sect_dims) : 0u;
    int pos = pos_t;
    if ((sector % 3u) == 1u && sector < 3u * sec1) {
        pos = pos_h;
    } else if ((sector % 3u) == 2u && sector < 3u * sec2) {
        pos = pos_w;
    } else {
        pos = pos_t;
    }
    float freq = (rope_dim == 64u && theta_base == 1e7 && ic < 32u)
               ? SC_IMROPE_FREQ_1E7_64[ic]
               : pow(theta_base, -2.0 * float(ic) / float(rope_dim));
    return float(pos) * freq;
}

/* High-precision Cody-Waite range-reduced sin/cos for IMRoPE up to 64K+ context */
void sc_imrope_sincos(
    uint  ic,
    uint  rope_dim,
    float theta_base,
    int   pos_t,
    int   pos_h,
    int   pos_w,
    uint  sec0,
    uint  sec1,
    uint  sec2,
    out float out_c,
    out float out_s
) {
    float ang = sc_imrope_angle(ic, rope_dim, theta_base, pos_t, pos_h, pos_w, sec0, sec1, sec2);
    float k   = round(ang * 0.15915494309189533577);
    float r   = fma(-k, 6.28125, ang);
    r         = fma(-k, 0.0019352436065673828, r);
    r         = fma(-k, 6.35730190941e-8, r);
    out_c     = cos(r);
    out_s     = sin(r);
}

/* Top-3 (value, index) accumulator with deterministic lowest-index tie-breaking */
struct ScTop3 {
    float v0, v1, v2;
    uint  i0, i1, i2;
};

bool sc_argmax_better(float va, uint ia, float vb, uint ib) {
    if (ia == 0xFFFFFFFFu || (va != va)) return false;
    if (ib == 0xFFFFFFFFu) return true;
    return (va > vb) || (va == vb && ia < ib);
}

ScTop3 sc_top3_init() {
    ScTop3 t;
    t.v0 = -3.402823466e+38; t.i0 = 0xFFFFFFFFu;
    t.v1 = -3.402823466e+38; t.i1 = 0xFFFFFFFFu;
    t.v2 = -3.402823466e+38; t.i2 = 0xFFFFFFFFu;
    return t;
}

void sc_top3_insert(inout ScTop3 t, float v, uint idx) {
    if (sc_argmax_better(v, idx, t.v0, t.i0)) {
        t.v2 = t.v1; t.i2 = t.i1;
        t.v1 = t.v0; t.i1 = t.i0;
        t.v0 = v;    t.i0 = idx;
    } else if (sc_argmax_better(v, idx, t.v1, t.i1)) {
        t.v2 = t.v1; t.i2 = t.i1;
        t.v1 = v;    t.i1 = idx;
    } else if (sc_argmax_better(v, idx, t.v2, t.i2)) {
        t.v2 = v;    t.i2 = idx;
    }
}
