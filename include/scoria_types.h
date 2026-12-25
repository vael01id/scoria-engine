#ifndef SCORIA_TYPES_H
#define SCORIA_TYPES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* qwen4exp (Qwen4-35B-A3B AD-IQ4_XS) exact architecture constants */
#define SC_N_LAYERS_MAIN        40U
#define SC_N_LAYERS_MTP         1U
#define SC_N_LAYERS             41U
#define SC_N_EXPERTS            256U
#define SC_N_EXPERTS_USED       8U
#define SC_N_TOTAL_EXPERTS      (SC_N_LAYERS * SC_N_EXPERTS) /* 10,496 */

#define SC_HIDDEN_SIZE          2048U
#define SC_HC_COUNT             4U
#define SC_HC_WIDTH             (SC_HIDDEN_SIZE * SC_HC_COUNT) /* 8,192 */
#define SC_HC_LOW_RANK          256U
#define SC_MOE_FF_DIM           512U
#define SC_SHARED_FF_DIM        512U

#define SC_N_HEADS_Q            16U
#define SC_N_HEADS_KV           2U
#define SC_HEAD_DIM             256U
#define SC_ROPE_DIM             64U

#define SC_QSA_INTERVAL         4U
#define SC_QSA_COMPRESS_RATIO   4U
#define SC_QSA_TOP_K            2048U
#define SC_QSA_IDX_HEADS        4U
#define SC_QSA_IDX_DIM          128U

#define SC_SSM_K_HEADS          16U
#define SC_SSM_V_HEADS          32U
#define SC_SSM_D_STATE          128U
#define SC_SSM_INNER_SIZE       4096U
#define SC_SSM_CONV_KERNEL      4U

#define SC_PLE_LAYER            1U
#define SC_PLE_NGRAM_SIZE       3U
#define SC_PLE_HEADS_PER_NGRAM  8U
#define SC_PLE_N_HEADS          16U
#define SC_PLE_DIM              128U
#define SC_PLE_CONV_KERNEL      4U
#define SC_PLE_CONV_DILATION    3U
#define SC_PLE_TOTAL_ROWS       160003584ULL
#define SC_PLE_ROW_BYTES        80U

#define SC_VOCAB_SIZE           248320U

#define SC_SECTOR_SIZE          4096ULL
#define SC_GGUF_DEFAULT_ALIGN   32ULL

/* Routed expert projection slots and exact 3 size classes (gate+up+down) */
#define SC_EXP_GATE             0U
#define SC_EXP_UP               1U
#define SC_EXP_DOWN             2U
#define SC_EXP_N_PROJS          3U

#define SC_EXP_CLASS_A_BYTES    1703936U /* 1,664 KiB: L3..32  (IQ4_XS*2 + Q4_K) */
#define SC_EXP_CLASS_B_BYTES    2162688U /* 2,112 KiB: L0..2, L33..39 (Q5_K*3)   */
#define SC_EXP_CLASS_C_BYTES    3342336U /* 3,264 KiB: L40 MTP (Q8_0*3)          */

#define SC_EXL3_EXP_MAGIC       0x33584353U /* "SCX3" */
#define SC_EXL3_EXP_HDR_BYTES   16384U      /* 16 KiB: suh/svh + 1KB meta/pad */
#define SC_EXP_EXL3_S_BYTES     1064960U    /* 1,040 KiB: EXL3-KFC small bucket */
#define SC_EXP_EXL3_M_BYTES     1327104U    /* 1,296 KiB: EXL3-KFC med bucket   */
#define SC_EXP_EXL3_L_BYTES     1720320U    /* 1,680 KiB: EXL3-KFC large bucket */
#define SC_EXP_EXL3_MTP_BYTES   802816U     /* 784 KiB:   EXL3-KFC MTP 2.0 bpw  */

/* GGML tensor quantization types (binary IDs per ggml/GGUF v3 spec) */
typedef enum {
    SC_TYPE_F32    = 0,
    SC_TYPE_F16    = 1,
    SC_TYPE_Q4_0   = 2,
    SC_TYPE_Q4_1   = 3,
    SC_TYPE_Q5_0   = 6,
    SC_TYPE_Q5_1   = 7,
    SC_TYPE_Q8_0   = 8,
    SC_TYPE_Q8_1   = 9,
    SC_TYPE_Q2_K   = 10,
    SC_TYPE_Q3_K   = 11,
    SC_TYPE_Q4_K   = 12,
    SC_TYPE_Q5_K   = 13,
    SC_TYPE_Q6_K   = 14,
    SC_TYPE_IQ4_XS = 23,
    SC_TYPE_BF16   = 30,
    SC_TYPE_KBVQ   = 31,
    SC_TYPE_Q3_S   = 32,
    SC_TYPE_EXL3   = 33,
    SC_TYPE_COUNT  = 34
} sc_ggml_type_t;

/* Packed quantization block layouts for the 5 quantized active types */
#pragma pack(push, 1)
typedef struct {
    uint16_t d;         /* fp16 scale */
    uint16_t m;         /* fp16 min */
    uint8_t  qs[16];    /* 32 x 4-bit weights */
} sc_block_q4_1_t;

typedef struct {
    uint16_t d;         /* fp16 scale */
    int8_t   qs[32];    /* 32 x 8-bit weights */
} sc_block_q8_0_t;

typedef struct {
    uint8_t  scales[16]; /* 16 x (4-bit scale | 4-bit min << 4) for 16 sub-blocks of 16 */
    uint8_t  qs[64];     /* 256 x 2-bit weights */
    uint16_t d;          /* fp16 super-block scale */
    uint16_t dmin;       /* fp16 super-block min */
} sc_block_q2_k_t;

typedef struct {
    uint16_t d;         /* fp16 super-block scale */
    uint16_t dmin;      /* fp16 super-block min */
    uint8_t  scales[12];
    uint8_t  qs[128];   /* 256 x 4-bit weights */
} sc_block_q4_k_t;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];    /* 256 x 1-bit high bits */
    uint8_t  qs[128];   /* 256 x 4-bit low bits */
} sc_block_q5_k_t;

typedef struct {
    uint16_t d;         /* fp16 super-block scale */
    uint16_t scales_h;  /* 8 x 2-bit high scale bits */
    uint8_t  scales_l[4]; /* 8 x 4-bit low scale bits */
    uint8_t  qs[128];   /* 256 x 4-bit non-linear indices */
} sc_block_iq4_xs_t;
#pragma pack(pop)

_Static_assert(sizeof(sc_block_q4_1_t)   == 20,  "Q4_1 block size");
_Static_assert(sizeof(sc_block_q8_0_t)   == 34,  "Q8_0 block size");
_Static_assert(sizeof(sc_block_q2_k_t)   == 84,  "Q2_K block size");
_Static_assert(sizeof(sc_block_q4_k_t)   == 144, "Q4_K block size");
_Static_assert(sizeof(sc_block_q5_k_t)   == 176, "Q5_K block size");
_Static_assert(sizeof(sc_block_iq4_xs_t) == 136, "IQ4_XS block size");

/* P6-4 KBVQ-MoE 2.50-bpw Vector Quantization block (80 B / 256 weights = 10 x 8B aligned) */
typedef struct {
    uint16_t d;       /* FP16 superblock scale */
    uint8_t  sc[6];   /* 48 bits = 8 x 6-bit per-32-weight subblock: [4:0] scale (0..31), [5] cb_id (0..1) */
    uint8_t  qh[8];   /* 64 high bits: qh[ib] bit j = bit 8 of 9-bit index idx[ib*8 + j] */
    uint8_t  idx[64]; /* 64 low 8-bit VQ indices -> 9-bit int8x4 in cb[cb_id][idx9] */
} sc_block_kbvq_t;
_Static_assert(sizeof(sc_block_kbvq_t) == 80, "sc_block_kbvq_t must be 80 bytes");

/* P7-5 Q3_S 3.50-bpw signed symmetric 3-bit superblock (112 B / 256 weights = 7 x 16B aligned) */
typedef struct {
    uint16_t d;          /* FP16 superblock scale */
    uint16_t pad;        /* 0 (keeps 4B/16B alignment) */
    uint8_t  scales[12]; /* 16 x 6-bit signed scales (-32..+31, stored biased +32) */
    uint32_t qh[8];      /* 256 x 1-bit high bit: qh[ib] bit (8*j+g) = bit 2 of w[ib*32 + 4*g + j] */
    uint32_t qs[16];     /* 256 x 2-bit low bits: qs[ib*2 + (g>>2)] bits [8*j+2*(g&3)+1 : 8*j+2*(g&3)] */
} sc_block_q3_s_t;
_Static_assert(sizeof(sc_block_q3_s_t) == 112, "sc_block_q3_s_t must be 112 bytes");

typedef struct {
    uint32_t    block_size;
    uint32_t    type_size;
    const char *name;
} sc_type_traits_t;

static inline sc_type_traits_t sc_ggml_type_traits(uint32_t type) {
    switch (type) {
        case SC_TYPE_F32:    return (sc_type_traits_t){ 1U,   4U,   "F32"    };
        case SC_TYPE_Q4_1:   return (sc_type_traits_t){ 32U,  20U,  "Q4_1"   };
        case SC_TYPE_Q8_0:   return (sc_type_traits_t){ 32U,  34U,  "Q8_0"   };
        case SC_TYPE_Q2_K:   return (sc_type_traits_t){ 256U, 84U,  "Q2_K"   };
        case SC_TYPE_Q4_K:   return (sc_type_traits_t){ 256U, 144U, "Q4_K"   };
        case SC_TYPE_Q5_K:   return (sc_type_traits_t){ 256U, 176U, "Q5_K"   };
        case SC_TYPE_IQ4_XS: return (sc_type_traits_t){ 256U, 136U, "IQ4_XS" };
        case SC_TYPE_BF16:   return (sc_type_traits_t){ 1U,   2U,   "BF16"   };
        case SC_TYPE_KBVQ:   return (sc_type_traits_t){ 256U, 80U,  "KBVQ"   };
        case SC_TYPE_Q3_S:   return (sc_type_traits_t){ 256U, 112U, "Q3_S"   };
        case SC_TYPE_EXL3:   return (sc_type_traits_t){ 256U, 0U,   "EXL3"   };
        default:             return (sc_type_traits_t){ 0U,   0U,   "UNKNOWN"};
    }
}

static inline uint64_t sc_tensor_nbytes(uint32_t type, const uint64_t dims[4], uint32_t n_dims) {
    sc_type_traits_t tr = sc_ggml_type_traits(type);
    if (tr.block_size == 0 || n_dims == 0 || n_dims > 4) return 0;
    if (dims[0] % tr.block_size != 0) return 0;
    uint64_t row_bytes = (dims[0] / tr.block_size) * (uint64_t)tr.type_size;
    uint64_t n_rows = 1;
    for (uint32_t i = 1; i < n_dims; ++i) n_rows *= dims[i];
    return row_bytes * n_rows;
}

/* 4KB-aligned direct I/O slice descriptor (32 bytes, power-of-2 stride) */
typedef struct {
    uint64_t file_off;     /* exact byte offset inside shard */
    uint64_t aligned_off;  /* file_off & ~4095ULL */
    uint32_t logical_len;  /* exact slice payload length */
    uint32_t aligned_len;  /* ((head_pad + logical_len) + 4095ULL) & ~4095ULL */
    uint16_t head_pad;     /* (uint16_t)(file_off - aligned_off) */
    uint8_t  shard_id;     /* 0 = Shard 1, 1 = Shard 2 */
    uint8_t  ggml_type;    /* sc_ggml_type_t */
    uint32_t reserved;
} sc_slice_loc_t;

_Static_assert(sizeof(sc_slice_loc_t) == 32, "sc_slice_loc_t must be 32 bytes");

static inline sc_slice_loc_t sc_make_slice_loc(
    uint64_t file_off,
    uint32_t logical_len,
    uint8_t  shard_id,
    uint8_t  ggml_type
) {
    uint64_t aligned_off = file_off & ~(SC_SECTOR_SIZE - 1ULL);
    uint16_t head_pad    = (uint16_t)(file_off - aligned_off);
    uint32_t aligned_len = (uint32_t)((((uint64_t)head_pad + logical_len) + (SC_SECTOR_SIZE - 1ULL))
                                      & ~(SC_SECTOR_SIZE - 1ULL));
    return (sc_slice_loc_t){
        .file_off    = file_off,
        .aligned_off = aligned_off,
        .logical_len = logical_len,
        .aligned_len = aligned_len,
        .head_pad    = head_pad,
        .shard_id    = shard_id,
        .ggml_type   = ggml_type
    };
}

#endif /* SCORIA_TYPES_H */
