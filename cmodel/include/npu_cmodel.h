#ifndef NPU_CMODEL_H
#define NPU_CMODEL_H

#include <stddef.h>
#include <stdint.h>
#include "npu_numeric.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NPU_CMODEL_VERSION_MAJOR 1u
#define NPU_CMODEL_VERSION_MINOR 0u

#define NPU_REF_BUS_DATA_BITS 64u
#define NPU_REF_BUS_BYTES 8u
#define NPU_REF_L1_BYTES (2u * 1024u * 1024u)
#ifndef NPU_REF_L1_BANKS
#define NPU_REF_L1_BANKS 16u
#endif
#define NPU_REF_L1_RD_LATENCY 5u
#define NPU_REF_MATRIX_PHYSICAL_PES 16u
/* GROUP_REQUANT RTL: one pipelined scale lane, one column per clock. */
#define NPU_REF_MATRIX_SCALE_LANES 1u
#define NPU_REF_MATRIX_SCALE_COLUMN_II 1u
#define NPU_REF_MATRIX_SCALE_DRAIN_CYCLES 9u
#define NPU_REF_MT 8u
#define NPU_REF_KT 16u
#define NPU_REF_NT 8u
#define NPU_REF_VLANES 8u
#define NPU_REF_CME_LANES 4u
#define NPU_REF_CME_MAX_LENGTH 65536u
#define NPU_REF_TASK_NUM 32u
#define NPU_REF_DESC_SLOTS 32u
#define NPU_REF_CFE_FIFO_DEPTH 8u
#define NPU_REF_DMA_OUTSTANDING 16u
#define NPU_REF_MIF_OUTSTANDING 16u
#define NPU_REF_DMA_MAX_BURST_BEATS 256u
#define NPU_REF_L1_STARVE_LIMIT 64u
#define NPU_REF_CME_SCRATCH_ELEMS 4096u
#define NPU_PROGRAM_CONTEXT_MAX_TOKENS 262144u
#define NPU_CMD_FIELD_CONTEXT_GUARD 53u
#define NPU_CMD_FIELD_DYNAMIC_A8_INLINE 56u
#define NPU_CONTEXT_PATCH_MAGIC UINT32_C(0x00c025a7)
#define NPU_CONTEXT_LOOP_MAGIC UINT32_C(0x00c025b0)
#define NPU_CONTEXT_PATCH_TARGET_SRC0_AREF 0u
#define NPU_CONTEXT_PATCH_TARGET_DST_AREF 1u
#define NPU_CONTEXT_PATCH_TARGET_ONLINE_VALID_LENGTH 2u
#define NPU_CONTEXT_PATCH_LOOP_RELATIVE 0x80u
#define NPU_CONTEXT_LOOP_NONE 0u
#define NPU_CONTEXT_LOOP_BEGIN 1u
#define NPU_CONTEXT_LOOP_END 2u

#define NPU_MAX_TASKS 32u
#define NPU_EVENT_NUM 255u
#define NPU_EVENT_NONE_ID 255u
#define NPU_EVENT_NONE_GENERATION 15u
#define NPU_MAX_DMA_RANK 5u
#define NPU_TIMEOUT_CLASS_NUM 16u
#define NPU_ENGINE_COUNT 5u

/* Versioned token-dynamic W4A8 Matrix profile (little-endian ``MQR4``). */
#define NPU_MATRIX_MQR4_MAGIC UINT32_C(0x3452514d)
#define NPU_MATRIX_MQR4_VERSION 1u
#define NPU_MATRIX_MQR4_FIXED_PROFILE_VERSION 2u
#define NPU_MATRIX_MQR4_COMPACT_PROFILE_VERSION 3u
#define NPU_MATRIX_MQR4_DESC_VERSION_TILED 2u
#define NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE 3u
#define NPU_MATRIX_MQR4_DESC_VERSION_COMPACT_WIDE_BATCH 4u
#define NPU_MATRIX_MQR4_MAX_BATCH_ROWS 4u
#define NPU_MATRIX_MQR4_GROUP_SIZE 128u
#define NPU_MATRIX_MQR4_HEADER_BYTES 64u
#define NPU_MATRIX_MQR4_ENTRY_BYTES 8u
#define NPU_MATRIX_MQR4_COMPACT_ENTRY_BYTES 4u
#define NPU_MATRIX_MQR4_WIDE_BYTES 16u
#define NPU_MATRIX_MQR4_COMPACT_WIDE_BYTES 8u
#define NPU_MATRIX_MQR4_STATE_BYTES 64u
#define NPU_MATRIX_MQR4_SUMMARY_BYTES 32u
#define NPU_MATRIX_MQR4_STATE_MAGIC UINT32_C(0x5354344d)
#define NPU_MATRIX_MQR4_STATE_A8_READY (1u << 0)
#define NPU_RMS_A8_STATE_STATIC_OUTPUT_SCALE (1u << 1)
#define NPU_MATRIX_MQR4_STATE_REDUCED (1u << 1)

typedef enum {
    NPU_MATRIX_MQR4_PHASE_PREP = 0,
    NPU_MATRIX_MQR4_PHASE_ACCUM = 1,
    NPU_MATRIX_MQR4_PHASE_REDUCE = 2,
    NPU_MATRIX_MQR4_PHASE_FINAL = 3
} npu_matrix_mqr4_phase_t;

#define NPU_DONE_PARTIAL_DEST (1u << 0)
#define NPU_DONE_FAULT_ADDR_IS_L1 (1u << 1)
#define NPU_DONE_ABORT_DRAINED (1u << 2)

typedef enum {
    /* Code 0 is packed signed INT4; unused dtype fields remain zero-filled. */
    NPU_DTYPE_INT4 = 0,
    NPU_DTYPE_INT8 = 1,
    NPU_DTYPE_INT32 = 2,
    NPU_DTYPE_INT16 = 3,
    NPU_DTYPE_RESERVED = NPU_DTYPE_INT4
} npu_dtype_t;

typedef enum {
    NPU_SPACE_L1 = 0,
    NPU_SPACE_DDR = 1
} npu_space_t;

typedef enum {
    NPU_ROUND_NEAREST_EVEN = 0,
    NPU_ROUND_TO_ZERO = 1,
    NPU_ROUND_TO_POS_INF = 2,
    NPU_ROUND_TO_NEG_INF = 3
} npu_round_mode_t;

/*
 * Observable FP32 checkpoints for Complex Engine approx_mode=0.
 * All *_bits fields contain the exact IEEE 754 binary32 bit pattern.
 * A valid flag is zero when the corresponding function took a special-case
 * path that does not execute range reduction or Newton iterations.
 */
typedef struct {
    uint8_t exp_valid;
    uint8_t reciprocal_valid;
    uint8_t rsqrt_valid;
    uint8_t f2i_valid;
    int32_t exp_k;
    uint32_t exp_r_bits;
    uint32_t reciprocal_newton_bits;
    uint32_t rsqrt_newton_bits;
    uint32_t f2i_input_bits;
} npu_mode0_trace_t;

typedef enum {
    NPU_OVERFLOW_SATURATE = 0,
    NPU_OVERFLOW_ERROR = 1,
    NPU_OVERFLOW_WRAP = 2
} npu_overflow_mode_t;

typedef enum {
    NPU_STATUS_SUCCESS = 0x00,
    NPU_STATUS_ILLEGAL_OPCODE = 0x01,
    NPU_STATUS_BAD_DESC = 0x02,
    NPU_STATUS_BAD_SHAPE = 0x03,
    NPU_STATUS_ADDR_FAULT = 0x04,
    NPU_STATUS_BUS_DECERR = 0x05,
    NPU_STATUS_BUS_SLVERR = 0x06,
    NPU_STATUS_DTYPE_UNSUPPORTED = 0x07,
    NPU_STATUS_DEPENDENCY_FAILED = 0x08,
    NPU_STATUS_TIMEOUT = 0x09,
    NPU_STATUS_ABORTED = 0x0a,
    NPU_STATUS_L1_ECC_UNCORRECTABLE = 0x0b,
    NPU_STATUS_NUMERIC_EXCEPTION = 0x0c,
    NPU_STATUS_ADDR_OVERLAP = 0x0d,
    NPU_STATUS_BUSY = 0x80,
    NPU_STATUS_NOT_FOUND = 0x81
} npu_status_t;

typedef enum {
    NPU_ENGINE_CONTROL = 0,
    NPU_ENGINE_DMA = 1,
    NPU_ENGINE_MATRIX = 2,
    NPU_ENGINE_VECTOR = 3,
    NPU_ENGINE_COMPLEX = 4
} npu_engine_t;

typedef enum {
    NPU_CTRL_NOP = 0x00,
    NPU_CTRL_EVENT_SIGNAL = 0x01,
    NPU_CTRL_EVENT_REARM = 0x02,
    NPU_CTRL_EVENT_JOIN = 0x03,
    NPU_CTRL_GLOBAL_FENCE = 0x04,
    NPU_CTRL_SET_WEIGHT_WINDOW = 0x05,
    NPU_CTRL_SET_KV_WINDOW = 0x06,
    NPU_CTRL_EVENT_REARM_RANGE = 0x08
} npu_control_opcode_t;

typedef enum {
    NPU_DMA_COPY_1D = 0x20,
    NPU_DMA_COPY_ND = 0x21,
    NPU_DMA_FILL = 0x22,
    NPU_DMA_TRANSPOSE_2D = 0x23,
    NPU_DMA_PACK = 0x24,
    NPU_DMA_SPLIT = 0x25,
    NPU_DMA_GATHER_ND = 0x28,
    NPU_DMA_SCATTER_ND = 0x29
} npu_dma_opcode_t;

typedef enum {
    NPU_MATRIX_GEMM = 0x40,
    NPU_MATRIX_BMM = 0x41,
    NPU_MATRIX_GEMM_ACCUM = 0x42,
    NPU_MATRIX_GEMM_ZERO = 0x43,
    NPU_MATRIX_GEMM_ZERO_LOCAL = 0x44,
    NPU_MATRIX_GEMM_ACCUM_HOLD = 0x45,
    NPU_MATRIX_DIRECT_GEMM = 0x46,
    NPU_MATRIX_MQR4_GEMM = 0x47
} npu_matrix_opcode_t;

typedef enum {
    NPU_VECTOR_ADD = 0x60,
    NPU_VECTOR_SUB = 0x61,
    NPU_VECTOR_MUL = 0x62,
    NPU_VECTOR_FMA = 0x63,
    NPU_VECTOR_MAX = 0x64,
    NPU_VECTOR_MIN = 0x65,
    NPU_VECTOR_CMP = 0x66,
    NPU_VECTOR_SELECT = 0x67,
    NPU_VECTOR_CLAMP = 0x68,
    NPU_VECTOR_RELU = 0x69
} npu_vector_opcode_t;

typedef enum {
    NPU_COMPLEX_ACT = 0x80,
    NPU_COMPLEX_SOFTMAX = 0x81,
    NPU_COMPLEX_NORM = 0x82,
    NPU_COMPLEX_ROPE = 0x83,
    NPU_COMPLEX_STAT = 0x84,
    NPU_COMPLEX_I2F = 0x85,
    NPU_COMPLEX_F2I = 0x85,
    NPU_COMPLEX_ADD_RESCALE = 0x86,
    NPU_COMPLEX_MUL_RESCALE = 0x87,
    NPU_COMPLEX_REQUANTIZE = 0x88,
    NPU_COMPLEX_FP32_ADD = 0x89,
    NPU_COMPLEX_FP32_SUM = 0x8a,
    NPU_COMPLEX_FP32_MAC = 0x8b,
    NPU_COMPLEX_FP32_REQUANTIZE = 0x8c,
    NPU_COMPLEX_ARGMAX = 0x8d,
    NPU_COMPLEX_FP32_REDUCE_MAC = 0x8e,
    NPU_COMPLEX_MIXED_FMA = 0x8f,
    NPU_COMPLEX_ONLINE_SOFTMAX_PV = 0x90,
    NPU_COMPLEX_DYNAMIC_A8 = 0x91,
    NPU_COMPLEX_FP32_MUL_SCALE = 0x92
} npu_complex_opcode_t;

typedef enum {
    NPU_DMA_CONVERT_NONE = 0,
    NPU_DMA_SIGN_EXTEND = 1,
    NPU_DMA_SATURATE_NARROW = 2,
    NPU_DMA_CONVERT_RESERVED = 3
} npu_dma_convert_t;

typedef enum {
    NPU_BROADCAST_NONE = 0,
    NPU_BROADCAST_SCALAR = 1,
    NPU_BROADCAST_ROW = 2,
    NPU_BROADCAST_FEATURE = 3
} npu_broadcast_t;

typedef enum {
    NPU_COMPARE_EQ = 0,
    NPU_COMPARE_NE = 1,
    NPU_COMPARE_LT = 2,
    NPU_COMPARE_LE = 3,
    NPU_COMPARE_GT = 4,
    NPU_COMPARE_GE = 5
} npu_compare_t;

typedef enum {
    NPU_FUNC_SIGMOID = 0,
    NPU_FUNC_TANH = 1,
    NPU_FUNC_GELU = 2,
    NPU_FUNC_SILU = 3,
    NPU_FUNC_SOFTMAX = 4,
    NPU_FUNC_LAYERNORM = 5,
    NPU_FUNC_RMSNORM = 6,
    NPU_FUNC_STAT_SUM = 7,
    NPU_FUNC_STAT_MAX = 8,
    NPU_FUNC_STAT_SUMSQ = 9,
    NPU_FUNC_RECIPROCAL = 10,
    NPU_FUNC_RECIPROCAL_SQRT = 11,
    NPU_FUNC_ADD_RESCALE = 12,
    NPU_FUNC_MUL_RESCALE = 13,
    NPU_FUNC_REQUANTIZE = 14,
    NPU_FUNC_ROPE = 15,
    NPU_FUNC_FP32_ADD = 16,
    NPU_FUNC_FP32_SUM = 17,
    NPU_FUNC_FP32_MAC = 18,
    NPU_FUNC_FP32_REQUANTIZE = 19,
    NPU_FUNC_ARGMAX = 20,
    NPU_FUNC_MIXED_FMA = 21,
    NPU_FUNC_I2F = 22,
    NPU_FUNC_F2I = 22,
    NPU_FUNC_ONLINE_SOFTMAX_PV = 23,
    NPU_FUNC_DYNAMIC_A8 = 24,
    /* Fused symmetric INT16 RMSNorm producer for per-token A8 Matrix input.
     * It shares NPU_COMPLEX_DYNAMIC_A8 and is selected by the external
     * descriptor function field. */
    NPU_FUNC_RMS_A8 = 25,
    /* Cached-table execution form of SiLU.  Numeric semantics are identical
     * to NPU_FUNC_SILU; only the RTL scheduling promise differs. */
    NPU_FUNC_SILU_STREAM = 26
} npu_function_t;

typedef enum {
    NPU_COMPLEX_SLICE_SINGLE = 0,
    NPU_COMPLEX_SLICE_REDUCE0_PARTIAL = 1,
    NPU_COMPLEX_SLICE_REDUCE0_FINAL = 2,
    NPU_COMPLEX_SLICE_REDUCE1_PARTIAL = 3,
    NPU_COMPLEX_SLICE_REDUCE1_FINAL = 4,
    NPU_COMPLEX_SLICE_OUTPUT_PARTIAL = 5,
    NPU_COMPLEX_SLICE_OUTPUT_FINAL = 6
} npu_complex_slice_role_t;

/* Persistent Complex state for chunked causal attention.  src0 is raw
 * binary32 QK scores; src1 is raw binary32 V rows at 64 lanes/256 bytes.
 * UPDATE maintains max, sum and numerator in L1; FINAL normalizes once. */
#define NPU_ONLINE_SOFTMAX_PV_LANES 64u
#define NPU_ONLINE_SOFTMAX_PV_STATE_MAGIC UINT32_C(0x4f535056)
#define NPU_ONLINE_SOFTMAX_PV_STATE_BYTES 320u
#define NPU_ONLINE_SOFTMAX_PV_STATE_NUMERATOR_OFFSET 16u

typedef enum {
    NPU_ONLINE_SOFTMAX_PV_INIT_UPDATE = 0,
    NPU_ONLINE_SOFTMAX_PV_UPDATE = 1,
    NPU_ONLINE_SOFTMAX_PV_FINAL = 2
} npu_online_softmax_pv_mode_t;

typedef enum {
    NPU_MASK_NONE = 0,
    NPU_MASK_BOOLEAN = 1,
    NPU_MASK_CAUSAL = 2,
    NPU_MASK_VALID_LENGTH = 3
} npu_mask_mode_t;

typedef enum {
    NPU_ALL_MASK_WRITE_ZERO = 0,
    NPU_ALL_MASK_ERROR = 1
} npu_all_mask_mode_t;

typedef enum {
    NPU_SCALE_NONE = 0,
    NPU_SCALE_PER_TENSOR = 1,
    NPU_SCALE_PER_ROW = 2,
    NPU_SCALE_PER_FEATURE = 3
} npu_scale_mode_t;

#define NPU_QADD_PARAMS_MAGIC UINT32_C(0x31444151)
#define NPU_QADD_PARAMS_BYTES 64u
#define NPU_QMUL_PARAMS_MAGIC UINT32_C(0x314c4d51)
#define NPU_QMUL_PARAMS_BYTES 64u
#define NPU_QREQUANT_PARAMS_MAGIC UINT32_C(0x31515251)
#define NPU_QREQUANT_PARAMS_BYTES 64u
#define NPU_QACT_PARAMS_MAGIC UINT32_C(0x31544151)
#define NPU_QACT_PARAMS_BYTES 64u
/* QLT1 reuses the 64-byte QACT record and assigns word 7 to an optional
 * 256-byte compiler-generated SiLU table in L1. */
#define NPU_QACT_LUT_PARAMS_MAGIC UINT32_C(0x31544c51)
#define NPU_QSOFTMAX_PARAMS_MAGIC UINT32_C(0x314d5351)
#define NPU_QSOFTMAX_PARAMS_BYTES 64u
#define NPU_QNORM_PARAMS_MAGIC UINT32_C(0x314d4e51)
#define NPU_QNORM_PARAMS_BYTES 64u
#define NPU_QFP32_REQUANT_PARAMS_MAGIC UINT32_C(0x31524651)
/* QFR2 uses exact binary32-ratio integer RNE, without reciprocal approximation. */
#define NPU_QFP32_REQUANT_EXACT_PARAMS_MAGIC UINT32_C(0x32524651)
#define NPU_QFP32_REQUANT_PARAMS_BYTES 64u

typedef struct {
    uint32_t magic;
    int32_t input0_offset;
    int32_t input1_offset;
    int32_t output_offset;
    int32_t input0_multiplier;
    int32_t input1_multiplier;
    int32_t output_multiplier;
    int32_t input0_shift;
    int32_t input1_shift;
    int32_t output_shift;
    int32_t left_shift;
    int32_t activation_min;
    int32_t activation_max;
    uint32_t reserved[3];
} npu_qadd_params_t;

_Static_assert(sizeof(npu_qadd_params_t) == NPU_QADD_PARAMS_BYTES,
               "npu_qadd_params_t must occupy one 64-byte record");

typedef struct {
    uint32_t magic;
    int32_t input0_offset;
    int32_t input1_offset;
    int32_t output_offset;
    int32_t output_multiplier;
    int32_t output_shift;
    int32_t activation_min;
    int32_t activation_max;
    uint32_t reserved[8];
} npu_qmul_params_t;

_Static_assert(sizeof(npu_qmul_params_t) == NPU_QMUL_PARAMS_BYTES,
               "npu_qmul_params_t must occupy one 64-byte record");

typedef struct {
    uint32_t magic;
    int32_t output_offset;
    int32_t output_multiplier;
    int32_t output_shift;
    int32_t activation_min;
    int32_t activation_max;
    uint32_t reserved[10];
} npu_qrequant_params_t;

_Static_assert(sizeof(npu_qrequant_params_t) == NPU_QREQUANT_PARAMS_BYTES,
               "npu_qrequant_params_t must occupy one 64-byte record");

typedef struct {
    uint32_t magic;
    uint32_t input_scale_bits;
    uint32_t output_scale_bits;
    int32_t input_zero_point;
    int32_t output_zero_point;
    uint32_t input_clip_min_bits;
    uint32_t input_clip_max_bits;
    uint32_t lut_addr;
    uint32_t reserved[8];
} npu_qact_params_t;

_Static_assert(sizeof(npu_qact_params_t) == NPU_QACT_PARAMS_BYTES,
               "npu_qact_params_t must occupy one 64-byte record");

typedef struct {
    uint32_t magic;
    uint32_t input_scale_bits;
    uint32_t output_scale_bits;
    int32_t input_zero_point;
    int32_t output_zero_point;
    uint32_t reserved[11];
} npu_qsoftmax_params_t;

_Static_assert(sizeof(npu_qsoftmax_params_t) == NPU_QSOFTMAX_PARAMS_BYTES,
               "npu_qsoftmax_params_t must occupy one 64-byte record");

typedef struct {
    uint32_t magic;
    uint32_t input_scale_bits;
    uint32_t gamma_scale_bits;
    uint32_t beta_scale_bits;
    uint32_t output_scale_bits;
    uint32_t epsilon_bits;
    int32_t input_zero_point;
    int32_t gamma_zero_point;
    int32_t beta_zero_point;
    int32_t output_zero_point;
    uint32_t reserved[6];
} npu_qnorm_params_t;

_Static_assert(sizeof(npu_qnorm_params_t) == NPU_QNORM_PARAMS_BYTES,
               "npu_qnorm_params_t must occupy one 64-byte record");

typedef struct {
    uint32_t magic;
    uint32_t output_scale_bits;
    int32_t output_zero_point;
    int32_t activation_min;
    int32_t activation_max;
    uint32_t output_layout;
    uint32_t reserved[10];
} npu_qfp32_requant_params_t;

_Static_assert(sizeof(npu_qfp32_requant_params_t) ==
                   NPU_QFP32_REQUANT_PARAMS_BYTES,
               "npu_qfp32_requant_params_t must occupy one 64-byte record");

typedef enum {
    NPU_EVENT_FREE = 0,
    NPU_EVENT_RESERVED = 1,
    NPU_EVENT_SUCCESS = 2,
    NPU_EVENT_FAILED = 3,
    NPU_EVENT_UNUSED = NPU_EVENT_FREE,
    NPU_EVENT_PENDING = NPU_EVENT_RESERVED
} npu_event_state_t;

typedef enum {
    NPU_TASK_FREE = 0,
    NPU_TASK_WAITING = 1,
    NPU_TASK_RUNNING = 2,
    NPU_TASK_TERMINAL = 3
} npu_task_state_t;

typedef struct {
    uint8_t id;
    uint8_t generation;
} npu_event_ref_t;

typedef struct {
    npu_space_t space;
    npu_dtype_t dtype;
    uint64_t addr;
    uint64_t region_bytes;
    uint32_t row_stride_bytes;
    uint32_t elem_stride_bytes;
    uint32_t batch_stride_bytes;
} npu_tensor_t;

typedef struct {
    uint32_t multiplier;
    int8_t shift;
} npu_requant_t;

typedef struct {
    uint64_t desc_addr;
    uint16_t command_id;
    npu_engine_t engine;
    uint8_t opcode;
    uint16_t header_flags;
    npu_event_ref_t wait_event[2];
    npu_event_ref_t signal_event;
    uint8_t header_version;
    uint8_t timeout_class;
    uint32_t user_tag;
    uint64_t inline_payload_lo;
    uint16_t inline_payload_hi;
    uint8_t inline_format;
    /* Set for every compact cmd128 command, including opcodes whose payload
     * is an external descriptor pointer.  Compact events carry IDs only and
     * therefore require generation resolution at submission time. */
    uint8_t compact_format;
    npu_dtype_t inline_dtype;
} npu_cmd_t;

typedef struct {
    npu_event_ref_t event0;
    npu_event_ref_t event1;
    npu_event_ref_t target;
    uint8_t join_mode;
    uint8_t engine_mask;
    uint8_t address_window;
} npu_control_desc_t;

typedef struct {
    uint8_t rank;
    npu_space_t src_space;
    npu_space_t dst_space;
    npu_dtype_t src_dtype;
    npu_dtype_t dst_dtype;
    npu_dma_convert_t convert_mode;
    uint64_t src_addr;
    uint64_t index_addr;
    uint64_t dst_addr;
    uint64_t src_region_bytes;
    uint64_t dst_region_bytes;
    uint32_t shape[NPU_MAX_DMA_RANK];
    uint32_t src_stride_bytes[NPU_MAX_DMA_RANK];
    uint32_t dst_stride_bytes[NPU_MAX_DMA_RANK];
    uint64_t fill_value;
    uint32_t segment_count;
    uint32_t segment_bytes;
    uint32_t segment_stride;
    uint32_t block_count;
    uint32_t block_bytes;
    uint16_t burst_beats;
    uint8_t max_outstanding;
} npu_dma_desc_t;

typedef struct {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t batch_count;
    npu_tensor_t a;
    npu_tensor_t b;
    npu_tensor_t c;
    npu_tensor_t src2;
    uint64_t bias_addr;
    uint32_t bias_count;
    uint32_t bias_stride_bytes;
    uint64_t requant_addr;
    uint32_t requant_count;
    uint32_t requant_region_bytes;
    uint8_t b_tiled;
    uint8_t direct_panel_layout;
    uint8_t direct_accumulate_c;
    uint8_t direct_compact_a;
    uint8_t direct_compact_c;
    uint8_t direct_b_int4;
    uint8_t direct_b_q6;
    uint8_t direct_q4_block_partials;
    uint8_t direct_awq_grouped_requant;
    uint8_t direct_compact_requant;
    uint8_t direct_ultra_compact_requant;
    uint8_t transpose_a;
    uint8_t transpose_b;
    uint8_t bias_enable;
    uint8_t residual_enable;
    uint8_t accum_from_src2;
    uint8_t final_output;
    uint8_t relu_enable;
    uint8_t requant_enable;
    uint8_t inline_requant_enable;
    uint32_t inline_requant_multiplier;
    int8_t inline_requant_shift;
    npu_round_mode_t round_mode;
    npu_overflow_mode_t overflow_mode;
    int32_t output_zero_point;
} npu_matrix_desc_t;

/*
 * CModel golden descriptor for the v11/v19 Matrix arithmetic contract.
 *
 * source contains IEEE-754 binary32 words in INT32 containers.  weights use
 * the existing group-major, N-tile-major Direct W4 panels; a complete
 * group-128 by 16-column panel occupies 1024 bytes.  output contains compact
 * INT16 codes.  output, common_shifts and wide_accumulators may reside in DDR
 * for a vocabulary-wide LM head; activation_codes remains in L1 beside the
 * source row.  No hidden heap allocation is performed.
 *
 * The MQR4 profile starts with a 64-byte header followed by group-major
 * entries.  Each entry stores {float32 weight_scale, int8 zero_point,
 * reserved[3]}.  Header words are magic, version, group size, group count,
 * columns, flags, clipping-ratio bits, entry bytes, then eight zero words.
 * Flag bit zero selects a separate binary32 bias vector.
 */
typedef struct {
    uint8_t descriptor_version;
    uint8_t first_tile;
    uint8_t last_tile;
    uint8_t reserved;
    uint32_t rows;
    uint32_t n;
    uint32_t k;
    npu_tensor_t source;
    npu_tensor_t weights;
    npu_tensor_t output;
    npu_tensor_t activation_codes;
    npu_tensor_t common_shifts;
    npu_tensor_t wide_accumulators;
    npu_space_t profile_space;
    uint64_t profile_addr;
    uint64_t profile_region_bytes;
    npu_space_t bias_space;
    uint64_t bias_addr;
    uint64_t bias_region_bytes;
    npu_space_t output_scale_space;
    uint64_t output_scale_addr;
    uint64_t output_scale_region_bytes;
    uint32_t tile_column_base;
    uint32_t tile_columns;
    uint32_t phase;
    uint32_t total_tiles;
    npu_tensor_t state;
    npu_tensor_t summaries;
} npu_matrix_mqr4_desc_t;

typedef struct {
    double activation_scale;
    float output_scale;
    uint8_t row_shift;
    uint8_t output_shift;
} npu_matrix_mqr4_trace_t;

typedef struct {
    uint32_t rows;
    uint32_t length;
    uint32_t valid_length;
    npu_tensor_t src0;
    npu_tensor_t src1;
    npu_tensor_t src2;
    npu_tensor_t dst;
    npu_tensor_t mask;
    npu_broadcast_t broadcast0;
    npu_broadcast_t broadcast1;
    npu_broadcast_t broadcast2;
    npu_compare_t compare_mode;
    npu_overflow_mode_t overflow_mode;
    int32_t scalar0;
    int32_t scalar1;
    int32_t clamp_min;
    int32_t clamp_max;
    uint32_t src0_scale_bits;
    uint32_t src1_scale_bits;
    uint32_t src2_scale_bits;
    uint32_t dst_scale_bits;
    uint8_t src1_from_scalar0;
    uint8_t src2_from_scalar1;
    uint8_t mask_enable;
    uint8_t mask_false_keep_dst;
} npu_vector_desc_t;

typedef struct {
    uint32_t rows;
    uint32_t length;
    uint32_t valid_length;
    npu_function_t function;
    npu_tensor_t src0;
    npu_tensor_t src1;
    npu_tensor_t src2;
    npu_tensor_t dst;
    npu_tensor_t mask;
    npu_tensor_t valid_lengths;
    float src0_scale;
    float src1_scale;
    float src2_scale;
    float dst_scale;
    int32_t src0_zero_point;
    int32_t src1_zero_point;
    int32_t src2_zero_point;
    int32_t dst_zero_point;
    float epsilon;
    float input_clip_min;
    float input_clip_max;
    npu_round_mode_t round_mode;
    npu_overflow_mode_t overflow_mode;
    npu_scale_mode_t scale_mode;
    npu_mask_mode_t mask_mode;
    npu_all_mask_mode_t all_mask_mode;
    npu_broadcast_t src1_broadcast;
    uint64_t src0_scale_table_addr;
    uint64_t dst_scale_table_addr;
    uint64_t quant_params_addr;
    uint32_t query_position_base;
    uint32_t key_position_base;
    uint32_t query_position_step;
    uint32_t scratch_request_elems;
    uint8_t approx_mode;
    uint8_t stats_mode;
    uint8_t beta_enable;
    uint8_t strict_numeric;
    uint8_t quantized_add;
    uint8_t quantized_mul;
    uint8_t quantized_requant;
    uint8_t quantized_activation;
    uint8_t quantized_softmax;
    uint8_t quantized_norm;
    uint8_t quantized_fp32_requant;
    uint8_t slice_role;
    uint8_t fp32_src0_i32;
    uint8_t fp32_row_scale_enable;
    uint8_t fp32_argmax_input;
    uint8_t matrix_tiled_c_input;
    uint8_t matrix_compact_a;
    uint8_t mixed_input_fixed;
    uint8_t mixed_output_fixed;
    uint8_t mixed_input_fraction_bits;
    uint8_t mixed_output_fraction_bits;
    /* ONLINE_SOFTMAX_PV may consume the compact INT16 attention path.  The
     * two scales are powers of two decoded from the inline metadata; the
     * legacy INT32 raw-binary32 path leaves online_int16 clear. */
    uint8_t online_int16;
    int8_t online_score_exponent;
    int8_t online_value_exponent;
} npu_complex_desc_t;

typedef union {
    npu_control_desc_t control;
    npu_dma_desc_t dma;
    npu_matrix_desc_t matrix;
    npu_matrix_mqr4_desc_t matrix_mqr4;
    npu_vector_desc_t vector;
    npu_complex_desc_t complex;
} npu_desc_u;

typedef struct {
    npu_cmd_t cmd;
    npu_desc_u desc;
    uint16_t desc_bytes;
    uint8_t desc_version;
    uint8_t allow_inplace;
    uint8_t allow_partial_dest;
} npu_task_request_t;

typedef struct {
    uint32_t l1_bytes;
    uint16_t l1_banks;
    uint8_t l1_read_latency;
    uint8_t mt;
    uint8_t kt;
    uint8_t nt;
    uint8_t vector_lanes;
    uint8_t cme_lanes;
    uint8_t task_entries;
    uint8_t descriptor_slots;
    uint8_t cfe_fifo_depth;
    uint8_t dma_outstanding;
    uint8_t mif_outstanding;
    uint16_t dma_max_burst_beats;
    uint16_t l1_starve_limit;
    uint16_t cme_scratch_elems;
    uint32_t timeout_cycles[NPU_TIMEOUT_CLASS_NUM];
    uint16_t ddr_read_latency;
    uint16_t ddr_write_latency;
    uint16_t cfe_beat_timeout;
    uint8_t matrix_physical_pes; /* 与 RTL PHYSICAL_PE_COUNT 相同：4/8/16/128。 */
    uint8_t online_pv_lanes; /* 独立PV FP32物理lane：4或8；不改变其他Complex的双lane算术。 */
} npu_config_t;

typedef struct {
    uint8_t core_reset_n;
    uint8_t noc_reset_n;
    uint8_t cmd_valid;
    uint64_t cmd_data;
    uint8_t cmd_first;
    uint8_t cmd_last;
    uint8_t cmd_rsp_ready;
} npu_host_inputs_t;

typedef struct {
    uint8_t cmd_ready;
    uint8_t cmd_rsp_valid;
    uint64_t cmd_rsp_data;
    uint64_t cycle;
} npu_host_outputs_t;

typedef struct {
    uint8_t have_low_beat;
    uint8_t response_valid;
    uint64_t low_beat;
    uint64_t response_data;
    uint32_t wait_cycles;
} npu_cfe_model_t;

typedef struct {
    uint64_t core_active_cycles;
    uint64_t cmd_accepted;
    uint64_t task_success;
    uint64_t task_failed;
    uint64_t dma_read_bytes;
    uint64_t dma_write_bytes;
    /*
     * Per-command DDR timing classification.  These are submission-time
     * estimates using the reference DMA transaction model, rather than
     * sampled AXI bus cycles.  They make it possible to distinguish a
     * contiguous 64-beat candidate from accesses that must pay the scalar
     * path because of conversion, layout, or alignment.
     */
    uint64_t dma_stream_read_bytes;
    uint64_t dma_stream_read_transactions;
    uint64_t dma_stream_read_estimated_cycles;
    uint64_t dma_scalar_read_bytes;
    uint64_t dma_scalar_read_estimated_cycles;
    uint64_t dma_scalar_write_bytes;
    uint64_t dma_scalar_write_estimated_cycles;
    uint64_t dma_l1_source_estimated_cycles;
    uint64_t dma_l1_destination_estimated_cycles;
    uint64_t dma_element_estimated_cycles;
    uint64_t dma_fixed_estimated_cycles;
    uint64_t dma_active_cycles;
    uint64_t dma_compute_overlap_cycles;
    uint64_t dma_stall_cycles;
    uint64_t l1_bank_stall_cycles;
    uint64_t matrix_mac_active_cycles;
    uint64_t matrix_accum_active_cycles;
    uint64_t matrix_overlap_cycles;
    uint64_t matrix_complex_overlap_cycles;
    uint64_t matrix_hazard_stall_cycles;
    uint64_t matrix_operand_stall_cycles;
    uint64_t ive_active_cycles;
    uint64_t cme_fp_active_cycles;
    uint64_t cme_l1_stall_cycles;
    uint64_t int_saturate_count;
    uint64_t all_mask_row_count;
    uint64_t ecc_corrected_count;
} npu_perf_t;

typedef struct {
    npu_event_state_t state;
    uint8_t generation;
    npu_status_t status;
    uint16_t waiter_count;
    uint16_t producer_task_id;
} npu_event_entry_t;

typedef struct {
    uint16_t command_id;
    npu_status_t status;
    uint32_t user_tag;
    uint64_t submit_cycle;
    uint64_t start_cycle;
    uint64_t end_cycle;
    uint64_t progress;
    uint64_t fault_addr;
    uint32_t error_info;
    uint16_t done_flags;
} npu_task_result_t;

typedef struct {
    npu_task_state_t state;
    npu_task_request_t request;
    npu_task_result_t result;
    uint64_t submit_seq;
    uint64_t estimated_cycles;
    uint64_t remaining_cycles;
    uint64_t matrix_accum_cycles;
    uint64_t fence_error_seq;
    npu_status_t fence_error_status;
    uint8_t matrix_in_accum;
    uint8_t matrix_context;
    uint8_t waiters_released;
} npu_task_slot_t;

/* Storage is kept at two entries for source compatibility.  The production
 * Matrix interface dispatches only context zero. */
#define NPU_MATRIX_CONTEXT_COUNT 2u
#define NPU_MATRIX_CONTEXT_INVALID UINT8_MAX

typedef struct {
    npu_config_t config;
    uint8_t *l1;
    size_t l1_size;
    uint8_t *ddr;
    size_t ddr_size;
    uint64_t gaddr_base[6];
    uint64_t weight_base_root;
    uint8_t weight_window;
    uint64_t kv_base_root;
    uint8_t kv_window;
    uint64_t gaddr_addr_base;
    uint64_t gaddr_addr_limit;
    uint64_t cycle;
    uint64_t next_submit_seq;
    int16_t active_slot[NPU_ENGINE_COUNT];
    int16_t matrix_active_slot[NPU_MATRIX_CONTEXT_COUNT];
    int16_t matrix_accum_slot;
    uint8_t matrix_next_context;
    uint8_t matrix_next_pe_context;
    npu_task_slot_t tasks[NPU_MAX_TASKS];
    npu_event_entry_t events[NPU_EVENT_NUM];
    npu_perf_t perf;
    npu_numeric_state_t numeric;
    uint16_t numeric_command_id;
    npu_cfe_model_t cfe;
    uint8_t descriptor_diagnostic_mode;
    uint8_t mqr4_validation_cache_enabled;
    uint8_t mqr4_validation_cache_valid;
    npu_matrix_mqr4_desc_t mqr4_validation_cache_desc;
    float mqr4_validation_cache_clipping;
    uint8_t mqr4_validation_cache_bias_enable;
    /* Last admitted v2/v3 Matrix descriptor used by cmd128 field 54. */
    uint8_t mqr4_continue_cache_valid;
    npu_matrix_mqr4_desc_t mqr4_continue_cache_desc;
    /* First ACCUM/tile0 template used by cmd128 field 55 MQR4_INLINE. */
    uint8_t mqr4_template_cache_valid;
    npu_matrix_mqr4_desc_t mqr4_template_cache_desc;

    /*
     * Private Matrix Engine state for one M<=64, N<=64 INT32 partial-sum
     * block. The cache is not part of L1 and is valid only between
     * GEMM_ZERO_LOCAL, GEMM_ACCUM_HOLD, and the consuming GEMM_ACCUM.
     */
    int32_t matrix_psum_cache[64u * 64u];
    uint64_t matrix_psum_c_addr;
    uint32_t matrix_psum_m;
    uint32_t matrix_psum_n;
    uint32_t matrix_psum_ldc_bytes;
    uint8_t matrix_psum_valid;
    uint8_t matrix_psum_has_data;
    uint8_t matrix_execution_context;

    /* One serialized CME slice transaction. Static command streams use
     * phase-specific instructions, while these registers retain only the
     * small global reduction state between them. */
    float cme_slice_lane_sum[NPU_REF_CME_LANES];
    float cme_slice_max;
    float cme_slice_mean;
    float cme_slice_inverse;
    int64_t cme_slice_integer;
    uint64_t cme_slice_sumsq;
    uint32_t cme_slice_fp32_sum_bits;
    uint8_t cme_slice_sum_wide;
    uint8_t cme_slice_fp16_special;
    uint32_t cme_slice_argmax_index;
    uint32_t cme_slice_argmax_value_bits;
    uint64_t cme_slice_qparams_addr;
    uint32_t cme_slice_total_count;
    uint32_t cme_slice_phase_count;
    uint32_t cme_slice_output_count;
    uint8_t cme_slice_active;
    uint8_t cme_slice_opcode;
    uint8_t cme_slice_function;
    uint8_t cme_slice_dtype;
    uint8_t cme_slice_argmax_fp32;
    uint8_t cme_slice_argmax_tiled_c;
    uint8_t cme_slice_expected_role;
    uint8_t cme_slice_any_valid;
    uint8_t cme_slice_sumsq_overflow;

    /*
     * Private, temporary fault recorder used by the cycle adapters. Public
     * callers must leave this field untouched.
     */
    void *internal_fault_capture;

    /*
     * Private, temporary 64-bit access recorder used by data-side cycle
     * adapters. Public callers must leave this field untouched.
     */
    void *internal_bus_trace;
} npu_model_t;

void npu_config_reference(npu_config_t *config);
npu_status_t npu_model_init(npu_model_t *model,
                            const npu_config_t *config,
                            uint8_t *l1,
                            size_t l1_size,
                            uint8_t *ddr,
                            size_t ddr_size);
/*
 * Configure the five relocatable global-address selectors and the inclusive
 * 64-bit-beat address range visible to the functional model.
 */
npu_status_t npu_model_set_global_address_config(
    npu_model_t *model,
    const uint64_t gaddr_base[6],
    uint64_t address_base,
    uint64_t address_limit);
void npu_model_reset(npu_model_t *model);

npu_event_ref_t npu_event_none(void);
/*
 * producer_task_id is the 12-bit value stored by the Event Table.  Invalid
 * arguments return NPU_STATUS_BAD_DESC without changing the selected entry.
 */
npu_status_t npu_event_reserve(npu_model_t *model,
                               uint8_t event_id,
                               uint8_t generation,
                               uint16_t producer_task_id);
npu_status_t npu_event_rearm(npu_model_t *model,
                             uint8_t event_id,
                             uint8_t generation);
/*
 * status must be one of the terminal status codes from NPU_STATUS_SUCCESS
 * through NPU_STATUS_ADDR_OVERLAP.  Invalid status values leave the reserved
 * event unchanged.
 */
npu_status_t npu_event_signal(npu_model_t *model,
                              npu_event_ref_t event,
                              npu_status_t status);

npu_status_t npu_cmd_decode(uint64_t low_beat,
                            uint64_t high_beat,
                            npu_cmd_t *cmd);
/*
 * Explicit decoder for descriptor-based diagnostic tests.  Runtime command
 * submission always uses npu_cmd_decode() and the current 128-bit instruction format.
 */
npu_status_t npu_cmd_decode_descriptor(uint64_t low_beat,
                                       uint64_t high_beat,
                                       npu_cmd_t *cmd);
void npu_cmd_encode(const npu_cmd_t *cmd,
                    uint64_t *low_beat,
                    uint64_t *high_beat);

npu_status_t npu_model_submit(npu_model_t *model,
                              const npu_task_request_t *request);
npu_status_t npu_model_submit_wire(npu_model_t *model,
                                   uint64_t low_beat,
                                   uint64_t high_beat);
void npu_model_cycle_io(npu_model_t *model,
                        const npu_host_inputs_t *inputs,
                        npu_host_outputs_t *outputs);
void npu_model_step(npu_model_t *model, uint64_t cycles);

/*
 * Advance at most max_cycles while stopping at the next scheduler-visible
 * event.  Long, deterministic engine countdown intervals are collapsed into
 * one host operation; cycle counters, overlap counters and completion order
 * remain identical to repeated npu_model_step(model, 1).  The return value is
 * the number of simulated cycles advanced.
 */
uint64_t npu_model_step_to_event(npu_model_t *model,
                                 uint64_t max_cycles);
npu_status_t npu_model_run(npu_model_t *model, uint64_t max_cycles);
/* Decode the sequencer-only CONTEXT_GUARD cmd128 pseudo-command.  A normal
 * hardware command returns SUCCESS with is_guard=0.  A valid guard returns
 * is_guard=1 and supplies its predicate result plus the following command
 * count to skip. */
npu_status_t npu_program_context_guard_decode(
    uint64_t command_low,
    uint64_t command_high,
    uint32_t position,
    uint32_t valid_tokens,
    uint8_t *is_guard,
    uint8_t *take_guard,
    uint16_t *skip_commands);
/* Decode a sequencer-only CONTEXT_PATCH record. */
npu_status_t npu_program_context_patch_decode(
    uint64_t command_low,
    uint64_t command_high,
    uint8_t *is_patch,
    uint8_t *target,
    uint8_t *wrap_log2,
    uint16_t *stride_bytes,
    int32_t *position_bias);
/* Decode fixed-program attention-loop metadata.  BEGIN precedes exactly
 * body_commands records; END immediately follows that body.  Hardware
 * repeats the same physical body ceil(valid_tokens / 2^chunk_log2) times. */
npu_status_t npu_program_context_loop_decode(
    uint64_t command_low,
    uint64_t command_high,
    uint8_t *loop_kind,
    uint16_t *body_commands,
    uint8_t *chunk_log2);
/* Apply decoded patch metadata to the following command.  The patch adds
 * (position + position_bias) * stride_bytes to either the source-0 or
 * destination AREF's low 24-bit byte offset.  A negative effective position
 * is rejected; guards in a reusable graph skip such commands until the
 * corresponding KV chunk exists. */
npu_status_t npu_program_context_patch_apply(
    uint64_t command_low,
    uint64_t command_high,
    uint32_t position,
    uint8_t target,
    uint8_t wrap_log2,
    uint16_t stride_bytes,
    int32_t position_bias,
    uint64_t *patched_low,
    uint64_t *patched_high);
/* Apply target-2 to an ONLINE_SOFTMAX_PV command.  INT16 metadata [6:0]
 * carries valid_length-1; raw-FP32 preserves zero for a full chunk and uses
 * a nonzero [6:0] field as the runtime tail length. */
npu_status_t npu_program_context_patch_apply_valid_length(
    uint64_t command_low,
    uint64_t command_high,
    uint32_t valid_tokens,
    int32_t position_bias,
    uint64_t *patched_low,
    uint64_t *patched_high);
/*
 * Execute one already-submitted MATRIX_MQR4_GEMM task immediately through
 * the decoded task slot.  This functional integration path advances the
 * model clock by the task estimate but does not synthesize per-cycle overlap
 * counters.  It requires that the selected task be the model's only live
 * task and have no event dependencies, and acknowledges it before return.
 */
npu_status_t npu_model_execute_mqr4_functional(
    npu_model_t *model,
    uint16_t command_id,
    npu_task_result_t *result);
int npu_model_idle(const npu_model_t *model);
npu_status_t npu_model_query(npu_model_t *model,
                             uint16_t command_id,
                             int acknowledge,
                             npu_task_result_t *result);
/*
 * Return the functional scheduler's reference cycle count.  Intermediate
 * addition and multiplication saturate at UINT64_MAX instead of wrapping.
 */
uint64_t npu_estimate_task_cycles(const npu_model_t *model,
                                  const npu_task_request_t *request);

npu_status_t npu_dma_execute(npu_model_t *model,
                             uint8_t opcode,
                             const npu_dma_desc_t *desc,
                             uint64_t *progress);
npu_status_t npu_matrix_execute(npu_model_t *model,
                                uint8_t opcode,
                                const npu_matrix_desc_t *desc,
                                uint64_t *progress);
npu_status_t npu_matrix_mqr4_wide_dynamic_execute(
    npu_model_t *model,
    const npu_matrix_mqr4_desc_t *desc,
    npu_matrix_mqr4_trace_t *trace,
    uint64_t *progress);
npu_status_t npu_matrix_mqr4_tiled_execute(
    npu_model_t *model,
    const npu_matrix_mqr4_desc_t *desc,
    npu_matrix_mqr4_trace_t *trace,
    uint64_t *progress);
npu_status_t npu_vector_execute(npu_model_t *model,
                                uint8_t opcode,
                                const npu_vector_desc_t *desc,
                                uint64_t *progress);
npu_status_t npu_complex_execute(npu_model_t *model,
                                 uint8_t opcode,
                                 const npu_complex_desc_t *desc,
                                 uint64_t *progress);

npu_status_t npu_tensor_read(const npu_model_t *model,
                             const npu_tensor_t *tensor,
                             uint32_t batch,
                             uint32_t row,
                             uint32_t element,
                             int32_t *value);
npu_status_t npu_tensor_write(npu_model_t *model,
                              const npu_tensor_t *tensor,
                              uint32_t batch,
                              uint32_t row,
                              uint32_t element,
                              int32_t value);

int64_t npu_round_shift(int64_t value,
                        int32_t shift,
                        npu_round_mode_t mode);
npu_status_t npu_cast_integer(npu_model_t *model,
                              int64_t value,
                              npu_dtype_t dtype,
                              npu_overflow_mode_t mode,
                              int32_t *result);

float npu_exp_approx(float x);
float npu_reciprocal_approx(float x);
float npu_rsqrt_approx(float x);
void npu_mode0_trace_clear(npu_mode0_trace_t *trace);
float npu_exp_approx_traced(float x,
                            npu_mode0_trace_t *trace);
float npu_reciprocal_approx_traced(
    float x, npu_mode0_trace_t *trace);
float npu_rsqrt_approx_traced(float x,
                              npu_mode0_trace_t *trace);
float npu_sigmoid_approx(float x);
float npu_tanh_approx(float x);
float npu_gelu_approx(float x);
float npu_silu_approx(float x);
int npu_float_is_finite_positive(float x);
int32_t npu_float_to_int(float x, npu_round_mode_t mode);
int32_t npu_float_to_int_traced(
    float x, npu_round_mode_t mode,
    npu_mode0_trace_t *trace);

#ifdef __cplusplus
}
#endif

#endif
