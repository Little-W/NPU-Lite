#ifndef NPU_DRIVER_H
#define NPU_DRIVER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NPU_DRV_CMD128_BYTES 16u
#define NPU_DRV_CMD128_BEATS 2u
#define NPU_DRV_EVENT_NONE UINT8_C(0xff)
#define NPU_DRV_MAX_EVENT_ID UINT8_C(0xfe)
#define NPU_DRV_MAX_COMMAND_ID UINT16_C(0x03ff)
#define NPU_DRV_FULL_WSTRB UINT8_C(0xff)
#define NPU_DRV_PAYLOAD_HI_MASK UINT16_C(0xffff)
#define NPU_DRV_PHYS_ADDR_BITS 40u
#define NPU_DRV_PHYS_ADDR_MASK UINT64_C(0x000000ffffffffff)
#define NPU_DRV_L1_ADDR_MAX UINT64_C(0x00000000001fffff)

#define NPU_DRV_HEADER_IRQ_SUCCESS UINT8_C(0x08)
#define NPU_DRV_HEADER_IRQ_ERROR UINT8_C(0x04)
#define NPU_DRV_HEADER_STRICT_NUMERIC UINT8_C(0x02)
#define NPU_DRV_HEADER_ORDERED UINT8_C(0x01)
#define NPU_DRV_HEADER_FLAGS_MASK UINT8_C(0x0f)

/*
 * Offsets are relative to the NPU AXI Slave base address. Command FIFO
 * writes use AWSIZE=3, AWBURST=FIXED, and WSTRB=0xff. AWADDR remains at
 * NPU_DRV_CMD_FIFO_DATA for all beats in one burst.
 */
#define NPU_DRV_CMD_FIFO_DATA UINT32_C(0x020000)
#define NPU_DRV_CMD_RSP_FIFO UINT32_C(0x020008)
#define NPU_DRV_CMD_FIFO_STATUS UINT32_C(0x020010)
#define NPU_DRV_CMD_FIFO_MIN_BURST_BEATS 2u
#define NPU_DRV_CMD_FIFO_MAX_BURST_BEATS 16u
#define NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS 8u
#define NPU_DRV_NO_FAILED_COMMAND SIZE_MAX
#define NPU_DRV_GADDR_BASE_COUNT 6u
#define NPU_DRV_GADDR_REGION_OFFSET_BYTES (UINT64_C(1) << 24)

/* Local System Controller register offsets on the 64-bit system bus. */
#define NPU_DRV_REG_NPU_VERSION UINT32_C(0x0000)
#define NPU_DRV_REG_ISA_FEATURE UINT32_C(0x0008)
#define NPU_DRV_REG_BUS_CONFIG UINT32_C(0x0010)
#define NPU_DRV_REG_L1_CONFIG UINT32_C(0x0018)
#define NPU_DRV_REG_MATRIX_CONFIG UINT32_C(0x0020)
#define NPU_DRV_REG_VECTOR_CONFIG UINT32_C(0x0028)
#define NPU_DRV_REG_CME_CONFIG UINT32_C(0x0030)
#define NPU_DRV_REG_CORE_CONTROL UINT32_C(0x0040)
#define NPU_DRV_REG_CORE_STATUS UINT32_C(0x0048)
#define NPU_DRV_REG_INPUT_BASE UINT32_C(0x0058)
#define NPU_DRV_REG_WEIGHT_BASE UINT32_C(0x0060)
#define NPU_DRV_REG_WORK_BASE UINT32_C(0x0068)
#define NPU_DRV_REG_OUTPUT_BASE UINT32_C(0x0070)
#define NPU_DRV_REG_KV_BASE UINT32_C(0x0078)
#define NPU_DRV_REG_M_AXI_ADDR_BASE UINT32_C(0x0080)
#define NPU_DRV_REG_M_AXI_ADDR_LIMIT UINT32_C(0x0088)
#define NPU_DRV_REG_IRQ_STATUS UINT32_C(0x00a0)
#define NPU_DRV_REG_IRQ_MASK UINT32_C(0x00a8)
#define NPU_DRV_REG_FAULT_CMD UINT32_C(0x00b0)
#define NPU_DRV_REG_FAULT_ADDR UINT32_C(0x00b8)
#define NPU_DRV_REG_FAULT_INFO UINT32_C(0x00c0)
#define NPU_DRV_REG_FAULT_CLEAR UINT32_C(0x00c8)
#define NPU_DRV_REG_PARAM_L1_BASE UINT32_C(0x00d0)
#define NPU_DRV_REG_PARAM_L1_LIMIT UINT32_C(0x00d8)
#define NPU_DRV_REG_PARAM_LOCK UINT32_C(0x00e0)
#define NPU_DRV_REG_RESET_REASON UINT32_C(0x00e8)
#define NPU_DRV_REG_L1_HOST_ACCESS_ENABLE UINT32_C(0x00f0)
#define NPU_DRV_REG_FAULT_DETAIL UINT32_C(0x00f8)
#define NPU_DRV_REG_PERF_BASE UINT32_C(0x0100)
#define NPU_DRV_REG_PERF_CONTROL UINT32_C(0x0180)
#define NPU_DRV_REG_TIMEOUT_BASE UINT32_C(0x0200)
#define NPU_DRV_REG_PROGRAM_ADDR UINT32_C(0x0300)
#define NPU_DRV_REG_PROGRAM_COMMAND_COUNT UINT32_C(0x0308)
#define NPU_DRV_REG_PROGRAM_CONTROL UINT32_C(0x0310)
#define NPU_DRV_REG_PROGRAM_STATUS UINT32_C(0x0318)
#define NPU_DRV_REG_PROGRAM_SUBMITTED UINT32_C(0x0320)
#define NPU_DRV_REG_PROGRAM_COMPLETED UINT32_C(0x0328)
#define NPU_DRV_REG_PROGRAM_CONTEXT UINT32_C(0x0330)
/* Numeric diagnostics: W1C category clears status, count and first command. */
#define NPU_DRV_REG_NUMERIC_STATUS UINT32_C(0x0380)
#define NPU_DRV_REG_NUMERIC_SAT_COUNT UINT32_C(0x0388)
#define NPU_DRV_REG_NUMERIC_OVERFLOW_COUNT UINT32_C(0x0390)
#define NPU_DRV_REG_NUMERIC_SCALE_COUNT UINT32_C(0x0398)
#define NPU_DRV_REG_NUMERIC_SAT_COMMAND UINT32_C(0x03a0)
#define NPU_DRV_REG_NUMERIC_OVERFLOW_COMMAND UINT32_C(0x03a8)
#define NPU_DRV_REG_NUMERIC_SCALE_COMMAND UINT32_C(0x03b0)
#define NPU_DRV_NUMERIC_SATURATION UINT64_C(1)
#define NPU_DRV_NUMERIC_OVERFLOW UINT64_C(2)
#define NPU_DRV_NUMERIC_INVALID_SCALE UINT64_C(4)
#define NPU_DRV_NUMERIC_ALL UINT64_C(7)

#define NPU_DRV_PROGRAM_CONTEXT_MAX_TOKENS UINT32_C(262144)

#define NPU_DRV_ISA_DMA_GATHER_ND (UINT64_C(1) << 0u)
#define NPU_DRV_ISA_VROPE (UINT64_C(1) << 1u)
#define NPU_DRV_ISA_I2F (UINT64_C(1) << 2u)
#define NPU_DRV_ISA_CAUSAL_SOFTMAX (UINT64_C(1) << 3u)
#define NPU_DRV_ISA_DESCRIPTOR_CRC (UINT64_C(1) << 4u)
#define NPU_DRV_ISA_DMA_SCATTER_ND (UINT64_C(1) << 5u)
#define NPU_DRV_ISA_SET_KV_WINDOW (UINT64_C(1) << 6u)
/* Opcodes 48..50 carry a final 40-bit physical pointer to a 256-byte
 * descriptor.  This capability does not imply any one descriptor ABI. */
#define NPU_DRV_ISA_EXTERNAL_DESC_256 (UINT64_C(1) << 7u)
#define NPU_DRV_ISA_MQR4_V2 (UINT64_C(1) << 8u)
#define NPU_DRV_ISA_DYNAMIC_A8 (UINT64_C(1) << 9u)
#define NPU_DRV_ISA_PROGRAM_CONTEXT_GUARD (UINT64_C(1) << 10u)
/* MQR4 tile-0 REDUCE/FINAL commands reuse the cached ACCUM descriptor. */
#define NPU_DRV_ISA_MQR4_INLINE (UINT64_C(1) << 11u)
/* Compact DYNAMIC_A8 command; scale remains in the runtime M4TS state. */
#define NPU_DRV_ISA_DYNAMIC_A8_INLINE (UINT64_C(1) << 12u)

#define NPU_DRV_CORE_START UINT64_C(0x1)
#define NPU_DRV_CORE_STOP UINT64_C(0x2)
#define NPU_DRV_CORE_SOFT_RESET UINT64_C(0x4)
#define NPU_DRV_CORE_STATUS_IDLE UINT64_C(0x1)
#define NPU_DRV_CORE_STATUS_SOFT_RESET_BUSY UINT64_C(0x20)
#define NPU_DRV_IRQ_DONE UINT64_C(0x1)
#define NPU_DRV_IRQ_EXCEPTION UINT64_C(0x2)
#define NPU_DRV_IRQ_ERROR UINT64_C(0x4)
#define NPU_DRV_IRQ_ALL UINT64_C(0x7)

#define NPU_DRV_PROGRAM_START UINT64_C(0x1)
#define NPU_DRV_PROGRAM_CLEAR UINT64_C(0x2)
#define NPU_DRV_PROGRAM_STATUS_BUSY UINT64_C(0x1)
#define NPU_DRV_PROGRAM_STATUS_DONE UINT64_C(0x2)
#define NPU_DRV_PROGRAM_STATUS_ERROR UINT64_C(0x4)
#define NPU_DRV_PROGRAM_STATUS_CLEAR_MASK \
    (NPU_DRV_PROGRAM_STATUS_DONE | NPU_DRV_PROGRAM_STATUS_ERROR)
#define NPU_DRV_PROGRAM_COMPLETION_ID UINT16_C(0xffff)

/*
 * Host-visible L1BUF aperture.  The system controller gates this window;
 * software must enable it only while the NPU is idle, for scalar hand-off
 * values such as a decode token ID.  It is not a substitute for bulk DMA.
 */
#define NPU_DRV_L1BUF_HOST_WINDOW UINT32_C(0x100000)
#define NPU_DRV_L1BUF_BYTES UINT32_C(0x200000)

#define NPU_DRV_CTL_WAIT UINT8_C(0x01)
#define NPU_DRV_CTL_QUERY UINT8_C(0x02)
#define NPU_DRV_CTL_FENCE UINT8_C(0x03)
#define NPU_DRV_FENCE_DMA UINT8_C(0x01)
#define NPU_DRV_FENCE_MATRIX UINT8_C(0x02)
#define NPU_DRV_FENCE_VECTOR UINT8_C(0x04)
#define NPU_DRV_FENCE_COMPLEX UINT8_C(0x08)
#define NPU_DRV_FENCE_ALL_ENGINES UINT8_C(0x0f)
#define NPU_DRV_QUERY_STATUS UINT8_C(0)
#define NPU_DRV_QUERY_TAG_EVENT UINT8_C(1)
#define NPU_DRV_QUERY_FAULT_ADDR UINT8_C(2)
#define NPU_DRV_QUERY_PROGRESS UINT8_C(3)
#define NPU_DRV_QUERY_ACK UINT8_C(4)
#define NPU_DRV_QUERY_ERROR_INFO UINT8_C(5)
#define NPU_DRV_QUERY_DONE_FLAGS UINT8_C(6)
#define NPU_DRV_ACKED UINT64_C(0)
#define NPU_DRV_ACK_NOT_TERMINAL UINT64_C(1)
#define NPU_DRV_ACK_NOT_FOUND UINT64_C(2)

typedef enum {
    NPU_DRV_OK = 0,
    NPU_DRV_EINVAL = -1,
    NPU_DRV_ERANGE = -2,
    NPU_DRV_ENOMEM = -3,
    NPU_DRV_EIO = -4,
    NPU_DRV_ETIMEOUT = -5,
    NPU_DRV_EDEVICE = -6,
    NPU_DRV_ENOTSUP = -7
} npu_drv_rc_t;

typedef enum {
    NPU_DRV_DTYPE_INT4 = 0,
    NPU_DRV_DTYPE_INT8 = 1,
    NPU_DRV_DTYPE_INT32 = 2,
    NPU_DRV_DTYPE_INT16 = 3,
    NPU_DRV_DTYPE_RESERVED = NPU_DRV_DTYPE_INT4
} npu_drv_dtype_t;

typedef enum {
    NPU_DRV_BROADCAST_NONE = 0,
    NPU_DRV_BROADCAST_SCALAR = 1,
    NPU_DRV_BROADCAST_ROW = 2,
    NPU_DRV_BROADCAST_FEATURE = 3
} npu_drv_broadcast_t;

typedef enum {
    NPU_DRV_ADD_SATURATE = 0,
    NPU_DRV_ADD_WRAP = 2
} npu_drv_add_overflow_t;

typedef enum {
    NPU_DRV_ACT_SIGMOID = 0,
    NPU_DRV_ACT_TANH = 1,
    NPU_DRV_ACT_GELU = 2,
    NPU_DRV_ACT_SILU = 3,
    NPU_DRV_ACT_SILU_STREAM = 26
} npu_drv_activation_t;

typedef enum {
    NPU_DRV_NORM_LAYERNORM = 0,
    NPU_DRV_NORM_RMSNORM = 1
} npu_drv_norm_t;

typedef enum {
    NPU_DRV_COMPLEX_SLICE_SINGLE = 0,
    NPU_DRV_COMPLEX_SLICE_REDUCE0_PARTIAL = 1,
    NPU_DRV_COMPLEX_SLICE_REDUCE0_FINAL = 2,
    NPU_DRV_COMPLEX_SLICE_REDUCE1_PARTIAL = 3,
    NPU_DRV_COMPLEX_SLICE_REDUCE1_FINAL = 4,
    NPU_DRV_COMPLEX_SLICE_OUTPUT_PARTIAL = 5,
    NPU_DRV_COMPLEX_SLICE_OUTPUT_FINAL = 6
} npu_drv_complex_slice_role_t;

typedef enum {
    NPU_DRV_STAT_SUM = 0,
    NPU_DRV_STAT_MAX = 1,
    NPU_DRV_STAT_SUMSQ = 2
} npu_drv_stat_t;

typedef enum {
    NPU_DRV_OPCODE_NOP = 0,
    NPU_DRV_OPCODE_EVENT_SIGNAL = 1,
    NPU_DRV_OPCODE_EVENT_REARM = 2,
    NPU_DRV_OPCODE_EVENT_JOIN = 3,
    NPU_DRV_OPCODE_GLOBAL_FENCE = 4,
    NPU_DRV_OPCODE_DMA_COPY_1D = 5,
    NPU_DRV_OPCODE_DMA_COPY_ND = 6,
    NPU_DRV_OPCODE_DMA_FILL = 7,
    NPU_DRV_OPCODE_DMA_TRANSPOSE_2D = 8,
    NPU_DRV_OPCODE_DMA_PACK = 9,
    NPU_DRV_OPCODE_DMA_SPLIT = 10,
    NPU_DRV_OPCODE_DMA_GATHER_ND = 11,
    NPU_DRV_OPCODE_MATRIX_GEMM = 12,
    NPU_DRV_OPCODE_MATRIX_BMM = 13,
    NPU_DRV_OPCODE_MATRIX_GEMM_ACCUM = 14,
    NPU_DRV_OPCODE_MATRIX_GEMM_ZERO = 15,
    NPU_DRV_OPCODE_VECTOR_ADD = 16,
    NPU_DRV_OPCODE_VECTOR_SUB = 17,
    NPU_DRV_OPCODE_VECTOR_MUL = 18,
    NPU_DRV_OPCODE_VECTOR_FMA = 19,
    NPU_DRV_OPCODE_VECTOR_MAX = 20,
    NPU_DRV_OPCODE_VECTOR_MIN = 21,
    NPU_DRV_OPCODE_VECTOR_CMP = 22,
    NPU_DRV_OPCODE_VECTOR_SELECT = 23,
    NPU_DRV_OPCODE_VECTOR_CLAMP = 24,
    NPU_DRV_OPCODE_VECTOR_RELU = 25,
    NPU_DRV_OPCODE_COMPLEX_ACT = 26,
    NPU_DRV_OPCODE_COMPLEX_SOFTMAX = 27,
    NPU_DRV_OPCODE_COMPLEX_NORM = 28,
    NPU_DRV_OPCODE_COMPLEX_ROPE = 29,
    NPU_DRV_OPCODE_COMPLEX_STAT = 30,
    NPU_DRV_OPCODE_COMPLEX_I2F = 31,
    NPU_DRV_OPCODE_COMPLEX_F2I = 31,
    NPU_DRV_OPCODE_COMPLEX_ADD_RESCALE = 32,
    NPU_DRV_OPCODE_MATRIX_GEMM_ZERO_LOCAL = 33,
    NPU_DRV_OPCODE_MATRIX_GEMM_ACCUM_HOLD = 34,
    NPU_DRV_OPCODE_MATRIX_DIRECT_GEMM = 35,
    NPU_DRV_OPCODE_COMPLEX_MUL_RESCALE = 36,
    NPU_DRV_OPCODE_COMPLEX_REQUANTIZE = 37,
    NPU_DRV_OPCODE_COMPLEX_FP32_ADD = 38,
    NPU_DRV_OPCODE_COMPLEX_FP32_SUM = 39,
    NPU_DRV_OPCODE_COMPLEX_FP32_MAC = 40,
    NPU_DRV_OPCODE_COMPLEX_FP32_REQUANTIZE = 41,
    NPU_DRV_OPCODE_COMPLEX_ARGMAX = 42,
    NPU_DRV_OPCODE_COMPLEX_FP32_REDUCE_MAC = 43,
    NPU_DRV_OPCODE_CONTROL_SET_WEIGHT_WINDOW = 44,
    NPU_DRV_OPCODE_DMA_SCATTER_ND = 45,
    NPU_DRV_OPCODE_CONTROL_SET_KV_WINDOW = 46,
    NPU_DRV_OPCODE_COMPLEX_MIXED_FMA = 47,
    NPU_DRV_OPCODE_MATRIX_MQR4_GEMM = 48,
    NPU_DRV_OPCODE_COMPLEX_ONLINE_SOFTMAX_PV = 49,
    NPU_DRV_OPCODE_COMPLEX_DYNAMIC_A8 = 50,
    /* Function 25 external descriptor variant of command field 50. */
    NPU_DRV_OPCODE_COMPLEX_RMS_A8 = 50,
    NPU_DRV_OPCODE_COMPLEX_FP32_MUL_SCALE = 51,
    NPU_DRV_OPCODE_CONTROL_EVENT_REARM_RANGE = 52,
    /* Field 53 is reserved for the program sequencer context guard. */
    NPU_DRV_OPCODE_MATRIX_MQR4_CONTINUE = 54,
    /* Cached ACCUM/tile0 template with phase in timeout_class[1:0]. */
    NPU_DRV_OPCODE_MATRIX_MQR4_INLINE = 55,
    /* Three L1 addresses, length, and source dtype in the inline payload. */
    NPU_DRV_OPCODE_COMPLEX_DYNAMIC_A8_INLINE = 56
} npu_drv_opcode_t;

#define NPU_DRV_MQR4_DESC_BYTES 256u
#define NPU_DRV_EXTERNAL_DESC_BYTES 256u
#define NPU_DRV_EXTERNAL_DESC_ADDR_BITS 40u
#define NPU_DRV_MQR4_PHASE_FULL 0u
#define NPU_DRV_MQR4_DESC_VERSION_TILED 2u
#define NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE 3u
#define NPU_DRV_MQR4_DESC_VERSION_COMPACT_WIDE_BATCH 4u
#define NPU_DRV_MQR4_COMPACT_PROFILE_ENTRY_BYTES 4u
#define NPU_DRV_MQR4_COMPACT_WIDE_BYTES 8u
#define NPU_DRV_MQR4_PHASE_PREP 0u
#define NPU_DRV_MQR4_PHASE_ACCUM 1u
#define NPU_DRV_MQR4_PHASE_REDUCE 2u
#define NPU_DRV_MQR4_PHASE_FINAL 3u
#define NPU_DRV_MQR4_STATE_BYTES 64u
#define NPU_DRV_MQR4_SUMMARY_BYTES 32u
#define NPU_DRV_DYNAMIC_A8_DESC_BYTES 256u
#define NPU_DRV_RMS_A8_DESC_BYTES 256u
#define NPU_DRV_M4TS_MAGIC UINT32_C(0x5354344d)
#define NPU_DRV_M4TS_VERSION 2u
#define NPU_DRV_M4TS_A8_READY 0x01u
#define NPU_DRV_M4TS_REDUCED 0x02u

typedef struct {
    uint8_t descriptor_version;
    uint8_t first_tile;
    uint8_t last_tile;
    uint8_t reserved;
    uint64_t source_addr;
    uint64_t weights_addr;
    uint64_t profile_addr;
    uint64_t output_addr;
    uint64_t activation_codes_addr;
    uint64_t wide_accumulators_addr;
    uint64_t common_shifts_addr;
    uint64_t bias_addr;
    uint64_t output_scale_addr;
    uint64_t source_bytes;
    uint64_t weights_bytes;
    uint64_t profile_bytes;
    uint64_t output_bytes;
    uint64_t activation_codes_bytes;
    uint64_t wide_accumulators_bytes;
    uint32_t common_shifts_bytes;
    uint32_t bias_bytes;
    uint32_t output_scale_bytes;
    uint32_t n;
    uint32_t rows;
    uint32_t k;
    uint32_t tile_column_base;
    uint32_t tile_columns;
    uint32_t phase;
    uint32_t user_tag;
    uint8_t operand_ddr_mask;
    uint8_t extra_ddr_mask;
    uint64_t state_addr;
    uint64_t summary_addr;
    uint32_t state_bytes;
    uint32_t summary_bytes;
    uint32_t summary_stride;
    uint32_t total_tiles;
} npu_drv_mqr4_desc_fields_t;

typedef struct {
    uint8_t bytes[NPU_DRV_MQR4_DESC_BYTES];
} npu_drv_mqr4_descriptor_t;

typedef struct {
    uint64_t source_addr;
    uint64_t state_addr;
    uint64_t destination_addr;
    uint32_t length;
    uint32_t user_tag;
    npu_drv_dtype_t source_dtype;
} npu_drv_dynamic_a8_desc_fields_t;

typedef struct {
    uint8_t bytes[NPU_DRV_DYNAMIC_A8_DESC_BYTES];
} npu_drv_dynamic_a8_descriptor_t;

typedef struct {
    uint64_t source_addr;
    uint64_t gamma_addr;
    uint64_t state_addr;
    uint64_t destination_addr;
    uint64_t quant_params_addr;
    uint32_t length;
    uint32_t user_tag;
} npu_drv_rms_a8_desc_fields_t;

typedef struct {
    uint8_t bytes[NPU_DRV_RMS_A8_DESC_BYTES];
} npu_drv_rms_a8_descriptor_t;

typedef enum {
    NPU_DRV_TASK_FREE = 0,
    NPU_DRV_TASK_WAITING = 1,
    NPU_DRV_TASK_RUNNING = 2,
    NPU_DRV_TASK_TERMINAL = 3
} npu_drv_task_state_t;

typedef struct {
    uint8_t id;
} npu_drv_event_t;

typedef struct {
    uint64_t lo;
    uint16_t hi;
} npu_drv_payload80_t;

typedef struct {
    uint64_t lo;
    uint64_t hi;
} npu_drv_cmd128_t;

#define NPU_DRV_QADD_PARAMS_MAGIC UINT32_C(0x31444151)
#define NPU_DRV_QADD_PARAMS_BYTES 64u
#define NPU_DRV_QMUL_PARAMS_MAGIC UINT32_C(0x314c4d51)
#define NPU_DRV_QMUL_PARAMS_BYTES 64u
#define NPU_DRV_QREQUANT_PARAMS_MAGIC UINT32_C(0x31515251)
#define NPU_DRV_QREQUANT_PARAMS_BYTES 64u
#define NPU_DRV_QFP32_REQUANT_PARAMS_MAGIC UINT32_C(0x31524651)
#define NPU_DRV_QFP32_REQUANT_EXACT_PARAMS_MAGIC UINT32_C(0x32524651)
#define NPU_DRV_QFP32_REQUANT_PARAMS_BYTES 64u
#define NPU_DRV_QACT_PARAMS_MAGIC UINT32_C(0x31544151)
#define NPU_DRV_QACT_PARAMS_BYTES 64u
/* QLT1 reuses the 64-byte QACT record and assigns word 7 to an optional
 * 256-byte compiler-generated SiLU table in L1. */
#define NPU_DRV_QACT_LUT_PARAMS_MAGIC UINT32_C(0x31544c51)
#define NPU_DRV_QSOFTMAX_PARAMS_MAGIC UINT32_C(0x314d5351)
#define NPU_DRV_QSOFTMAX_PARAMS_BYTES 64u
#define NPU_DRV_QNORM_PARAMS_MAGIC UINT32_C(0x314d4e51)
#define NPU_DRV_QNORM_PARAMS_BYTES 64u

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
} npu_drv_qadd_params_t;

_Static_assert(sizeof(npu_drv_qadd_params_t) == NPU_DRV_QADD_PARAMS_BYTES,
               "npu_drv_qadd_params_t must occupy one 64-byte record");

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
} npu_drv_qmul_params_t;

_Static_assert(sizeof(npu_drv_qmul_params_t) == NPU_DRV_QMUL_PARAMS_BYTES,
               "npu_drv_qmul_params_t must occupy one 64-byte record");

typedef struct {
    uint32_t magic;
    int32_t output_offset;
    int32_t output_multiplier;
    int32_t output_shift;
    int32_t activation_min;
    int32_t activation_max;
    uint32_t reserved[10];
} npu_drv_qrequant_params_t;

_Static_assert(sizeof(npu_drv_qrequant_params_t) ==
                   NPU_DRV_QREQUANT_PARAMS_BYTES,
               "npu_drv_qrequant_params_t must occupy one 64-byte record");

typedef struct {
    uint32_t magic;
    uint32_t output_scale_bits;
    int32_t output_zero_point;
    int32_t activation_min;
    int32_t activation_max;
    uint32_t output_layout;
    uint32_t reserved[10];
} npu_drv_qfp32_requant_params_t;

_Static_assert(sizeof(npu_drv_qfp32_requant_params_t) ==
                   NPU_DRV_QFP32_REQUANT_PARAMS_BYTES,
               "npu_drv_qfp32_requant_params_t must occupy one 64-byte record");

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
} npu_drv_qact_params_t;

_Static_assert(sizeof(npu_drv_qact_params_t) == NPU_DRV_QACT_PARAMS_BYTES,
               "npu_drv_qact_params_t must occupy one 64-byte record");

typedef struct {
    uint32_t magic;
    uint32_t input_scale_bits;
    uint32_t output_scale_bits;
    int32_t input_zero_point;
    int32_t output_zero_point;
    uint32_t reserved[11];
} npu_drv_qsoftmax_params_t;

_Static_assert(sizeof(npu_drv_qsoftmax_params_t) ==
                   NPU_DRV_QSOFTMAX_PARAMS_BYTES,
               "npu_drv_qsoftmax_params_t must occupy one 64-byte record");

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
} npu_drv_qnorm_params_t;

_Static_assert(sizeof(npu_drv_qnorm_params_t) ==
                   NPU_DRV_QNORM_PARAMS_BYTES,
               "npu_drv_qnorm_params_t must occupy one 64-byte record");

typedef struct {
    npu_drv_payload80_t payload;
    uint16_t command_id;
    npu_drv_opcode_t opcode;
    npu_drv_dtype_t dtype;
    uint8_t timeout_class;
    uint8_t header_flags;
    npu_drv_event_t wait_event[2];
    npu_drv_event_t signal_event;
} npu_drv_cmd_fields_t;

typedef struct {
    uint16_t command_id;
    uint8_t status;
    uint8_t fifo_free;
    uint64_t raw;
} npu_drv_submit_result_t;

typedef struct {
    size_t responses_received;
    size_t first_failed_index;
    uint8_t burst_completed;
} npu_drv_submit_batch_result_t;

typedef struct {
    uint8_t state;
    uint8_t status;
    uint16_t command_id;
    uint64_t raw;
} npu_drv_task_status_t;

typedef struct {
    uint8_t state;
    uint16_t producer_command_id;
    uint64_t raw;
} npu_drv_event_result_t;

typedef struct {
    uint8_t busy;
    uint8_t done;
    uint8_t error;
    uint8_t error_status;
    uint32_t submitted_count;
    uint32_t completed_count;
    uint64_t raw;
} npu_drv_program_status_t;

/*
 * The external host CPU is the AXI Master. Command FIFO, control registers,
 * and L1BUF are AXI Slave targets. Each command uses two adjacent 64-bit
 * beats in low-word then high-word order.
 */
typedef struct {
    void *context;
    int (*mmio_read64)(void *context, uint32_t offset, uint64_t *value);
    int (*mmio_write64)(void *context,
                        uint32_t offset,
                        uint64_t value,
                        uint8_t strobe);
    int (*submit_fixed_burst)(void *context,
                              uint32_t fifo_offset,
                              const uint64_t *beats,
                              size_t beat_count);
    int (*submit_response)(void *context, uint64_t *value);
    int (*control_request)(void *context,
                           uint8_t operation,
                           uint64_t rs1,
                           uint64_t rs2,
                           uint64_t *rd);
    void (*write_barrier)(void *context);
    void (*read_barrier)(void *context);
    void (*cache_clean)(void *context, const void *address, size_t bytes);
    void (*cache_invalidate)(void *context, void *address, size_t bytes);
    void (*relax)(void *context);
} npu_drv_platform_ops_t;

typedef struct {
    npu_drv_platform_ops_t ops;
} npu_driver_t;

typedef struct {
    uint64_t gaddr_bases[NPU_DRV_GADDR_BASE_COUNT];
    uint32_t region_bytes[NPU_DRV_GADDR_BASE_COUNT];
    uint64_t m_axi_addr_base;
    uint64_t m_axi_addr_limit;
} npu_drv_global_address_config_t;

int npu_drv_event_encode(npu_drv_event_t event, uint8_t *encoded);
int npu_drv_event_decode(uint8_t encoded, npu_drv_event_t *event);
int npu_drv_payload_field_set(npu_drv_payload80_t *payload,
                              uint8_t lsb,
                              uint8_t width,
                              uint64_t value);
int npu_drv_aref_encode(uint8_t ddr_space,
                        uint8_t base_select,
                        uint32_t byte_offset,
                        uint32_t *encoded);
int npu_drv_lref_encode(uint32_t byte_address,
                        uint8_t unit_shift,
                        uint8_t width,
                        uint16_t *encoded);
int npu_drv_dma_gather_nd_payload_encode(
    uint32_t source_aref,
    uint16_t index_ref,
    uint16_t destination_ref,
    uint16_t block_count,
    uint16_t block_bytes,
    npu_drv_payload80_t *payload);
int npu_drv_dma_scatter_nd_payload_encode(
    uint32_t destination_aref,
    uint16_t index_ref,
    uint16_t source_ref,
    uint16_t block_count,
    uint16_t block_bytes,
    npu_drv_payload80_t *payload);
int npu_drv_vector_add_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint8_t length,
    npu_drv_broadcast_t source0_broadcast,
    npu_drv_broadcast_t source1_broadcast,
    npu_drv_add_overflow_t overflow_mode,
    npu_drv_payload80_t *payload);
int npu_drv_complex_qadd_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_broadcast_t source1_broadcast,
    npu_drv_payload80_t *payload);
int npu_drv_complex_qmul_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_broadcast_t source1_broadcast,
    npu_drv_payload80_t *payload);
int npu_drv_complex_requantize_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_dtype_t destination_dtype,
    npu_drv_payload80_t *payload);
int npu_drv_complex_requantize_layout_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_dtype_t destination_dtype,
    uint8_t matrix_compact_a,
    npu_drv_payload80_t *payload);
/* FP32 SiLU: INT32 容器保存 IEEE binary32，payload bit 1 标记 raw，
 * 不进行整数 I2F/F2I，也不改变原有定点/QLT1 ACT 编码。 */
int npu_drv_complex_fp32_silu_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_payload80_t *payload);
int npu_drv_complex_qactivation_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_activation_t function,
    npu_drv_payload80_t *payload);
int npu_drv_complex_rope_payload_encode(
    uint16_t source_ref,
    uint16_t coefficient_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_payload80_t *payload);
int npu_drv_complex_fp32_add_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_payload80_t *payload);
int npu_drv_complex_mixed_fma_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_payload80_t *payload);
int npu_drv_complex_mixed_fma_q_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    uint8_t input_fixed,
    uint8_t output_fixed,
    uint8_t input_fraction_bits,
    uint8_t output_fraction_bits,
    npu_drv_payload80_t *payload);
int npu_drv_complex_i2f_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    uint8_t fraction_bits,
    npu_drv_payload80_t *payload);
int npu_drv_complex_fp32_mac_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    uint8_t source0_is_int32,
    npu_drv_payload80_t *payload);
int npu_drv_complex_fp32_reduce_mac_payload_encode(
    uint16_t partial_ref,
    uint16_t scale_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_payload80_t *payload);
int npu_drv_complex_fp32_mac_row_scaled_payload_encode(
    uint16_t source0_ref,
    uint16_t source1_ref,
    uint16_t row_scale_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    uint8_t source0_is_int32,
    uint8_t source1_feature_broadcast,
    npu_drv_payload80_t *payload);
int npu_drv_complex_fp32_sum_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload);
/* Command header INT16: exact binary16 reduction, binary32 destination. */
int npu_drv_complex_fp16_wide_sum_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload);
int npu_drv_complex_argmax_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload);
int npu_drv_complex_fp32_argmax_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload);
int npu_drv_complex_qsoftmax_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_payload80_t *payload);
int npu_drv_complex_qsoftmax_slice_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload);
int npu_drv_complex_qnorm_payload_encode(
    uint16_t source_ref,
    uint16_t gamma_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_norm_t function,
    npu_drv_payload80_t *payload);
int npu_drv_complex_qnorm_slice_payload_encode(
    uint16_t source_ref,
    uint16_t gamma_ref,
    uint16_t destination_ref,
    uint16_t params_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_norm_t function,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload);
int npu_drv_complex_stat_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_stat_t function,
    npu_drv_payload80_t *payload);
int npu_drv_complex_stat_slice_payload_encode(
    uint16_t source_ref,
    uint16_t destination_ref,
    uint8_t rows,
    uint16_t length,
    npu_drv_stat_t function,
    npu_drv_complex_slice_role_t slice_role,
    npu_drv_payload80_t *payload);
int npu_drv_matrix_gemm_payload_encode(
    uint16_t a_ref,
    npu_drv_dtype_t a_dtype,
    uint16_t b_ref,
    npu_drv_dtype_t b_dtype,
    uint16_t c_ref,
    npu_drv_dtype_t c_dtype,
    uint16_t bias_ref,
    uint8_t m,
    uint8_t n,
    uint8_t k,
    uint8_t requant_shift,
    npu_drv_payload80_t *payload);
int npu_drv_matrix_bmm_payload_encode(
    uint16_t a_ref,
    npu_drv_dtype_t a_dtype,
    uint16_t b_ref,
    npu_drv_dtype_t b_dtype,
    uint16_t c_ref,
    npu_drv_dtype_t c_dtype,
    uint8_t batch_count,
    uint8_t m,
    uint8_t n,
    uint8_t k,
    uint8_t requant_shift,
    npu_drv_payload80_t *payload);
int npu_drv_matrix_direct_gemm_payload_encode(
    uint16_t a_ref,
    uint16_t b_ref,
    uint16_t c_ref,
    npu_drv_dtype_t dtype,
    uint8_t m,
    uint8_t n,
    uint16_t k,
    uint8_t accumulate_c,
    npu_drv_payload80_t *payload);
int npu_drv_matrix_direct_gemm_payload_encode_ex(
    uint16_t a_ref,
    uint16_t b_ref,
    uint16_t c_ref,
    npu_drv_dtype_t dtype,
    uint8_t m,
    uint8_t n,
    uint16_t k,
    uint8_t accumulate_c,
    uint8_t compact_a,
    uint8_t compact_c,
    npu_drv_payload80_t *payload);
int npu_drv_matrix_direct_gemm_w4a8_payload_encode(
    uint16_t a_ref,
    uint16_t b_ref,
    uint16_t c_ref,
    uint8_t m,
    uint8_t n,
    uint16_t k,
    uint8_t accumulate_c,
    uint8_t compact_a,
    uint8_t compact_c,
    npu_drv_payload80_t *payload);
int npu_drv_matrix_direct_gemm_w4a8_block_partials_payload_encode(
    uint16_t a_ref,
    uint16_t b_ref,
    uint16_t c_ref,
    uint8_t n,
    uint16_t k,
    uint8_t compact_a,
    npu_drv_payload80_t *payload);
int npu_drv_matrix_direct_gemm_w6a8_block_partials_payload_encode(
    uint16_t a_ref,
    uint16_t b_ref,
    uint16_t c_ref,
    uint8_t n,
    uint16_t k,
    uint8_t compact_a,
    npu_drv_payload80_t *payload);
/* Select a 64-byte Matrix requant record relative to PARAM_L1_BASE.
 * Profile zero preserves the legacy INT32 Direct writeback. */
int npu_drv_matrix_direct_requant_profile_set(
    npu_drv_payload80_t *payload,
    uint16_t requant_profile);
int npu_drv_cmd128_encode(const npu_drv_cmd_fields_t *fields,
                          npu_drv_cmd128_t *command);
int npu_drv_cmd128_decode(const npu_drv_cmd128_t *command,
                          npu_drv_cmd_fields_t *fields);
int npu_drv_mqr4_descriptor_encode(
    const npu_drv_mqr4_desc_fields_t *fields,
    npu_drv_mqr4_descriptor_t *descriptor);
/* Descriptor-only commands carry one aligned physical address in cmd[39:0].
 * Every other payload bit, cmd[79:40], is zero. */
int npu_drv_external_desc_payload_encode(
    uint64_t descriptor_gaddr, npu_drv_payload80_t *payload);
int npu_drv_mqr4_command_payload_encode(
    uint64_t descriptor_gaddr, npu_drv_payload80_t *payload);
int npu_drv_mqr4_continue_payload_encode(
    uint32_t weights_l1_addr,
    uint32_t profile_l1_addr,
    uint32_t wide_l1_addr,
    uint32_t output_l1_addr,
    npu_drv_payload80_t *payload);
/* Compact field-56 DYNAMIC_A8 command.  The command carries only the
 * fixed L1 locations and row length; the changing per-token scale is
 * published through the M4TS state and is not encoded in cmd128. */
int npu_drv_dynamic_a8_inline_payload_encode(
    uint32_t source_l1_addr,
    uint32_t state_l1_addr,
    uint32_t destination_l1_addr,
    uint16_t length,
    npu_drv_dtype_t source_dtype,
    npu_drv_payload80_t *payload);
int npu_drv_dynamic_a8_descriptor_encode(
    const npu_drv_dynamic_a8_desc_fields_t *fields,
    npu_drv_dynamic_a8_descriptor_t *descriptor);
int npu_drv_rms_a8_descriptor_encode(
    const npu_drv_rms_a8_desc_fields_t *fields,
    npu_drv_rms_a8_descriptor_t *descriptor);
int npu_drv_m4ts_state_init(uint32_t total_tiles,
                            uint32_t clipping_ratio_fp32_bits,
                            uint8_t state[NPU_DRV_MQR4_STATE_BYTES]);
/* Initialize M4TS for DYNAMIC_A8 with an already quantized INT8 source.
 * source_scale remains at state+16 until the engine atomically replaces it
 * with the newly generated row scale while publishing A8_READY. */
int npu_drv_m4ts_fixed_source_state_init(
    uint32_t total_tiles,
    uint32_t source_scale_fp32_bits,
    uint32_t clipping_ratio_fp32_bits,
    uint8_t state[NPU_DRV_MQR4_STATE_BYTES]);


int npu_drv_init(npu_driver_t *driver,
                 const npu_drv_platform_ops_t *operations);
int npu_drv_reg_read(npu_driver_t *driver,
                     uint32_t offset,
                     uint64_t *value);
int npu_drv_reg_write(npu_driver_t *driver,
                      uint32_t offset,
                      uint64_t value);
int npu_drv_require_isa_features(npu_driver_t *driver,
                                 uint64_t required_features,
                                 uint64_t *observed_features);
int npu_drv_l1_host_access_enable(npu_driver_t *driver, uint8_t enable);
int npu_drv_l1_read64(npu_driver_t *driver,
                      uint32_t l1_byte_address,
                      uint64_t *value);
int npu_drv_l1_write64(npu_driver_t *driver,
                       uint32_t l1_byte_address,
                       uint64_t value);
int npu_drv_set_timeout(npu_driver_t *driver,
                        uint8_t timeout_class,
                        uint32_t cycles);
int npu_drv_set_base(npu_driver_t *driver,
                     uint32_t register_offset,
                     uint64_t address);
int npu_drv_validate_global_address_config(
    const npu_drv_global_address_config_t *config);
int npu_drv_configure_global_addresses(
    npu_driver_t *driver,
    const npu_drv_global_address_config_t *config);
int npu_drv_start(npu_driver_t *driver);
int npu_drv_stop(npu_driver_t *driver);
int npu_drv_soft_reset(npu_driver_t *driver);
int npu_drv_soft_reset_wait(npu_driver_t *driver,
                            uint32_t max_poll_count);
int npu_drv_irq_enable(npu_driver_t *driver, uint64_t mask);
int npu_drv_irq_status(npu_driver_t *driver, uint64_t *status);
int npu_drv_irq_ack(npu_driver_t *driver, uint64_t mask);
int npu_drv_fault_clear(npu_driver_t *driver);
int npu_drv_program_launch(npu_driver_t *driver,
                           uint64_t program_physical_address,
                           uint32_t command_count);
int npu_drv_program_context_set(npu_driver_t *driver,
                                uint32_t position,
                                uint32_t valid_tokens);
int npu_drv_program_status(npu_driver_t *driver,
                           npu_drv_program_status_t *status);
/* PROGRAM_STATUS[2:1] are sticky W1C terminal flags. */
int npu_drv_program_status_ack(npu_driver_t *driver, uint64_t mask);
int npu_drv_program_wait(npu_driver_t *driver,
                         uint32_t poll_limit,
                         npu_drv_program_status_t *status);
int npu_drv_program_clear(npu_driver_t *driver);
int npu_drv_sync_for_device(npu_driver_t *driver,
                            const void *address,
                            size_t bytes);
int npu_drv_sync_for_cpu(npu_driver_t *driver,
                         void *address,
                         size_t bytes);

int npu_drv_submit(npu_driver_t *driver,
                   const npu_drv_cmd128_t *command,
                   npu_drv_submit_result_t *result);
int npu_drv_submit_batch(
    npu_driver_t *driver,
    const npu_drv_cmd128_t *commands,
    size_t command_count,
    npu_drv_submit_result_t *results,
    npu_drv_submit_batch_result_t *batch_result);
int npu_drv_query_raw(npu_driver_t *driver,
                      uint16_t command_id,
                      uint8_t selector,
                      uint64_t *value);
int npu_drv_query_status(npu_driver_t *driver,
                         uint16_t command_id,
                         npu_drv_task_status_t *status);
int npu_drv_wait_task(npu_driver_t *driver,
                      uint16_t command_id,
                      uint32_t poll_limit,
                      npu_drv_task_status_t *status);
int npu_drv_ack_task(npu_driver_t *driver, uint16_t command_id);
int npu_drv_ack_task_wait(npu_driver_t *driver,
                          uint16_t command_id,
                          uint32_t poll_limit);
int npu_drv_wait_event(npu_driver_t *driver,
                       npu_drv_event_t event,
                       uint32_t max_cycles,
                       npu_drv_event_result_t *result);
int npu_drv_fence_mask(npu_driver_t *driver,
                       uint8_t engine_mask,
                       uint32_t max_cycles,
                       uint64_t *raw);
int npu_drv_fence(npu_driver_t *driver, uint32_t max_cycles, uint64_t *raw);

#ifdef __cplusplus
}
#endif

#endif /* NPU_DRIVER_H */
