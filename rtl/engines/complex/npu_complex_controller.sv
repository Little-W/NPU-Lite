module npu_complex_controller #(
  // The engine-level route stage retains the descriptor and opcode for the
  // complete task.  Its instance can therefore bypass this controller's
  // duplicate 204-byte holding register; standalone users keep the original
  // input-capture behavior by default.
  parameter bit INPUT_STABLE_FOR_TASK = 1'b0,
  // Some deployment profiles use the dedicated online Softmax/PV stream and
  // never issue the legacy generic Softmax or STAT commands. Keep those
  // commands available to standalone/general users, while allowing the SoC
  // profile to make their decode paths unreachable at elaboration.
  parameter bit ENABLE_GENERIC_SOFTMAX_STAT = 1'b1,
  // Raw FP32 payload normalization is part of the generic controller ABI.
  // Qwen's NORM commands use the quantized INT16 path, so FPGA Qwen builds
  // may constant-prune the unused raw-float recognition and datapath branches.
  parameter bit ENABLE_RAW_FP32_NORM = 1'b1,
  // Qwen RMSNorm uses function 6. The model-specific controller profile may
  // reject LayerNorm function 5 and prune its mean/variance datapath.
  parameter bit ENABLE_LAYER_NORM = 1'b1
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [1631:0] desc_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          mem_req_valid_o,
  input  logic          mem_req_ready_i,
  output logic          mem_req_write_o,
  output logic [2:0]    mem_req_kind_o,
  output logic [19:0]   mem_req_addr_o,
  output logic [50:0]   input_word_o,
  output logic [19:0]   write_intent_addr_o,
  output logic [1:0]    mem_req_dtype_o,
  output logic signed [31:0] mem_req_value_o,
  input  logic          mem_rsp_valid_i,
  output logic          mem_rsp_ready_o,
  input  logic [2:0]    mem_rsp_status_i,
  input  logic signed [63:0] mem_rsp_element_i,
  input  logic          mem_rsp_mask_nonzero_i,

  input  logic signed [31:0] src0_value_i,
  input  logic signed [31:0] src1_value_i,
  input  logic signed [31:0] src2_value_i,
  input  logic          mask_value_i,

  output logic          math_req_valid_o,
  input  logic          math_req_ready_i,
  output logic [3:0]    math_operation_o,
  output logic [31:0]   math_operand0_o,
  output logic [31:0]   math_operand1_o,
  input  logic          math_rsp_valid_i,
  output logic          math_rsp_ready_o,
  input  logic [31:0]   math_rsp_result_i,

  output logic               rope_req_valid_o,
  input  logic               rope_req_ready_i,
  output logic signed [15:0] rope_x0_o,
  output logic signed [15:0] rope_x1_o,
  output logic signed [15:0] rope_cos_o,
  output logic signed [15:0] rope_sin_o,
  output logic [19:0]        rope_dst0_addr_o,
  output logic [19:0]        rope_dst1_addr_o,
  input  logic               rope_rsp_valid_i,
  output logic               rope_rsp_ready_o,
  input  logic signed [15:0] rope_y0_i,
  input  logic signed [15:0] rope_y1_i,
  input  logic [19:0]        rope_rsp_dst0_addr_i,
  input  logic [19:0]        rope_rsp_dst1_addr_i,

  // The compatible controller builds the quantized SiLU table once.  A
  // separate beat-stream datapath consumes eight independent lookup ports;
  // no per-element controller state is involved on cache-hit tiles.
  output logic               qact_lut_cache_valid_o,
  output logic [19:0]        qact_lut_cache_params_addr_o,
  input  logic [7:0]         qact_source_byte_i,
  input  logic               qact_lut_read_valid_i,
  input  logic [7:0]         qact_lut_index0_i,
  input  logic [7:0]         qact_lut_index1_i,
  input  logic [7:0]         qact_lut_index2_i,
  input  logic [7:0]         qact_lut_index3_i,
  input  logic [7:0]         qact_lut_index4_i,
  input  logic [7:0]         qact_lut_index5_i,
  input  logic [7:0]         qact_lut_index6_i,
  input  logic [7:0]         qact_lut_index7_i,
  output logic [7:0]         qact_lut_value0_o,
  output logic [7:0]         qact_lut_value1_o,
  output logic [7:0]         qact_lut_value2_o,
  output logic [7:0]         qact_lut_value3_o,
  output logic [7:0]         qact_lut_value4_o,
  output logic [7:0]         qact_lut_value5_o,
  output logic [7:0]         qact_lut_value6_o,
  output logic [7:0]         qact_lut_value7_o
);

  import npu_engine_pkg::*;

  localparam logic [3:0] PH_ELEMENT   = 4'd0;
  localparam logic [3:0] PH_SOFT_MAX  = 4'd1;
  localparam logic [3:0] PH_SOFT_SUM  = 4'd2;
  localparam logic [3:0] PH_SOFT_OUT  = 4'd3;
  localparam logic [3:0] PH_NORM_ACC  = 4'd4;
  localparam logic [3:0] PH_NORM_OUT  = 4'd5;
  localparam logic [3:0] PH_STAT_ACC  = 4'd6;
  localparam logic [3:0] PH_STAT_OUT  = 4'd7;
  localparam logic [3:0] PH_NORM_VAR  = 4'd8;

  localparam logic [2:0] SLICE_SINGLE          = 3'd0;
  localparam logic [2:0] SLICE_REDUCE0_PARTIAL = 3'd1;
  localparam logic [2:0] SLICE_REDUCE0_FINAL   = 3'd2;
  localparam logic [2:0] SLICE_REDUCE1_PARTIAL = 3'd3;
  localparam logic [2:0] SLICE_REDUCE1_FINAL   = 3'd4;
  localparam logic [2:0] SLICE_OUTPUT_PARTIAL  = 3'd5;
  localparam logic [2:0] SLICE_OUTPUT_FINAL    = 3'd6;

  localparam logic [1:0] SLICE_PHASE_REDUCE0 = 2'd0;
  localparam logic [1:0] SLICE_PHASE_REDUCE1 = 2'd1;
  localparam logic [1:0] SLICE_PHASE_OUTPUT  = 2'd2;

  localparam logic [2:0] MEM_REQ_VLEN  = 3'd0;
  localparam logic [2:0] MEM_REQ_MASK  = 3'd1;
  localparam logic [2:0] MEM_REQ_SRC0  = 3'd2;
  localparam logic [2:0] MEM_REQ_SRC1  = 3'd3;
  localparam logic [2:0] MEM_REQ_SRC2  = 3'd4;
  localparam logic [2:0] MEM_REQ_WRITE = 3'd5;
  localparam logic [2:0] MEM_REQ_QPARAM = 3'd6;

  // QAT1 is the public, generic quantized-activation record.  QLT1 has
  // exactly the same first seven words, but requests the static INT8 SiLU
  // cache below.  Keeping this as a distinct record magic leaves legacy ACT
  // commands and dynamic quantization completely unchanged.
  localparam logic [31:0] QACT_PARAMS_MAGIC = 32'h3154_4151;
  localparam logic [31:0] QACT_LUT_PARAMS_MAGIC = 32'h3154_4c51;

  typedef enum logic [5:0] {
    ST_IDLE,
    ST_CHECK,
    ST_CHECK_FUNCTION,
    ST_CHECK_MISC,
    ST_CHECK_ADDR,
    ST_CHECK_MODE,
    ST_CHECK_SLICE,
    ST_QPARAM_REQ,
    ST_QPARAM_RSP,
    ST_QPARAM_CHECK,
    ST_QPARAM_CHECK_ADD,
    ST_QPARAM_CHECK_ACT,
    ST_QPARAM_ACT_CACHE,
    ST_QACT_LUT_PRELOAD,
    ST_QPARAM_CHECK_NORM,
    ST_ROW_INIT,
    ST_VLEN_CHECK,
    ST_VLEN_REQ,
    ST_VLEN_RSP,
    ST_ELEMENT_BEGIN,
    ST_ADDR_PREP,
    ST_MASK_REQ,
    ST_MASK_RSP,
    ST_SRC0_REQ,
    ST_SRC0_RSP,
    ST_SRC1_REQ,
    ST_SRC1_RSP,
    ST_SRC2_REQ,
    ST_SRC2_RSP,
    ST_ROPE_CAPTURE,
    ST_ROPE_ENQUEUE,
    ST_ROPE_RESULT,
    ST_COMPUTE,
    ST_QPREP,
    ST_QMULT,
    ST_QHIGH_INCREMENT,
    ST_QROUND,
    ST_QCLAMP,
    ST_STAT_SQUARE,
    ST_STAT_ACCUM,
    ST_STAT_FINISH,
    ST_MATH_REQ,
    ST_MATH_RSP,
    ST_F2I_PREP,
    ST_F2I_ALIGN,
    ST_F2I_ROUND,
    ST_F2I_MAG,
    ST_F2I_SIGN,
    ST_F2I_OFFSET,
    ST_F2I_FINISH,
    ST_QACT_LUT_STORE,
    ST_ADVANCE,
    ST_WRITE_REQ,
    ST_WRITE_RSP,
    ST_DONE
  } state_t;

  typedef enum logic [5:0] {
    MA_SRC0_I2F,
    MA_SRC1_I2F,
    MA_SRC2_I2F,
    MA_ACT_VALUE,
    MA_ADD_VALUE,
    MA_SOFT_DIFF,
    MA_SOFT_EXP,
    MA_SOFT_VALUE,
    MA_LANE_ADD,
    MA_NORM_SQUARE,
    MA_NORM_CENTER,
    MA_NORM_BASE,
    MA_NORM_SCALED,
    MA_NORM_VALUE,
    MA_WELFORD_DELTA,
    MA_WELFORD_COUNT_FP,
    MA_WELFORD_COUNT_INV,
    MA_WELFORD_MEAN_STEP,
    MA_WELFORD_MEAN_NEW,
    MA_WELFORD_X_DIFF,
    MA_WELFORD_M2_TERM,
    MA_WELFORD_DONE,
    MA_TOTAL_01,
    MA_TOTAL_23,
    MA_TOTAL_FINAL,
    MA_COUNT_FP,
    MA_COUNT_INV,
    MA_MEAN_DONE,
    MA_VARIANCE,
    MA_VARIANCE_EPSILON,
    MA_INVSTD,
    MA_QFP32_RECIP_SCALE,
    MA_F2I
  } math_action_t;

  state_t state_q;
  logic [3:0] phase_q;
  logic [1631:0] desc_storage_q;
  logic [7:0] opcode_storage_q;
  wire [1631:0] desc_q = INPUT_STABLE_FOR_TASK ? desc_i : desc_storage_q;
  wire [7:0] opcode_q = INPUT_STABLE_FOR_TASK ? opcode_i : opcode_storage_q;
  logic [5:0] row_q;
  logic [8:0] col_q;
  logic [31:0] row_key_length_q;
  logic [20:0] src0_row_addr_q;
  logic [20:0] src1_row_addr_q;
  logic [20:0] src2_row_addr_q;
  logic [20:0] dst_row_addr_q;
  logic [20:0] mask_row_addr_q;
  logic [20:0] valid_length_row_addr_q;
  logic [20:0] src0_addr_q;
  logic [20:0] src1_addr_q;
  logic [20:0] src2_addr_q;
  logic [20:0] current_dst_addr_q;
  logic [20:0] mask_addr_q;
  logic [20:0] current_valid_length_addr_q;
  logic derived_mask_valid_q;
  logic [31:0] causal_query_position_q;
  logic valid_seen_q;
  logic signed [63:0] stat_sum_q;
  logic signed [63:0] stat_sumsq_q;
  logic signed [63:0] stat_max_q;
  logic [31:0] stat_argmax_index_q;
  logic signed [63:0] stat_square_q;
  logic stat_sumsq_overflow_q;
  logic stat_square_last_q;
  logic [7:0] stat_square_overflow_mode_q;
  logic [20:0] stat_dst_addr_q;
  logic [31:0] fp_row_sum_q;
  logic [31:0] fp_row_sumsq_q;
  logic [31:0] fp_lane_sum_q [0:3];
  logic [31:0] fp_row_max_q;
  logic [31:0] fp_row_mean_q;
  logic [31:0] fp_row_invstd_q;
  logic [31:0] fp_row_inverse_q;
  logic slice_active_q;
  logic [7:0] slice_opcode_q;
  logic [31:0] slice_function_q;
  logic [7:0] slice_dtype_tuple_q;
  logic slice_argmax_fp32_q;
  logic slice_argmax_tiled_c_q;
  logic [19:0] slice_qparams_addr_q;
  logic [1:0] slice_phase_q;
  logic [31:0] slice_total_count_q;
  logic [31:0] slice_phase_count_q;
  logic [31:0] slice_output_count_q;
  logic norm_source_cache_valid_q;
  logic [15:0] norm_source_cache_word;
  wire [31:0] norm_source_cache_rdata =
      {{16{norm_source_cache_word[15]}}, norm_source_cache_word};
  logic signed [63:0] result_q;
  logic [3:0] int4_low_result_q;
  logic [1:0] rope_read_step_q;
  logic rope_write_second_q;
  logic rope_loading_done_q;
  logic rope_enqueue_pending_q;
  logic [31:0] rope_submitted_q;
  logic [31:0] rope_completed_q;
  logic signed [31:0] rope_x0_q;
  logic signed [31:0] rope_x1_q;
  logic signed [31:0] rope_cos_q;
  logic signed [31:0] rope_sin_q;
  logic signed [31:0] rope_output1_q;
  logic [19:0] rope_output1_addr_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  // Per-command progress is bounded by the row/element counters; sliced
  // reduction state has its own counters. The public result stays 64-bit.
  logic [15:0] progress_q;
  logic [3:0] qparam_index_q;
  logic [20:0] qparam_addr_q;
  logic signed [31:0] qparam_q [0:15];

  // The cache is a generic 256-byte INT8 mapping. Four single-write byte
  // banks allow both one-code builds and four-code static preloads without
  // turning the nine asynchronous lookup ports into a register mux table.
  wire [71:0] qact_lut_read_data;
  wire [7:0] qact_lut_scalar_value = qact_lut_read_data[71:64];
  logic qact_lut_build_active_q;
  logic [7:0] qact_lut_build_index_q;
  logic [5:0] qact_lut_preload_word_q;
  logic qact_lut_preload_outstanding_q;
  logic qact_lut_cache_valid_q;
  logic [19:0] qact_lut_cache_params_addr_q;
  logic [31:0] qact_lut_cache_key_q [0:6];

  wire mask_value_q = mask_value_i;
  wire signed [31:0] src0_value_q = src0_value_i;
  wire signed [31:0] src1_value_q = src1_value_i;
  wire signed [31:0] src2_value_q = src2_value_i;

  wire [7:0] desc_version = desc_q[7:0];
  wire [7:0] desc_type = desc_q[15:8];
  wire [15:0] desc_bytes = desc_q[31:16];
  wire [63:0] src0_base = desc_q[64 +: 64];
  wire [63:0] src1_base = desc_q[128 +: 64];
  wire [63:0] src2_base = desc_q[192 +: 64];
  wire [63:0] dst_base = desc_q[256 +: 64];
  wire [43:0] aux0_addr_high = desc_q[340 +: 44];
  wire [43:0] aux1_addr_high = desc_q[404 +: 44];
  wire [31:0] numeric_cfg = desc_q[448 +: 32];
  wire [1:0] src0_dtype = numeric_cfg[1:0];
  wire [1:0] src1_dtype = numeric_cfg[3:2];
  wire [1:0] src2_dtype = numeric_cfg[5:4];
  wire [1:0] dst_dtype = numeric_cfg[7:6];
  wire [1:0] round_mode = numeric_cfg[11:10];
  wire saturate_enable = numeric_cfg[12];
  wire [1:0] scale_mode = numeric_cfg[14:13];
  wire zero_point_enable = numeric_cfg[15];
  wire internal_fp32_enable = numeric_cfg[16];
  wire matrix_compact_a = numeric_cfg[17];
  wire matrix_tiled_c_input = matrix_compact_a &&
    opcode_q == NPU_COMPLEX_ARGMAX;
  wire qadd_mode = opcode_q == NPU_COMPLEX_ADD_RESCALE &&
                   zero_point_enable;
  wire qmul_mode = opcode_q == NPU_COMPLEX_MUL_RESCALE &&
                   zero_point_enable;
  wire qrequant_mode = opcode_q == NPU_COMPLEX_REQUANTIZE &&
                       zero_point_enable;
  wire qact_mode = opcode_q == NPU_COMPLEX_ACT &&
                   zero_point_enable;
  wire qact_lut_params = qact_mode &&
                         qparam_q[0] == QACT_LUT_PARAMS_MAGIC;
  wire qact_lut_cache_key_matches =
    qact_lut_cache_key_q[0] == qparam_q[0] &&
    qact_lut_cache_key_q[1] == qparam_q[1] &&
    qact_lut_cache_key_q[2] == qparam_q[2] &&
    qact_lut_cache_key_q[3] == qparam_q[3] &&
    qact_lut_cache_key_q[4] == qparam_q[4] &&
    qact_lut_cache_key_q[5] == qparam_q[5] &&
    qact_lut_cache_key_q[6] == qparam_q[6];
  wire qact_lut_lookup_active = qact_lut_params &&
                                qact_lut_cache_valid_q &&
                                qact_lut_cache_key_matches &&
                                !qact_lut_build_active_q;
  // Reinterpret an unsigned table slot as the raw signed INT8 source value.
  // Slot 0 is -128 and slot 255 is +127, independent of the zero point.
  wire signed [31:0] qact_lut_build_raw =
    $signed({24'd0, qact_lut_build_index_q}) - 32'sd128;
  wire [7:0] qact_lut_lookup_index = src0_value_q[7:0] ^ 8'h80;
  assign qact_lut_cache_valid_o = qact_lut_cache_valid_q;
  assign qact_lut_cache_params_addr_o = qact_lut_cache_params_addr_q;
  assign qact_lut_value0_o = qact_lut_read_data[0 +: 8];
  assign qact_lut_value1_o = qact_lut_read_data[8 +: 8];
  assign qact_lut_value2_o = qact_lut_read_data[16 +: 8];
  assign qact_lut_value3_o = qact_lut_read_data[24 +: 8];
  assign qact_lut_value4_o = qact_lut_read_data[32 +: 8];
  assign qact_lut_value5_o = qact_lut_read_data[40 +: 8];
  assign qact_lut_value6_o = qact_lut_read_data[48 +: 8];
  assign qact_lut_value7_o = qact_lut_read_data[56 +: 8];
  wire generic_softmax_mode = ENABLE_GENERIC_SOFTMAX_STAT &&
      opcode_q == NPU_COMPLEX_SOFTMAX;
  wire generic_stat_mode = ENABLE_GENERIC_SOFTMAX_STAT &&
      opcode_q == NPU_COMPLEX_STAT;
  wire qsoftmax_mode = generic_softmax_mode &&
                       zero_point_enable;
  wire qnorm_mode = opcode_q == NPU_COMPLEX_NORM &&
                    zero_point_enable;
  /* The raw normalization ABI deliberately uses the existing NORM opcode:
   * matching INT32 containers hold IEEE binary32 payloads and every scale is
   * one.  It lets an MQR4 FP32 epilogue remain in the shared Complex math
   * pipeline instead of being rounded into the legacy fixed-point path. */
  wire raw_fp32_norm = ENABLE_RAW_FP32_NORM &&
      opcode_q == NPU_COMPLEX_NORM && !qnorm_mode &&
      desc_q[16'haf * 8] &&
      src0_dtype == NPU_DTYPE_INT32 && src1_dtype == NPU_DTYPE_INT32 &&
      dst_dtype == NPU_DTYPE_INT32 &&
      (function_mode != 5 || src2_dtype == NPU_DTYPE_INT32) &&
      src0_scale_bits == 32'h3f80_0000 &&
      src1_scale_bits == 32'h3f80_0000 &&
      dst_scale_bits == 32'h3f80_0000 &&
      (function_mode != 5 || src2_scale_bits == 32'h3f80_0000);
  wire qfp32_requant_mode =
    opcode_q == NPU_COMPLEX_FP32_REQUANTIZE && zero_point_enable;
  wire packed_int4_dst =
    dst_dtype == NPU_DTYPE_INT4 &&
    (qrequant_mode || qfp32_requant_mode);
  wire matrix_compact_a_dst = matrix_compact_a &&
    (qrequant_mode || qfp32_requant_mode);
  wire qparam_mode = qadd_mode || qmul_mode || qrequant_mode || qact_mode ||
                     qsoftmax_mode || qnorm_mode || qfp32_requant_mode;
  wire unused_result_upper = ^result_q[63:32];
  wire unused_desc_fields = ^{
    desc_q[1407:1392],
    desc_q[1375:1344],
    desc_q[511:480],
    desc_q[403:384],
    desc_q[339:320],
    desc_q[63:32]
  };

  wire [31:0] rows = desc_q[16'h40 * 8 +: 32];
  wire [31:0] length = desc_q[16'h44 * 8 +: 32];
  wire [9:0] compact_a_group_count =
    ({1'b0, length[8:0]} + 10'd3) >> 2;
  wire [19:0] compact_a_row_bytes =
    {7'd0, compact_a_group_count, 3'b000};
  wire [31:0] valid_length = desc_q[16'h48 * 8 +: 32];
  wire [31:0] function_mode = desc_q[16'h4c * 8 +: 32];
  wire layer_norm_mode = ENABLE_LAYER_NORM && (function_mode == 32'd5);
  wire [19:0] src0_row_stride = desc_q[16'h50 * 8 +: 20];
  wire [19:0] src1_row_stride = desc_q[16'h54 * 8 +: 20];
  wire [19:0] src2_row_stride = desc_q[16'h58 * 8 +: 20];
  wire [19:0] dst_row_stride = desc_q[16'h5c * 8 +: 20];
  wire src0_row_stride_high =
    |desc_q[16'h50 * 8 + 20 +: 12];
  wire src1_row_stride_high =
    |desc_q[16'h54 * 8 + 20 +: 12];
  wire src2_row_stride_high =
    |desc_q[16'h58 * 8 + 20 +: 12];
  wire dst_row_stride_high =
    |desc_q[16'h5c * 8 + 20 +: 12];
  wire [63:0] mask_base = desc_q[16'h60 * 8 +: 64];
  wire [31:0] mask_row_stride = desc_q[16'h68 * 8 +: 32];
  wire [31:0] mask_mode = desc_q[16'h6c * 8 +: 32];
  wire [31:0] src0_scale_bits = desc_q[16'h70 * 8 +: 32];
  wire [31:0] src1_scale_bits = desc_q[16'h74 * 8 +: 32];
  wire [31:0] src2_scale_bits = desc_q[16'h78 * 8 +: 32];
  wire [31:0] dst_scale_bits = desc_q[16'h7c * 8 +: 32];
  wire signed [31:0] src0_zero_point =
    desc_q[16'h80 * 8 +: 32];
  wire signed [31:0] src1_zero_point =
    desc_q[16'h84 * 8 +: 32];
  wire signed [31:0] src2_zero_point =
    desc_q[16'h88 * 8 +: 32];
  wire signed [31:0] dst_zero_point =
    desc_q[16'h8c * 8 +: 32];
  wire [31:0] epsilon_bits = desc_q[16'h90 * 8 +: 32];
  wire [31:0] input_clip_min_bits = desc_q[16'h94 * 8 +: 32];
  wire [31:0] input_clip_max_bits = desc_q[16'h98 * 8 +: 32];
  wire [7:0] approx_mode = desc_q[16'h9c * 8 +: 8];
  wire [7:0] overflow_mode = desc_q[16'h9d * 8 +: 8];
  wire [7:0] all_mask_mode = desc_q[16'h9e * 8 +: 8];
  wire [7:0] stats_mode = desc_q[16'h9f * 8 +: 8];
  wire [31:0] query_position_base =
    desc_q[16'hb4 * 8 +: 32];
  wire [31:0] key_position_base =
    desc_q[16'hb8 * 8 +: 32];
  wire [31:0] query_position_step =
    desc_q[16'hbc * 8 +: 32];
  wire [31:0] scratch_request_elems =
    desc_q[16'hb0 * 8 +: 32];
  wire [63:0] qparams_base =
    desc_q[16'ha0 * 8 +: 64];
  wire [7:0] src1_broadcast =
    desc_q[16'had * 8 +: 8];
  wire [63:0] valid_length_base =
    desc_q[16'hc0 * 8 +: 64];
  wire [31:0] valid_length_stride =
    desc_q[16'hc8 * 8 +: 32];
  wire [2:0] slice_role = desc_q[16'hac * 8 +: 3];
  wire slice_role_partial = slice_role == SLICE_REDUCE0_PARTIAL ||
                            slice_role == SLICE_REDUCE1_PARTIAL ||
                            slice_role == SLICE_OUTPUT_PARTIAL;
  wire [1:0] slice_role_phase =
    slice_role <= SLICE_REDUCE0_FINAL ? SLICE_PHASE_REDUCE0 :
    slice_role <= SLICE_REDUCE1_FINAL ? SLICE_PHASE_REDUCE1 :
                                        SLICE_PHASE_OUTPUT;
  wire slice_role_final = slice_role == SLICE_REDUCE0_FINAL ||
                          slice_role == SLICE_REDUCE1_FINAL ||
                          slice_role == SLICE_OUTPUT_FINAL;
  wire slice_mode = slice_role_partial || slice_role_final;
  wire [31:0] active_src0_scale_bits =
    (qact_mode || qsoftmax_mode || qnorm_mode) ?
      qparam_q[1] : src0_scale_bits;
  wire [31:0] active_src1_scale_bits =
    qnorm_mode ? qparam_q[2] : src1_scale_bits;
  wire [31:0] active_src2_scale_bits =
    qnorm_mode ? qparam_q[3] : src2_scale_bits;
  wire [31:0] active_dst_scale_bits =
    qfp32_requant_mode ? qparam_q[1] :
    (qnorm_mode ? qparam_q[4] :
    ((qact_mode || qsoftmax_mode) ? qparam_q[2] : dst_scale_bits));
  wire signed [31:0] active_src0_zero_point =
    qnorm_mode ? $signed(qparam_q[6]) :
    ((qact_mode || qsoftmax_mode) ?
      $signed(qparam_q[3]) : src0_zero_point);
  wire signed [31:0] active_src1_zero_point =
    qnorm_mode ? $signed(qparam_q[7]) : src1_zero_point;
  wire signed [31:0] active_src2_zero_point =
    qnorm_mode ? $signed(qparam_q[8]) : src2_zero_point;
  wire signed [31:0] active_dst_zero_point =
    qfp32_requant_mode ? $signed(qparam_q[2]) :
    (qnorm_mode ? $signed(qparam_q[9]) :
    ((qact_mode || qsoftmax_mode) ?
      $signed(qparam_q[4]) : dst_zero_point));
  wire signed [33:0] qfp32_activation_min =
    {{2{qparam_q[3][31]}}, qparam_q[3]};
  wire signed [33:0] qfp32_activation_max =
    {{2{qparam_q[4][31]}}, qparam_q[4]};
  wire [31:0] active_epsilon_bits =
    qnorm_mode ? qparam_q[5] : epsilon_bits;
  wire [31:0] active_input_clip_min_bits =
    qact_mode ? qparam_q[5] : input_clip_min_bits;
  wire [31:0] active_input_clip_max_bits =
    qact_mode ? qparam_q[6] : input_clip_max_bits;

  function automatic logic opcode_known(input logic [7:0] opcode);
    return opcode == NPU_COMPLEX_ACT ||
           (ENABLE_GENERIC_SOFTMAX_STAT && opcode == NPU_COMPLEX_SOFTMAX) ||
           opcode == NPU_COMPLEX_NORM ||
           opcode == NPU_COMPLEX_ROPE ||
           (ENABLE_GENERIC_SOFTMAX_STAT && opcode == NPU_COMPLEX_STAT) ||
           opcode == NPU_COMPLEX_ARGMAX ||
           opcode == NPU_COMPLEX_ADD_RESCALE ||
           opcode == NPU_COMPLEX_MUL_RESCALE ||
           opcode == NPU_COMPLEX_REQUANTIZE ||
           opcode == NPU_COMPLEX_FP32_REQUANTIZE ||
           opcode == NPU_COMPLEX_ONLINE_SOFTMAX_PV;
  endfunction

  function automatic logic function_matches(
    input logic [7:0] opcode,
    input logic [31:0] function_value
  );
    case (opcode)
      NPU_COMPLEX_ACT:
        return function_value <= 3 || function_value == 26;
      NPU_COMPLEX_SOFTMAX:
        return ENABLE_GENERIC_SOFTMAX_STAT && function_value == 4;
      NPU_COMPLEX_NORM:
        return (ENABLE_LAYER_NORM && function_value == 5) ||
               function_value == 6;
      NPU_COMPLEX_ROPE:
        return function_value == 15;
      NPU_COMPLEX_STAT:
        return ENABLE_GENERIC_SOFTMAX_STAT && function_value >= 7 && function_value <= 9;
      NPU_COMPLEX_ARGMAX:
        return function_value == 20;
      NPU_COMPLEX_ADD_RESCALE:
        return function_value == 12;
      NPU_COMPLEX_MUL_RESCALE:
        return function_value == 13;
      NPU_COMPLEX_REQUANTIZE:
        return function_value == 14;
      NPU_COMPLEX_FP32_REQUANTIZE:
        return function_value == 19;
      NPU_COMPLEX_ONLINE_SOFTMAX_PV:
        return function_value == 23;
      default:
        return 1'b0;
    endcase
  endfunction

  function automatic logic [20:0] element_addr(
    input logic [20:0] row_base,
    input logic [19:0] col,
    input logic [1:0] dtype
  );
    begin
      case (dtype)
        NPU_DTYPE_INT16:
          return row_base + {col, 1'b0};
        NPU_DTYPE_INT32:
          return row_base + {col[18:0], 2'b00};
        default:
          return row_base + {1'b0, col};
      endcase
    end
  endfunction

  function automatic logic length_fits_l1(
    input logic [31:0] element_count,
    input logic [1:0] dtype
  );
    case (dtype)
      NPU_DTYPE_INT16:
        return !(|element_count[31:20]) &&
               (!element_count[19] ||
                !(|element_count[18:0]));
      NPU_DTYPE_INT32:
        return !(|element_count[31:19]) &&
               (!element_count[18] ||
                !(|element_count[17:0]));
      default:
        return !(|element_count[31:21]) &&
               (!element_count[20] ||
                !(|element_count[19:0]));
    endcase
  endfunction

  wire [8:0] active_columns =
    (row_q + 1'b1 == rows[5:0]) ? valid_length[8:0] : length[8:0];
  wire packed_int4_defer_write =
    packed_int4_dst && !col_q[0] && col_q + 1 < active_columns;
  wire [20:0] src0_addr = matrix_tiled_c_input
    ? src0_row_addr_q + {11'd0, col_q[7:4], 6'd0} +
      {17'd0, col_q[3:0]}
    : element_addr(src0_row_addr_q, {11'd0, col_q}, src0_dtype);
  wire norm_parameter_phase =
    opcode_q == NPU_COMPLEX_NORM && phase_q == PH_NORM_OUT;
  wire [20:0] src1_addr = element_addr(
    norm_parameter_phase ?
    {1'b0, src1_base[19:0]} : src1_row_addr_q,
    (qadd_mode || qmul_mode) &&
    (src1_broadcast == 1 || src1_broadcast == 2) ?
      20'd0 : {11'd0, col_q},
    src1_dtype
  );
  wire [20:0] src2_addr = element_addr(
    norm_parameter_phase ?
    {1'b0, src2_base[19:0]} : src2_row_addr_q,
    {11'd0, col_q}, src2_dtype
  );
  wire [20:0] normal_dst_addr = packed_int4_dst
    ? dst_row_addr_q + {12'd0, col_q[8:1]}
    : matrix_compact_a_dst
      ? dst_row_addr_q + {11'd0, col_q[8:2], 3'b000} +
        {19'd0, col_q[1:0]}
    : element_addr(dst_row_addr_q, {11'd0, col_q}, dst_dtype);
  wire [20:0] current_dst_addr =
    phase_q == PH_STAT_OUT ?
    stat_dst_addr_q : normal_dst_addr;
  wire [20:0] mask_addr =
    mask_row_addr_q + {11'd0, col_q};
  wire [19:0] rope_half = length[20:1];
  wire [20:0] rope_src0_first_addr = element_addr(
    src0_row_addr_q, {11'd0, col_q}, NPU_DTYPE_INT16
  );
  wire [20:0] rope_src0_second_addr = element_addr(
    src0_row_addr_q, {11'd0, col_q} + rope_half, NPU_DTYPE_INT16
  );
  wire [20:0] rope_cos_addr = element_addr(
    src1_row_addr_q, {11'd0, col_q}, NPU_DTYPE_INT16
  );
  wire [20:0] rope_sin_addr = element_addr(
    src1_row_addr_q, {11'd0, col_q} + rope_half, NPU_DTYPE_INT16
  );
  wire [20:0] rope_dst_first_addr = element_addr(
    dst_row_addr_q, {11'd0, col_q}, NPU_DTYPE_INT16
  );
  wire [20:0] rope_dst_second_addr = element_addr(
    dst_row_addr_q, {11'd0, col_q} + rope_half, NPU_DTYPE_INT16
  );

  wire causal_valid =
    key_position_base + {23'd0, col_q} <=
    causal_query_position_q;
  wire derived_mask_valid =
    mask_mode == 0 ? 1'b1 :
    mask_mode == 2 ? causal_valid :
    mask_mode == 3 ? {23'd0, col_q} < row_key_length_q :
    mask_value_q;

  function automatic logic crosses_beat(
    input logic [2:0] byte_lane,
    input logic [1:0] dtype
  );
    return (dtype == NPU_DTYPE_INT32 && byte_lane > 3'd4) ||
           (dtype == NPU_DTYPE_INT16 && byte_lane > 3'd6);
  endfunction

  function automatic logic fits_signed_dtype(
    input logic signed [31:0] value,
    input logic [1:0] dtype
  );
    logic unused_value_low;
    begin
      unused_value_low = ^value[2:0];
      case (dtype)
        NPU_DTYPE_INT4:
          return value[31:3] == {29{value[3]}};
        NPU_DTYPE_INT8:
          return value[31:7] == {25{value[7]}};
        NPU_DTYPE_INT16:
          return value[31:15] == {17{value[15]}};
        default:
          return 1'b1;
      endcase
    end
  endfunction

  function automatic logic fits_shifted_zero_point(
    input logic signed [31:0] value,
    input logic [1:0] dtype
  );
    case (dtype)
      NPU_DTYPE_INT4:
        return (fits_signed_dtype(value, dtype) && value != -32'sd8) ||
               value == 32'sd8;
      NPU_DTYPE_INT8:
        return (fits_signed_dtype(value, dtype) && value != -32'sd128) ||
               value == 32'sd128;
      NPU_DTYPE_INT16:
        return (fits_signed_dtype(value, dtype) && value != -32'sd32768) ||
               value == 32'sd32768;
      default:
        return 1'b1;
    endcase
  endfunction

  function automatic logic signed [31:0] qadd_rounding_divide_by_pot(
    input logic signed [31:0] value,
    input logic [4:0] exponent
  );
    logic signed [63:0] shifted;
    logic increment;
    begin
      // Keep the fractional bits in the same barrel shifter as the quotient.
      // Positive ties round up; a negative tie keeps the arithmetic quotient.
      // This also covers exponent 0 and 31 without a generated remainder mask.
      shifted = $signed({value, 32'd0}) >>> exponent;
      increment = shifted[31] && (!value[31] || |shifted[30:0]);
      return $signed(shifted[63:32]) + $signed({31'd0, increment});
    end
  endfunction

  // One registered multiplier serves QADD's three rescalings, QMUL's
  // element product and rescaling, and REQUANTIZE. Parameter validation is
  // unchanged. Every narrowing point preserves the integer ABI's wrap and
  // rounding rules; no source-to-result chain crosses multiple multiplies.
  logic signed [31:0] qvalue0_q, qvalue1_q;
  logic signed [31:0] qoffset_q, qmin_q, qmax_q;
  logic signed [32:0] qoutput_q;
  logic signed [31:0] qleft_q, qright_q, qhigh_q;
  logic qhigh_increment_q, qhigh_increment_d;
  logic [4:0] qexponent_q;
  logic [1:0] qstep_q;
  logic qraw_q;

  localparam logic [3:0] MATH_EXP      = 4'd4;
  localparam logic [3:0] MATH_RSQRT    = 4'd5;
  localparam logic [3:0] MATH_MUL      = 4'd6;
  localparam logic [3:0] MATH_ADD      = 4'd8;
  localparam logic [3:0] MATH_SUB      = 4'd9;
  localparam logic [3:0] MATH_RECIP    = 4'd10;
  localparam logic [3:0] MATH_I2F_MUL  = 4'd11;
  localparam logic [3:0] MATH_DIV_APRX = 4'd12;

  logic [3:0] math_operation;
  logic [31:0] math_operand0;
  logic [31:0] math_operand1;
  math_action_t math_action_q;
  logic math_force_zero_q;
  wire math_req_ready = math_req_ready_i;
  wire math_rsp_valid = math_rsp_valid_i;
  wire [31:0] math_rsp_result = math_rsp_result_i;
  logic [31:0] fp_src0_q;
  logic [31:0] fp_src1_q;
  logic [31:0] fp_src2_q;
  logic [31:0] fp_active_inverse_q;
  logic [31:0] qfp32_recip_scale_q;
  logic [31:0] qfp32_recip_scale_d;
  logic [31:0] fp_tmp0_q;
  logic [31:0] fp_tmp1_q;
  logic [31:0] fp_tmp2_q;
  logic [31:0] fp_lane_selected;
  logic [32:0] f2i_quotient_q;
  logic [31:0] f2i_input_q;
  logic [23:0] f2i_significand_q;
  logic signed [9:0] f2i_unbiased_q;
  logic [23:0] f2i_remainder_q;
  logic [23:0] f2i_halfway_q;
  logic [32:0] f2i_magnitude_q;
  logic signed [33:0] f2i_rounded_q;
  logic signed [33:0] f2i_output_integer_q;
  logic [20:0] f2i_dst_addr_q;
  logic [7:0] f2i_overflow_mode_q;
  logic [3:0] f2i_phase_q;
  logic [1:0] f2i_round_mode_q;
  logic [1:0] f2i_dst_dtype_q;
  logic f2i_sign_q;
  logic f2i_force_limit_q;
  logic f2i_exceptional_q;
  logic f2i_increment_q;

  wire signed [31:0] src0_centered_integer =
    (qact_lut_build_active_q ? qact_lut_build_raw : norm_src0_value) -
    active_src0_zero_point;
  wire signed [31:0] src1_centered_integer =
    src1_value_q - active_src1_zero_point;
  wire signed [31:0] src2_centered_integer =
    src2_value_q - active_src2_zero_point;
  wire signed [63:0] src0_stat_value =
    {{32{src0_value_q[31]}}, src0_value_q};
  wire signed [31:0] stat_square_operand =
    src0_value_q;
  wire [1:0] slice_lane_index = col_q[1:0] +
    (slice_mode ?
      (slice_role_phase == SLICE_PHASE_REDUCE0 ?
        slice_total_count_q[1:0] : slice_phase_count_q[1:0]) : 2'd0);
  wire [31:0] normalization_count =
    slice_mode ? slice_total_count_q : {23'd0, active_columns};
  wire [31:0] norm_source_cache_position =
    slice_output_count_q + {23'd0, col_q};
  wire [31:0] norm_source_reduce_position =
    slice_total_count_q + {23'd0, col_q};
  wire norm_source_cache_mode =
    slice_mode && norm_source_cache_valid_q &&
    opcode_q == NPU_COMPLEX_NORM && function_mode == 6 &&
    src0_dtype == NPU_DTYPE_INT16 && phase_q == PH_NORM_OUT;
  wire signed [31:0] norm_src0_value = norm_source_cache_mode
    ? $signed(norm_source_cache_rdata)
    : src0_value_q;

  always_comb begin
    case (slice_lane_index)
      2'd0: fp_lane_selected = fp_lane_sum_q[0];
      2'd1: fp_lane_selected = fp_lane_sum_q[1];
      2'd2: fp_lane_selected = fp_lane_sum_q[2];
      default: fp_lane_selected = fp_lane_sum_q[3];
    endcase
  end

  always_comb begin
    math_operation = MATH_ADD;
    math_operand0 = 32'd0;
    math_operand1 = 32'd0;
    case (math_action_q)
      MA_SRC0_I2F: begin
        math_operation = MATH_I2F_MUL;
        math_operand0 = src0_centered_integer[31:0];
        math_operand1 = active_src0_scale_bits;
      end
      MA_SRC1_I2F: begin
        math_operation = MATH_I2F_MUL;
        math_operand0 = src1_centered_integer[31:0];
        math_operand1 = active_src1_scale_bits;
      end
      MA_SRC2_I2F: begin
        math_operation = MATH_I2F_MUL;
        math_operand0 = src2_centered_integer[31:0];
        math_operand1 = active_src2_scale_bits;
      end
      MA_ACT_VALUE: begin
        // Function 26 is the streaming-cache form of SiLU.  A cache miss
        // deliberately executes the exact function-3 math sequence here.
        math_operation = function_mode == 26 ? 4'd3 :
                                               function_mode[3:0];
        if (fp32_less_than(math_rsp_result, active_input_clip_min_bits))
          math_operand0 = active_input_clip_min_bits;
        else if (fp32_less_than(active_input_clip_max_bits, math_rsp_result))
          math_operand0 = active_input_clip_max_bits;
        else
          math_operand0 = math_rsp_result;
      end
      MA_ADD_VALUE: begin
        math_operation = MATH_ADD;
        math_operand0 = fp_src0_q;
        math_operand1 = math_rsp_result;
      end
      MA_SOFT_DIFF: begin
        math_operation = MATH_SUB;
        math_operand0 = math_rsp_result;
        math_operand1 = fp_row_max_q;
      end
      MA_SOFT_EXP: begin
        math_operation = MATH_EXP;
        if (fp32_less_than(math_rsp_result, input_clip_min_bits))
          math_operand0 = input_clip_min_bits;
        else if (fp32_less_than(32'd0, math_rsp_result))
          math_operand0 = 32'd0;
        else
          math_operand0 = math_rsp_result;
      end
      MA_SOFT_VALUE: begin
        math_operation = MATH_MUL;
        math_operand0 = math_rsp_result;
        math_operand1 = fp_row_inverse_q;
      end
      MA_LANE_ADD: begin
        math_operation = MATH_ADD;
        math_operand0 = fp_lane_selected;
        math_operand1 = opcode_q == NPU_COMPLEX_NORM &&
                        phase_q == PH_NORM_ACC && layer_norm_mode
          ? fp_src0_q : math_rsp_result;
      end
      MA_NORM_SQUARE: begin
        math_operation = MATH_MUL;
        math_operand0 = phase_q == PH_NORM_VAR ? math_rsp_result : fp_src0_q;
        math_operand1 = phase_q == PH_NORM_VAR ? math_rsp_result : fp_src0_q;
      end
      MA_NORM_CENTER: begin
        math_operation = MATH_SUB;
        math_operand0 =
          fp_src0_q;
        math_operand1 = fp_row_mean_q;
      end
      MA_NORM_BASE: begin
        math_operation = MATH_MUL;
        if (function_mode == 6) begin
          math_operand0 = fp_src1_q;
          math_operand1 = fp_src0_q;
        end else begin
          math_operand0 = fp_src1_q;
          math_operand1 = math_rsp_result;
        end
      end
      MA_NORM_SCALED: begin
        math_operation = MATH_MUL;
        math_operand0 = math_rsp_result;
        math_operand1 = fp_row_invstd_q;
      end
      MA_NORM_VALUE: begin
        math_operation = MATH_ADD;
        math_operand0 = math_rsp_result;
        math_operand1 = layer_norm_mode ? fp_src2_q : 32'd0;
      end
      MA_WELFORD_DELTA: begin
        math_operation = MATH_SUB;
        math_operand0 = fp_src0_q;
        math_operand1 = fp_row_mean_q;
      end
      MA_WELFORD_COUNT_FP: begin
        math_operation = MATH_I2F_MUL;
        math_operand0 = {23'd0, col_q} + 32'd1;
        math_operand1 = 32'h3f80_0000;
      end
      MA_WELFORD_COUNT_INV,
      MA_COUNT_INV: begin
        math_operation = MATH_RECIP;
        math_operand0 = math_rsp_result;
      end
      MA_WELFORD_MEAN_STEP: begin
        math_operation = MATH_MUL;
        math_operand0 = fp_tmp0_q;
        math_operand1 = math_rsp_result;
      end
      MA_WELFORD_MEAN_NEW: begin
        math_operation = MATH_ADD;
        math_operand0 = fp_row_mean_q;
        math_operand1 = math_rsp_result;
      end
      MA_WELFORD_X_DIFF: begin
        math_operation = MATH_SUB;
        math_operand0 = fp_src0_q;
        math_operand1 = math_rsp_result;
      end
      MA_WELFORD_M2_TERM: begin
        math_operation = MATH_MUL;
        math_operand0 = fp_tmp0_q;
        math_operand1 = math_rsp_result;
      end
      MA_WELFORD_DONE: begin
        math_operation = MATH_ADD;
        math_operand0 = fp_row_sumsq_q;
        math_operand1 = math_rsp_result;
      end
      MA_TOTAL_01: begin
        math_operation = MATH_ADD;
        math_operand0 = fp_lane_sum_q[0];
        math_operand1 = fp_lane_sum_q[1];
      end
      MA_TOTAL_23: begin
        math_operation = MATH_ADD;
        math_operand0 = fp_lane_sum_q[2];
        math_operand1 = fp_lane_sum_q[3];
      end
      MA_TOTAL_FINAL: begin
        math_operation = MATH_ADD;
        math_operand0 = fp_tmp0_q;
        math_operand1 = math_rsp_result;
      end
      MA_COUNT_FP: begin
        math_operation = MATH_I2F_MUL;
        math_operand0 = normalization_count;
        math_operand1 = 32'h3f80_0000;
      end
      MA_MEAN_DONE: begin
        math_operation = MATH_MUL;
        math_operand0 = fp_tmp2_q;
        math_operand1 = math_rsp_result;
      end
      MA_VARIANCE: begin
        math_operation = MATH_MUL;
        math_operand0 =
          phase_q == PH_NORM_VAR ? math_rsp_result : fp_tmp2_q;
        math_operand1 =
          phase_q == PH_NORM_VAR ?
          fp_active_inverse_q : math_rsp_result;
      end
      MA_VARIANCE_EPSILON: begin
        math_operation = MATH_ADD;
        math_operand0 =
          math_rsp_result[31] ? 32'd0 : math_rsp_result;
        math_operand1 = active_epsilon_bits;
      end
      MA_INVSTD: begin
        math_operation = MATH_RSQRT;
        math_operand0 = math_rsp_result;
      end
      MA_F2I: begin
        math_operation = qfp32_requant_mode ? MATH_MUL : MATH_DIV_APRX;
        math_operand0 =
          math_force_zero_q ? 32'd0 :
          (qfp32_requant_mode ? fp_tmp0_q : math_rsp_result);
        math_operand1 = qfp32_requant_mode ?
          qfp32_recip_scale_q : active_dst_scale_bits;
      end
      MA_QFP32_RECIP_SCALE: begin
        math_operation = MATH_RECIP;
        math_operand0 = active_dst_scale_bits;
      end
      default: begin end
    endcase
  end

  assign math_req_valid_o = state_q == ST_MATH_REQ;
  assign math_operation_o = math_operation;
  assign math_operand0_o = math_operand0;
  assign math_operand1_o = math_operand1;
  assign math_rsp_ready_o = state_q == ST_MATH_RSP;

  assign rope_req_valid_o = state_q == ST_ROPE_ENQUEUE;
  assign rope_x0_o = rope_x0_q[15:0];
  assign rope_x1_o = rope_x1_q[15:0];
  assign rope_cos_o = rope_cos_q[15:0];
  assign rope_sin_o = rope_sin_q[15:0];
  assign rope_dst0_addr_o = rope_dst_first_addr[19:0];
  assign rope_dst1_addr_o = rope_dst_second_addr[19:0];
  assign rope_rsp_ready_o = state_q == ST_ROPE_RESULT &&
                            rope_rsp_valid_i;

  math_action_t math_action_d;
  state_t state_d;
  logic [$bits(math_force_zero_q)-1:0] math_force_zero_d;
  logic [$bits(status_q)-1:0] status_d;
  logic [$bits(fault_addr_q)-1:0] fault_addr_d;
  logic [$bits(row_q)-1:0] row_d;
  logic [$bits(col_q)-1:0] col_d;
  logic [$bits(src0_row_addr_q)-1:0] src0_row_addr_d;
  logic [$bits(src1_row_addr_q)-1:0] src1_row_addr_d;
  logic [$bits(src2_row_addr_q)-1:0] src2_row_addr_d;
  logic [$bits(dst_row_addr_q)-1:0] dst_row_addr_d;
  logic [$bits(mask_row_addr_q)-1:0] mask_row_addr_d;
  logic [$bits(valid_length_row_addr_q)-1:0] valid_length_row_addr_d;
  logic [$bits(causal_query_position_q)-1:0] causal_query_position_d;
  logic [$bits(stat_dst_addr_q)-1:0] stat_dst_addr_d;
  logic [$bits(phase_q)-1:0] phase_d;
  logic [$bits(progress_q)-1:0] progress_d;
  logic [$bits(qparam_index_q)-1:0] qparam_index_d;
  logic [$bits(qparam_addr_q)-1:0] qparam_addr_d;
  logic [$bits(src0_addr_q)-1:0] src0_addr_d;
  logic [$bits(src1_addr_q)-1:0] src1_addr_d;
  logic [$bits(src2_addr_q)-1:0] src2_addr_d;
  logic [$bits(current_dst_addr_q)-1:0] current_dst_addr_d;
  logic [$bits(mask_addr_q)-1:0] mask_addr_d;
  logic [$bits(current_valid_length_addr_q)-1:0] current_valid_length_addr_d;
  logic [$bits(derived_mask_valid_q)-1:0] derived_mask_valid_d;
  logic [$bits(desc_q)-1:0] desc_d;
  logic [$bits(opcode_q)-1:0] opcode_d;
  logic [$bits(qparam_q[0])-1:0] qparam_d [0:15];
  logic qact_lut_build_active_d;
  logic [7:0] qact_lut_build_index_d;
  logic [5:0] qact_lut_preload_word_d;
  logic qact_lut_preload_outstanding_d;
  logic qact_lut_cache_valid_d;
  logic [19:0] qact_lut_cache_params_addr_d;
  logic [31:0] qact_lut_cache_key_d [0:6];
  logic qact_lut_store_d;
  logic [7:0] qact_lut_store_index_d;
  logic [7:0] qact_lut_store_value_d;
  logic [$bits(valid_seen_q)-1:0] valid_seen_d;
  logic signed [$bits(stat_sum_q)-1:0] stat_sum_d;
  logic signed [$bits(stat_sumsq_q)-1:0] stat_sumsq_d;
  logic signed [$bits(stat_max_q)-1:0] stat_max_d;
  logic [$bits(stat_argmax_index_q)-1:0] stat_argmax_index_d;
  logic [$bits(stat_sumsq_overflow_q)-1:0] stat_sumsq_overflow_d;
  logic [$bits(fp_row_sum_q)-1:0] fp_row_sum_d;
  logic [$bits(fp_row_sumsq_q)-1:0] fp_row_sumsq_d;
  logic [$bits(fp_lane_sum_q[0])-1:0] fp_lane_sum_d [0:3];
  logic [$bits(fp_row_max_q)-1:0] fp_row_max_d;
  logic [$bits(fp_row_mean_q)-1:0] fp_row_mean_d;
  logic [$bits(fp_row_invstd_q)-1:0] fp_row_invstd_d;
  logic [$bits(fp_row_inverse_q)-1:0] fp_row_inverse_d;
  logic slice_active_d;
  logic [7:0] slice_opcode_d;
  logic [31:0] slice_function_d;
  logic [7:0] slice_dtype_tuple_d;
  logic slice_argmax_fp32_d;
  logic slice_argmax_tiled_c_d;
  logic [19:0] slice_qparams_addr_d;
  logic [1:0] slice_phase_d;
  logic [31:0] slice_total_count_d;
  logic [31:0] slice_phase_count_d;
  logic [31:0] slice_output_count_d;
  logic norm_source_cache_valid_d;
  logic [$bits(fp_src0_q)-1:0] fp_src0_d;
  logic [$bits(fp_src1_q)-1:0] fp_src1_d;
  logic [$bits(fp_src2_q)-1:0] fp_src2_d;
  logic [$bits(fp_active_inverse_q)-1:0] fp_active_inverse_d;
  logic [$bits(fp_tmp0_q)-1:0] fp_tmp0_d;
  logic [$bits(fp_tmp1_q)-1:0] fp_tmp1_d;
  logic [$bits(fp_tmp2_q)-1:0] fp_tmp2_d;
  logic [$bits(row_key_length_q)-1:0] row_key_length_d;
  logic signed [$bits(result_q)-1:0] result_d;
  logic [$bits(int4_low_result_q)-1:0] int4_low_result_d;
  logic [$bits(rope_read_step_q)-1:0] rope_read_step_d;
  logic [$bits(rope_write_second_q)-1:0] rope_write_second_d;
  logic rope_loading_done_d;
  logic rope_enqueue_pending_d;
  logic [31:0] rope_submitted_d;
  logic [31:0] rope_completed_d;
  logic signed [$bits(rope_x0_q)-1:0] rope_x0_d;
  logic signed [$bits(rope_x1_q)-1:0] rope_x1_d;
  logic signed [$bits(rope_cos_q)-1:0] rope_cos_d;
  logic signed [$bits(rope_sin_q)-1:0] rope_sin_d;
  logic signed [$bits(rope_output1_q)-1:0] rope_output1_d;
  logic [19:0] rope_output1_addr_d;
  logic [$bits(qvalue0_q)-1:0] qvalue0_d;
  logic [$bits(qvalue1_q)-1:0] qvalue1_d;
  logic [$bits(qstep_q)-1:0] qstep_d;
  logic [$bits(qraw_q)-1:0] qraw_d;
  logic [$bits(qoffset_q)-1:0] qoffset_d;
  logic [$bits(qmin_q)-1:0] qmin_d;
  logic [$bits(qmax_q)-1:0] qmax_d;
  logic [$bits(qleft_q)-1:0] qleft_d;
  logic [$bits(qright_q)-1:0] qright_d;
  logic [$bits(qexponent_q)-1:0] qexponent_d;
  logic [$bits(qhigh_q)-1:0] qhigh_d;
  logic [$bits(qoutput_q)-1:0] qoutput_d;
  logic signed [$bits(stat_square_q)-1:0] stat_square_d;
  logic [$bits(stat_square_last_q)-1:0] stat_square_last_d;
  logic [$bits(stat_square_overflow_mode_q)-1:0] stat_square_overflow_mode_d;
  logic [$bits(f2i_quotient_q)-1:0] f2i_quotient_d;
  logic [$bits(f2i_input_q)-1:0] f2i_input_d;
  logic [$bits(f2i_significand_q)-1:0] f2i_significand_d;
  logic signed [$bits(f2i_unbiased_q)-1:0] f2i_unbiased_d;
  logic [$bits(f2i_remainder_q)-1:0] f2i_remainder_d;
  logic [$bits(f2i_halfway_q)-1:0] f2i_halfway_d;
  logic [$bits(f2i_sign_q)-1:0] f2i_sign_d;
  logic [$bits(f2i_force_limit_q)-1:0] f2i_force_limit_d;
  logic [$bits(f2i_exceptional_q)-1:0] f2i_exceptional_d;
  logic [$bits(f2i_round_mode_q)-1:0] f2i_round_mode_d;
  logic [$bits(f2i_dst_dtype_q)-1:0] f2i_dst_dtype_d;
  logic [$bits(f2i_overflow_mode_q)-1:0] f2i_overflow_mode_d;
  logic [$bits(f2i_phase_q)-1:0] f2i_phase_d;
  logic [$bits(f2i_dst_addr_q)-1:0] f2i_dst_addr_d;
  logic [$bits(f2i_increment_q)-1:0] f2i_increment_d;
  logic [$bits(f2i_magnitude_q)-1:0] f2i_magnitude_d;
  logic signed [$bits(f2i_rounded_q)-1:0] f2i_rounded_d;
  logic signed [$bits(f2i_output_integer_q)-1:0] f2i_output_integer_d;

  // Sliced INT16 RMSNorm reads its source row once during reduction and
  // again during output. Keep the reduction values in BRAM-inferable
  // storage so the output phase does not re-arbitrate those L1 lines.
  wire norm_source_cache_write = state_q == ST_COMPUTE && slice_mode &&
      phase_q == PH_NORM_ACC && function_mode == 6 &&
      src0_dtype == NPU_DTYPE_INT16;
  wire norm_source_cache_read = state_q == ST_ADDR_PREP &&
      norm_source_cache_mode;

  // Replay is enabled only for sliced INT16 RMSNorm. Store its native
  // signed payload; regenerate the repeated sign bits after the RAM read.
  npu_sync_sdp_ram #(.WIDTH(16), .DEPTH(4096), .BLOCK_RAM(1'b1)) u_norm_source_cache (
    .clk_i(clk_i),
    .write_valid_i(norm_source_cache_write),
    .write_addr_i(norm_source_reduce_position[11:0]),
    .write_data_i(src0_value_i[15:0]),
    .read_valid_i(norm_source_cache_read),
    .read_addr_i(norm_source_cache_position[11:0]),
    .read_data_o(norm_source_cache_word)
  );



  npu_byte_lookup_table #(.READ_PORTS(9), .SYNC_READ(1)) u_qact_lookup_table (
    .clk_i(clk_i),
    // The scalar source and its table value are captured on the same edge.
    // This retains the existing SRC0_RSP -> COMPUTE latency.
    .read_enable_i({((state_q == ST_SRC0_REQ || state_q == ST_SRC0_RSP) &&
        mem_rsp_valid_i && mem_rsp_ready_o && mem_rsp_status_i == 0),
        {8{qact_lut_read_valid_i}}}),
    .byte_write_i(qact_lut_store_d),
    .byte_addr_i(qact_lut_store_index_d),
    .byte_data_i(qact_lut_store_value_d),
    .row_write_i(state_q == ST_QACT_LUT_PRELOAD && mem_rsp_valid_i &&
        mem_rsp_ready_o && mem_rsp_status_i == 0),
    .row_addr_i(qact_lut_preload_word_q),
    .row_data_i(mem_rsp_element_i[31:0]),
    .read_addr_i({(qact_source_byte_i ^ 8'h80), qact_lut_index7_i,
        qact_lut_index6_i, qact_lut_index5_i, qact_lut_index4_i,
        qact_lut_index3_i, qact_lut_index2_i, qact_lut_index1_i,
        qact_lut_index0_i}),
    .read_data_o(qact_lut_read_data)
  );

  function automatic logic phase_writes_tensor(input logic [3:0] phase);
    return phase == PH_ELEMENT || phase == PH_SOFT_OUT ||
           phase == PH_NORM_OUT || phase == PH_STAT_OUT;
  endfunction



  assign input_word_o = {src2_addr_q[19:3], src1_addr_q[19:3], src0_addr_q[19:3]};
  assign write_intent_addr_o = current_dst_addr_q[19:0];

  always_comb begin
    task_ready_o = (state_q == ST_IDLE);
    done_valid_o = (state_q == ST_DONE);
    done_status_o = status_q;
    done_fault_addr_o = fault_addr_q;
    done_progress_o = {{48{1'b0}}, progress_q};

    mem_req_valid_o = 1'b0;
    mem_req_write_o = 1'b0;
    mem_req_kind_o = MEM_REQ_VLEN;
    mem_req_addr_o = 20'd0;
    mem_req_dtype_o = NPU_DTYPE_INT8;
    mem_req_value_o = 32'sd0;
    mem_rsp_ready_o = 1'b0;

    case (state_q)
      ST_QPARAM_REQ: begin
        mem_req_valid_o = 1'b1;
        mem_req_kind_o = MEM_REQ_QPARAM;
        mem_req_addr_o = qparam_addr_q[19:0];
        mem_req_dtype_o = NPU_DTYPE_INT32;
      end
      ST_QACT_LUT_PRELOAD: begin
        // The 256-byte compiler-generated QLT1 table is loaded as one
        // request/response stream.  A single phase plus a word counter
        // replaces the 256 iterations through I2F, SiLU and F2I states.
        mem_req_valid_o = !qact_lut_preload_outstanding_q;
        mem_rsp_ready_o = 1'b1;
        mem_req_kind_o = MEM_REQ_QPARAM;
        mem_req_addr_o = qparam_q[7][19:0] +
                         {12'd0, qact_lut_preload_word_q, 2'b00};
        mem_req_dtype_o = NPU_DTYPE_INT32;
      end
      ST_VLEN_REQ: begin
        mem_req_valid_o = 1'b1;
        mem_req_kind_o = MEM_REQ_VLEN;
        mem_req_addr_o = current_valid_length_addr_q[19:0];
        mem_req_dtype_o = NPU_DTYPE_INT32;
      end
      ST_MASK_REQ: begin
        mem_req_valid_o = 1'b1;
        mem_req_kind_o = MEM_REQ_MASK;
        mem_req_addr_o = mask_addr_q[19:0];
        mem_req_dtype_o = NPU_DTYPE_INT8;
      end
      ST_SRC0_REQ: begin
        mem_rsp_ready_o = 1'b1;
        mem_req_valid_o = 1'b1;
        mem_req_kind_o = MEM_REQ_SRC0;
        mem_req_addr_o = src0_addr_q[19:0];
        mem_req_dtype_o = src0_dtype;
      end
      ST_SRC1_REQ: begin
        mem_rsp_ready_o = 1'b1;
        mem_req_valid_o = 1'b1;
        mem_req_kind_o = MEM_REQ_SRC1;
        mem_req_addr_o = src1_addr_q[19:0];
        mem_req_dtype_o = src1_dtype;
      end
      ST_SRC2_REQ: begin
        mem_rsp_ready_o = 1'b1;
        mem_req_valid_o = 1'b1;
        mem_req_kind_o = MEM_REQ_SRC2;
        mem_req_addr_o = src2_addr_q[19:0];
        mem_req_dtype_o = src2_dtype;
      end
      ST_WRITE_REQ: begin
        mem_req_valid_o =
          !current_dst_addr_q[20] && !packed_int4_defer_write;
        mem_req_write_o = 1'b1;
        mem_req_kind_o = MEM_REQ_WRITE;
        mem_req_addr_o = current_dst_addr_q[19:0];
        mem_req_dtype_o = packed_int4_dst ? NPU_DTYPE_INT8 : dst_dtype;
        if (packed_int4_dst)
          mem_req_value_o = col_q[0]
            ? {24'd0, result_q[3:0], int4_low_result_q}
            : {24'd0, 4'd0, result_q[3:0]};
        else
          mem_req_value_o = result_q[31:0];
      end
      ST_VLEN_RSP,
      ST_QPARAM_RSP,
      ST_MASK_RSP,
      ST_SRC0_RSP,
      ST_SRC1_RSP,
      ST_SRC2_RSP,
      ST_WRITE_RSP: mem_rsp_ready_o = 1'b1;
      default: begin end
    endcase
  end

  // STAT square, raw integer multiply, and Q31 scaling run in disjoint
  // states. Load their operands into qleft/qright before reaching the shared
  // multiplier. This removes a state-controlled mux from both DSP inputs and
  // keeps the multiplier-to-register path within one pipeline stage.
  wire signed [62:0] qfull_product = 63'($signed(qleft_q) * $signed(qright_q));
  wire signed [31:0] qrounded =
    qadd_rounding_divide_by_pot(qhigh_q, qexponent_q);

  // One next-state process owns all control decisions. Only architectural
  // control receives asynchronous reset; inactive payload stays reset-free.
  always_comb begin
    logic signed [63:0] next_stat;
    logic signed [63:0] valid_length_value;
    logic [31:0] activation_value;
    logic [31:0] softmax_difference;
    logic [32:0] f2i_quotient;
    logic [23:0] f2i_remainder;
    logic [23:0] f2i_remainder_mask;
    logic [23:0] f2i_halfway;
    logic f2i_force_limit;
    logic f2i_increment;
    integer f2i_shift_amount;
    logic output_overflow;
    logic current_valid;
    logic signed [31:0] qinput;
    logic signed [31:0] qshift;
    math_action_d = math_action_q;
    qfp32_recip_scale_d = qfp32_recip_scale_q;
    state_d = state_q;
    math_force_zero_d = math_force_zero_q;
    // Status and fault address are only architecturally observed in ST_DONE.
    // Defaulting them removes a 48-bit feedback input from the large error
    // mux; ST_DONE explicitly retains the completed record under backpressure.
    status_d = NPU_STATUS_SUCCESS;
    fault_addr_d = 48'd0;
    row_d = row_q;
    col_d = col_q;
    src0_row_addr_d = src0_row_addr_q;
    src1_row_addr_d = src1_row_addr_q;
    src2_row_addr_d = src2_row_addr_q;
    dst_row_addr_d = dst_row_addr_q;
    mask_row_addr_d = mask_row_addr_q;
    valid_length_row_addr_d = valid_length_row_addr_q;
    causal_query_position_d = causal_query_position_q;
    stat_dst_addr_d = stat_dst_addr_q;
    phase_d = phase_q;
    progress_d = progress_q;
    qparam_index_d = qparam_index_q;
    qparam_addr_d = qparam_addr_q;
    qact_lut_build_active_d = qact_lut_build_active_q;
    qact_lut_build_index_d = qact_lut_build_index_q;
    qact_lut_preload_word_d = qact_lut_preload_word_q;
    qact_lut_preload_outstanding_d = qact_lut_preload_outstanding_q;
    qact_lut_cache_valid_d = qact_lut_cache_valid_q;
    qact_lut_cache_params_addr_d = qact_lut_cache_params_addr_q;
    for (int index = 0; index < 7; index++)
      qact_lut_cache_key_d[index] = qact_lut_cache_key_q[index];
    qact_lut_store_d = 1'b0;
    qact_lut_store_index_d = 8'd0;
    qact_lut_store_value_d = 8'd0;
    src0_addr_d = src0_addr_q;
    src1_addr_d = src1_addr_q;
    src2_addr_d = src2_addr_q;
    current_dst_addr_d = current_dst_addr_q;
    mask_addr_d = mask_addr_q;
    current_valid_length_addr_d = current_valid_length_addr_q;
    derived_mask_valid_d = derived_mask_valid_q;
    desc_d = desc_q;
    opcode_d = opcode_q;
    for (int index = 0; index < 16; index++) qparam_d[index] = qparam_q[index];
    valid_seen_d = valid_seen_q;
    stat_sum_d = stat_sum_q;
    stat_sumsq_d = stat_sumsq_q;
    stat_max_d = stat_max_q;
    stat_argmax_index_d = stat_argmax_index_q;
    stat_sumsq_overflow_d = stat_sumsq_overflow_q;
    fp_row_sum_d = fp_row_sum_q;
    fp_row_sumsq_d = fp_row_sumsq_q;
    for (int index = 0; index < 4; index++) fp_lane_sum_d[index] = fp_lane_sum_q[index];
    fp_row_max_d = fp_row_max_q;
    fp_row_mean_d = fp_row_mean_q;
    fp_row_invstd_d = fp_row_invstd_q;
    fp_row_inverse_d = fp_row_inverse_q;
    slice_active_d = slice_active_q;
    slice_opcode_d = slice_opcode_q;
    slice_function_d = slice_function_q;
    slice_dtype_tuple_d = slice_dtype_tuple_q;
    slice_argmax_fp32_d = slice_argmax_fp32_q;
    slice_argmax_tiled_c_d = slice_argmax_tiled_c_q;
    slice_qparams_addr_d = slice_qparams_addr_q;
    slice_phase_d = slice_phase_q;
    slice_total_count_d = slice_total_count_q;
    slice_phase_count_d = slice_phase_count_q;
    slice_output_count_d = slice_output_count_q;
    norm_source_cache_valid_d = norm_source_cache_valid_q;
    fp_src0_d = fp_src0_q;
    fp_src1_d = fp_src1_q;
    fp_src2_d = fp_src2_q;
    fp_active_inverse_d = fp_active_inverse_q;
    fp_tmp0_d = fp_tmp0_q;
    fp_tmp1_d = fp_tmp1_q;
    fp_tmp2_d = fp_tmp2_q;
    row_key_length_d = row_key_length_q;
    result_d = result_q;
    int4_low_result_d = int4_low_result_q;
    rope_read_step_d = rope_read_step_q;
    rope_write_second_d = rope_write_second_q;
    rope_loading_done_d = rope_loading_done_q;
    rope_enqueue_pending_d = rope_enqueue_pending_q;
    rope_submitted_d = rope_submitted_q;
    rope_completed_d = rope_completed_q;
    rope_x0_d = rope_x0_q;
    rope_x1_d = rope_x1_q;
    rope_cos_d = rope_cos_q;
    rope_sin_d = rope_sin_q;
    rope_output1_d = rope_output1_q;
    rope_output1_addr_d = rope_output1_addr_q;
    qvalue0_d = qvalue0_q;
    qvalue1_d = qvalue1_q;
    qstep_d = qstep_q;
    qraw_d = qraw_q;
    qoffset_d = qoffset_q;
    qmin_d = qmin_q;
    qmax_d = qmax_q;
    qleft_d = qleft_q;
    qright_d = qright_q;
    qexponent_d = qexponent_q;

    qhigh_d = qhigh_q;
    qhigh_increment_d = qhigh_increment_q;

    qoutput_d = qoutput_q;
    stat_square_d = stat_square_q;
    stat_square_last_d = stat_square_last_q;
    stat_square_overflow_mode_d = stat_square_overflow_mode_q;
    f2i_quotient_d = f2i_quotient_q;
    f2i_input_d = f2i_input_q;
    f2i_significand_d = f2i_significand_q;
    f2i_unbiased_d = f2i_unbiased_q;
    f2i_remainder_d = f2i_remainder_q;
    f2i_halfway_d = f2i_halfway_q;
    f2i_sign_d = f2i_sign_q;
    f2i_force_limit_d = f2i_force_limit_q;
    f2i_exceptional_d = f2i_exceptional_q;
    f2i_round_mode_d = f2i_round_mode_q;
    f2i_dst_dtype_d = f2i_dst_dtype_q;
    f2i_overflow_mode_d = f2i_overflow_mode_q;
    f2i_phase_d = f2i_phase_q;
    f2i_dst_addr_d = f2i_dst_addr_q;
    f2i_increment_d = f2i_increment_q;
    f2i_magnitude_d = f2i_magnitude_q;
    f2i_rounded_d = f2i_rounded_q;
    f2i_output_integer_d = f2i_output_integer_q;
    next_stat = '0;
    valid_length_value = '0;
    activation_value = '0;
    softmax_difference = '0;

    f2i_quotient = '0;
    f2i_remainder = '0;
    f2i_remainder_mask = '0;
    f2i_halfway = '0;
    f2i_force_limit = '0;
    f2i_increment = '0;
    f2i_shift_amount = '0;
    output_overflow = '0;
    current_valid = '0;
    qinput = '0;
    qshift = '0;
    begin
      unique case (state_q)
        ST_IDLE: begin
          status_d = NPU_STATUS_SUCCESS;
          fault_addr_d = 48'd0;
          progress_d = '0;
          if (task_valid_i) begin
            desc_d = desc_i;
            opcode_d = opcode_i;
            state_d = ST_CHECK;
          end
        end

        ST_CHECK: begin
          if (!opcode_known(opcode_q))
            begin status_d = NPU_STATUS_ILLEGAL_OPCODE; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (desc_version != 8'h01 || desc_type != 8'h04 ||
                   desc_bytes != 16'd256)
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (!dtype_valid(src0_dtype) ||
                   ((opcode_q == NPU_COMPLEX_ADD_RESCALE ||
                     opcode_q == NPU_COMPLEX_MUL_RESCALE ||
                     opcode_q == NPU_COMPLEX_NORM ||
                     opcode_q == NPU_COMPLEX_ROPE) &&
                    !dtype_valid(src1_dtype)) ||
                   (opcode_q == NPU_COMPLEX_NORM &&
                    layer_norm_mode &&
                    !dtype_valid(src2_dtype)) ||
                   !dtype_valid(dst_dtype) ||
                   numeric_cfg[9:8] != 0 ||
                   numeric_cfg[31:18] != 0)
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else
            state_d = ST_CHECK_FUNCTION;
        end

        // Keep the full 32-bit function comparison out of the remaining
        // descriptor predicate tree.  This is a real pipeline boundary:
        // malformed functions finish here, valid functions advance one
        // cycle before miscellaneous mode checks are evaluated.
        ST_CHECK_FUNCTION: begin
          status_d = NPU_STATUS_BAD_DESC;
          if (!function_matches(opcode_q, function_mode))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else
            state_d = ST_CHECK_MISC;
        end

        ST_CHECK_MISC: begin
          status_d = NPU_STATUS_BAD_DESC;
          if (approx_mode != 0 || overflow_mode > 2 ||
                   all_mask_mode > 1 || stats_mode > 1 ||
                   mask_mode > 3 || scratch_request_elems > 4096 ||
                   src1_broadcast > 3 ||
                   (matrix_compact_a &&
                    opcode_q != NPU_COMPLEX_REQUANTIZE &&
                    opcode_q != NPU_COMPLEX_FP32_REQUANTIZE &&
                    opcode_q != NPU_COMPLEX_ARGMAX) ||
                   (zero_point_enable &&
                    opcode_q != NPU_COMPLEX_ADD_RESCALE &&
                    opcode_q != NPU_COMPLEX_MUL_RESCALE &&
                    opcode_q != NPU_COMPLEX_REQUANTIZE &&
                    opcode_q != NPU_COMPLEX_FP32_REQUANTIZE &&
                    opcode_q != NPU_COMPLEX_ACT &&
                    !generic_softmax_mode &&
                    opcode_q != NPU_COMPLEX_NORM) ||
                   src0_zero_point != 0 || src1_zero_point != 0 ||
                   src2_zero_point != 0 || dst_zero_point != 0)
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (desc_q[16'haf * 8] != 0 &&
                   (opcode_q != NPU_COMPLEX_NORM ||
                    desc_q[16'haf * 8] != 1))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else
            state_d = ST_CHECK_ADDR;
        end

        // Keep generic address/shape validation in a separate cycle from the
        // opcode/function decoder.  Besides making descriptor errors retain
        // their original priority, this prevents the 32-bit function field
        // from feeding the complete validation/status priority chain.
        ST_CHECK_ADDR: begin
          if (stats_mode != 0 &&
                   !(opcode_q == NPU_COMPLEX_NORM &&
                     layer_norm_mode))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (src0_base[63:20] != 0 || dst_base[63:20] != 0 ||
                   ((opcode_q == NPU_COMPLEX_ADD_RESCALE ||
                     opcode_q == NPU_COMPLEX_MUL_RESCALE ||
                     opcode_q == NPU_COMPLEX_NORM ||
                     opcode_q == NPU_COMPLEX_ROPE) &&
                    src1_base[63:20] != 0) ||
                   (opcode_q == NPU_COMPLEX_NORM &&
                    layer_norm_mode && src2_base[63:20] != 0) ||
                   (mask_mode == 1 && mask_base[63:20] != 0) ||
                   (mask_mode == 3 &&
                    valid_length_base[63:20] != 0) ||
                   (qparam_mode && qparams_base[63:20] != 0) ||
                   aux0_addr_high != 0 || aux1_addr_high != 0)
            begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (qparam_mode &&
                   (qparams_base[5:0] != 0 ||
                    qparams_base[19:0] > 20'hfffc0))
            begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = qparams_base[47:0]; state_d = ST_DONE; end
          else if ((!qparam_mode && qparams_base != 0) ||
                   (!qadd_mode && !qmul_mode && src1_broadcast != 0))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (src0_row_stride_high ||
                   dst_row_stride_high ||
                   ((opcode_q == NPU_COMPLEX_ADD_RESCALE ||
                     opcode_q == NPU_COMPLEX_MUL_RESCALE ||
                     opcode_q == NPU_COMPLEX_NORM ||
                     opcode_q == NPU_COMPLEX_ROPE) &&
                    src1_row_stride_high) ||
                   (opcode_q == NPU_COMPLEX_NORM &&
                    layer_norm_mode &&
                    src2_row_stride_high) ||
                   (generic_softmax_mode &&
                    mask_mode == 1 &&
                    |mask_row_stride[31:20]) ||
                   (generic_softmax_mode &&
                    mask_mode == 3 &&
                    |valid_length_stride[31:20]))
            begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (!length_fits_l1(length, src0_dtype) ||
                   !length_fits_l1(length, dst_dtype) ||
                   ((opcode_q == NPU_COMPLEX_ADD_RESCALE ||
                     opcode_q == NPU_COMPLEX_MUL_RESCALE ||
                     opcode_q == NPU_COMPLEX_NORM ||
                     opcode_q == NPU_COMPLEX_ROPE) &&
                    !length_fits_l1(length, src1_dtype)) ||
                   (opcode_q == NPU_COMPLEX_NORM &&
                    layer_norm_mode &&
                    !length_fits_l1(length, src2_dtype)))
            begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if ((rows == 0 || length == 0) &&
                   valid_length != 0)
            begin status_d = NPU_STATUS_BAD_SHAPE; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (rows != 0 && length != 0 &&
                   (valid_length == 0 || valid_length > length))
            begin status_d = NPU_STATUS_BAD_SHAPE; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (rows != 0 && length == 0 &&
                   !(opcode_q == NPU_COMPLEX_ACT ||
                     opcode_q == NPU_COMPLEX_ADD_RESCALE ||
                     opcode_q == NPU_COMPLEX_MUL_RESCALE ||
                     opcode_q == NPU_COMPLEX_REQUANTIZE ||
                     opcode_q == NPU_COMPLEX_FP32_REQUANTIZE))
            begin status_d = NPU_STATUS_BAD_SHAPE; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else
            state_d = ST_CHECK_MODE;
        end

        ST_CHECK_MODE: begin
          // All failures below are BAD_DESC except the leading result-dtype
          // check.  Preload the common code so the long opcode-specific
          // predicate chain controls only the state transition.
          status_d = NPU_STATUS_BAD_DESC;
          if ((generic_stat_mode ||
                    opcode_q == NPU_COMPLEX_ARGMAX) &&
                   dst_dtype != NPU_DTYPE_INT32)
            begin status_d = NPU_STATUS_DTYPE_UNSUPPORTED; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (generic_stat_mode &&
                   (scale_mode != 0 || internal_fp32_enable ||
                    zero_point_enable ||
                    saturate_enable != (overflow_mode == 0)))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (opcode_q == NPU_COMPLEX_ARGMAX &&
                   (scale_mode != 0 || zero_point_enable ||
                    saturate_enable != (overflow_mode == 0) ||
                    (internal_fp32_enable &&
                     src0_dtype != NPU_DTYPE_INT32) ||
                    (matrix_tiled_c_input &&
                     (src0_dtype != NPU_DTYPE_INT8 || rows != 1))))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (opcode_q == NPU_COMPLEX_ROPE &&
                   (src0_dtype != NPU_DTYPE_INT16 ||
                    src1_dtype != NPU_DTYPE_INT16 ||
                    src2_dtype != NPU_DTYPE_INT4 ||
                    dst_dtype != NPU_DTYPE_INT16 ||
                    rows == 0 || rows > 32 ||
                    length < 2 || length > 256 ||
                    valid_length != length ||
                    src0_row_stride != {10'd0, length[8:0], 1'b0} ||
                    src1_row_stride != {10'd0, length[8:0], 1'b0} ||
                    dst_row_stride != {10'd0, length[8:0], 1'b0} ||
                    scale_mode != 0 || internal_fp32_enable ||
                    zero_point_enable || !saturate_enable ||
                    overflow_mode != 0 || round_mode != 0 ||
                    scratch_request_elems != 0 || length[0] ||
                    src2_base != 0 || src0_scale_bits != 0 ||
                    src1_scale_bits != 0 || src2_scale_bits != 0 ||
                    dst_scale_bits != 0))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (qadd_mode &&
                   (scale_mode != 0 || internal_fp32_enable ||
                    !saturate_enable || overflow_mode != 0 ||
                    src0_dtype != src1_dtype ||
                    src0_dtype != dst_dtype ||
                    (src0_dtype != NPU_DTYPE_INT4 &&
                     src0_dtype != NPU_DTYPE_INT8 &&
                     src0_dtype != NPU_DTYPE_INT16)))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (qmul_mode &&
                   (scale_mode != 0 || internal_fp32_enable ||
                    !saturate_enable || overflow_mode != 0 ||
                    src0_dtype != src1_dtype ||
                    src0_dtype != dst_dtype ||
                    (src0_dtype != NPU_DTYPE_INT4 &&
                     src0_dtype != NPU_DTYPE_INT8 &&
                     src0_dtype != NPU_DTYPE_INT16)))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (qrequant_mode &&
                   (scale_mode != 0 || internal_fp32_enable ||
                    !saturate_enable || overflow_mode != 0 ||
                    (src0_dtype != NPU_DTYPE_INT8 &&
                     src0_dtype != NPU_DTYPE_INT16 &&
                     src0_dtype != NPU_DTYPE_INT32) ||
                    (dst_dtype != NPU_DTYPE_INT4 &&
                     dst_dtype != NPU_DTYPE_INT8 &&
                     dst_dtype != NPU_DTYPE_INT16) ||
                    (matrix_compact_a &&
                     (rows != 1 || dst_dtype != NPU_DTYPE_INT8 ||
                      dst_row_stride != compact_a_row_bytes))))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (qfp32_requant_mode &&
                   (scale_mode != 0 || !internal_fp32_enable ||
                    !saturate_enable || overflow_mode != 0 ||
                    round_mode != 0 ||
                    src0_dtype != NPU_DTYPE_INT32 ||
                    src1_dtype != NPU_DTYPE_RESERVED ||
                    src2_dtype != NPU_DTYPE_RESERVED ||
                    (dst_dtype != NPU_DTYPE_INT4 &&
                     dst_dtype != NPU_DTYPE_INT8 &&
                     dst_dtype != NPU_DTYPE_INT16) ||
                    rows == 0 || rows > 32 ||
                    length == 0 || length > 256 ||
                    valid_length != length ||
                    src0_row_stride !=
                      ({9'd0, length[8:1], 3'b000} +
                       (length[0] ? 20'd8 : 20'd0)) ||
                    dst_row_stride !=
                      (matrix_compact_a
                         ? compact_a_row_bytes
                         : dst_dtype == NPU_DTYPE_INT4
                         ? ({12'd0, length[8:1]} +
                            (length[0] ? 20'd1 : 20'd0))
                         : dst_dtype == NPU_DTYPE_INT16
                           ? {10'd0, length[8:0], 1'b0}
                           : {11'd0, length[8:0]}) ||
                    (matrix_compact_a &&
                     (rows != 1 || dst_dtype != NPU_DTYPE_INT8)) ||
                    src1_base != 0 || src2_base != 0 ||
                    src1_row_stride != 0 || src2_row_stride != 0))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (qact_mode &&
                   (scale_mode != 0 || !internal_fp32_enable ||
                    !saturate_enable || overflow_mode != 0 ||
                    src0_dtype != dst_dtype ||
                    (src0_dtype != NPU_DTYPE_INT4 &&
                     src0_dtype != NPU_DTYPE_INT8 &&
                     src0_dtype != NPU_DTYPE_INT16)))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (qsoftmax_mode &&
                   (scale_mode != 0 || !internal_fp32_enable ||
                    !saturate_enable || overflow_mode != 0 ||
                    src0_dtype != dst_dtype ||
                    (src0_dtype != NPU_DTYPE_INT4 &&
                     src0_dtype != NPU_DTYPE_INT8 &&
                     src0_dtype != NPU_DTYPE_INT16) ||
                    mask_mode != 0 || all_mask_mode != 0))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (qnorm_mode &&
                   (scale_mode != 0 || !internal_fp32_enable ||
                    !saturate_enable || overflow_mode != 0 ||
                    src0_dtype != src1_dtype ||
                    src0_dtype != dst_dtype ||
                    (layer_norm_mode &&
                     src0_dtype != src2_dtype) ||
                    epsilon_bits != 0 ||
                    (src0_dtype != NPU_DTYPE_INT4 &&
                     src0_dtype != NPU_DTYPE_INT8 &&
                     src0_dtype != NPU_DTYPE_INT16)))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (opcode_q == NPU_COMPLEX_NORM &&
                   (src0_dtype == NPU_DTYPE_INT32 ||
                    src1_dtype == NPU_DTYPE_INT32 ||
                    dst_dtype == NPU_DTYPE_INT32 ||
                    (layer_norm_mode && src2_dtype == NPU_DTYPE_INT32)) &&
                   !raw_fp32_norm)
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (!generic_stat_mode &&
                   opcode_q != NPU_COMPLEX_ARGMAX &&
                   opcode_q != NPU_COMPLEX_ROPE && !qparam_mode &&
                   (scale_mode != 1 || !internal_fp32_enable ||
                    zero_point_enable || !saturate_enable ||
                    overflow_mode != 0))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (qparam_mode &&
                   (src0_scale_bits != 0 || src1_scale_bits != 0 ||
                    src2_scale_bits != 0 || dst_scale_bits != 0))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (!generic_stat_mode &&
                   opcode_q != NPU_COMPLEX_ARGMAX &&
                   opcode_q != NPU_COMPLEX_ROPE && !qparam_mode &&
                   (!fp32_finite_positive(src0_scale_bits) ||
                    !fp32_finite_positive(dst_scale_bits) ||
                    ((opcode_q == NPU_COMPLEX_ADD_RESCALE ||
                      opcode_q == NPU_COMPLEX_MUL_RESCALE ||
                      opcode_q == NPU_COMPLEX_NORM) &&
                     !fp32_finite_positive(src1_scale_bits)) ||
                    (opcode_q == NPU_COMPLEX_NORM &&
                     layer_norm_mode &&
                     !fp32_finite_positive(src2_scale_bits))))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (opcode_q == NPU_COMPLEX_NORM && !qnorm_mode &&
                   !fp32_finite_positive(epsilon_bits))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (opcode_q != NPU_COMPLEX_NORM &&
                   epsilon_bits != 0)
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (opcode_q == NPU_COMPLEX_MUL_RESCALE &&
                   !qmul_mode)
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (opcode_q == NPU_COMPLEX_REQUANTIZE &&
                   !qrequant_mode)
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (((opcode_q == NPU_COMPLEX_ACT && !qact_mode) ||
                    generic_softmax_mode) &&
                   (!fp32_less_than(
                      input_clip_min_bits, input_clip_max_bits
                    ) ||
                    input_clip_min_bits[30:23] == 8'hff ||
                    input_clip_max_bits[30:23] == 8'hff))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (qact_mode &&
                   (input_clip_min_bits != 0 ||
                    input_clip_max_bits != 0))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (!(opcode_q == NPU_COMPLEX_ACT ||
                     generic_softmax_mode) &&
                   (input_clip_min_bits != 0 ||
                    input_clip_max_bits != 0))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (!generic_softmax_mode &&
                   all_mask_mode != 0)
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (generic_softmax_mode &&
                   ((mask_mode == 1 &&
                     (mask_row_stride < length)) ||
                    (mask_mode == 3 &&
                     (valid_length_stride < 4 ||
                      valid_length_stride[1:0] != 0))))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (!generic_softmax_mode &&
                   mask_mode != 0)
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (opcode_q == NPU_COMPLEX_NORM &&
                   function_mode == 6 && src2_base != 0)
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else
            state_d = ST_CHECK_SLICE;
        end

        ST_CHECK_SLICE: begin
          // Initialize task-local iterators in their own validation stage.
          // Invalid/empty commands never observe these payload registers, so
          // making the load unconditional removes descriptor predicates from
          // the row/address register enable cones.
          row_d = '0;
          col_d = '0;
          src0_row_addr_d = {1'b0, src0_base[19:0]};
          src1_row_addr_d = {1'b0, src1_base[19:0]};
          src2_row_addr_d = {1'b0, src2_base[19:0]};
          dst_row_addr_d = {1'b0, dst_base[19:0]};
          mask_row_addr_d = {1'b0, mask_base[19:0]};
          valid_length_row_addr_d = {1'b0, valid_length_base[19:0]};
          causal_query_position_d = query_position_base;
          stat_dst_addr_d = {1'b0, dst_base[19:0]};
          if (desc_q[16'hac * 8 + 3 +: 5] != 0 ||
                   slice_role > SLICE_OUTPUT_FINAL ||
                   (slice_mode && rows != 1) ||
                   (slice_mode &&
                   !generic_softmax_mode &&
                   opcode_q != NPU_COMPLEX_NORM &&
                    !generic_stat_mode &&
                    opcode_q != NPU_COMPLEX_ARGMAX) ||
                   (slice_mode && generic_softmax_mode &&
                    !qparam_mode) ||
                   (slice_mode && opcode_q == NPU_COMPLEX_NORM &&
                    !(qparam_mode || raw_fp32_norm)) ||
                   ((generic_stat_mode ||
                     opcode_q == NPU_COMPLEX_ARGMAX) &&
                    slice_role > SLICE_REDUCE0_FINAL) ||
                   (opcode_q == NPU_COMPLEX_NORM &&
                    function_mode == 6 &&
                    (slice_role == SLICE_REDUCE1_PARTIAL ||
                     slice_role == SLICE_REDUCE1_FINAL)))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if ((slice_role == SLICE_SINGLE && slice_active_q) ||
                   (slice_mode && slice_active_q &&
                    (slice_opcode_q != opcode_q ||
                     slice_function_q != function_mode ||
                     slice_dtype_tuple_q !=
                       {src0_dtype, src1_dtype, src2_dtype, dst_dtype} ||
                     slice_argmax_fp32_q != internal_fp32_enable ||
                     slice_argmax_tiled_c_q != matrix_tiled_c_input ||
                     slice_qparams_addr_q != qparams_base[19:0] ||
                     slice_role_phase != slice_phase_q)) ||
                   (slice_mode && !slice_active_q &&
                    slice_role_phase != SLICE_PHASE_REDUCE0))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (slice_mode && slice_role_phase == SLICE_PHASE_REDUCE0 &&
                   opcode_q != NPU_COMPLEX_ARGMAX &&
                   ((slice_active_q ? slice_total_count_q : 32'd0) >
                      32'd4096 - length ||
                    (!slice_role_final &&
                     (slice_active_q ? slice_total_count_q : 32'd0) +
                       length >= 32'd4096)))
            begin status_d = NPU_STATUS_BAD_SHAPE; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (slice_mode && slice_role_phase == SLICE_PHASE_REDUCE1 &&
                   (slice_phase_count_q > slice_total_count_q ||
                    length > slice_total_count_q - slice_phase_count_q ||
                    (slice_role_final &&
                     slice_phase_count_q + length != slice_total_count_q) ||
                    (!slice_role_final &&
                     slice_phase_count_q + length >= slice_total_count_q)))
            begin status_d = NPU_STATUS_BAD_SHAPE; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (slice_mode && slice_role_phase == SLICE_PHASE_OUTPUT &&
                   (slice_output_count_q > slice_total_count_q ||
                    length > slice_total_count_q - slice_output_count_q ||
                    (slice_role_final &&
                     slice_output_count_q + length != slice_total_count_q) ||
                    (!slice_role_final &&
                     slice_output_count_q + length >= slice_total_count_q)))
            begin status_d = NPU_STATUS_BAD_SHAPE; fault_addr_d = 48'd0; state_d = ST_DONE; end
          else if (rows == 0 || length == 0) begin
            status_d = NPU_STATUS_SUCCESS;
            state_d = ST_DONE;
          end else begin
            if (opcode_q == NPU_COMPLEX_ROPE) begin
              rope_loading_done_d = 1'b0;
              rope_enqueue_pending_d = 1'b0;
              rope_submitted_d = 32'd0;
              rope_completed_d = 32'd0;
            end
            if (slice_mode && !slice_active_q) begin
              slice_active_d = 1'b1;
              slice_opcode_d = opcode_q;
              slice_function_d = function_mode;
              slice_dtype_tuple_d =
                {src0_dtype, src1_dtype, src2_dtype, dst_dtype};
              slice_argmax_fp32_d = internal_fp32_enable;
              slice_argmax_tiled_c_d = matrix_tiled_c_input;
              slice_qparams_addr_d = qparams_base[19:0];
              slice_phase_d = SLICE_PHASE_REDUCE0;
              slice_total_count_d = 32'd0;
              slice_phase_count_d = 32'd0;
              slice_output_count_d = 32'd0;
              norm_source_cache_valid_d = 1'b0;
            end
            if (qparam_mode) begin
              qparam_index_d = 0;
              qparam_addr_d = {1'b0, qparams_base[19:0]};
              state_d = ST_QPARAM_REQ;
            end else begin
              row_d = 0;
      col_d = 0;
      src0_row_addr_d = {1'b0, src0_base[19:0]};
      src1_row_addr_d = {1'b0, src1_base[19:0]};
      src2_row_addr_d = {1'b0, src2_base[19:0]};
      dst_row_addr_d = {1'b0, dst_base[19:0]};
      mask_row_addr_d = {1'b0, mask_base[19:0]};
      valid_length_row_addr_d = {1'b0, valid_length_base[19:0]};
      causal_query_position_d = query_position_base;
      stat_dst_addr_d = {1'b0, dst_base[19:0]};
      state_d = ST_ROW_INIT;
            end
          end
        end

        ST_QPARAM_REQ:
          if (mem_req_ready_i)
            state_d = ST_QPARAM_RSP;

        ST_QPARAM_RSP:
          if (mem_rsp_valid_i) begin
            if (mem_rsp_status_i != 0)
              begin status_d = memory_status_to_task(mem_rsp_status_i); fault_addr_d = {27'd0, qparam_addr_q}; state_d = ST_DONE; end
            else begin
              qparam_d[qparam_index_q] = mem_rsp_element_i[31:0];
              if (qparam_index_q == 15)
                state_d = ST_QPARAM_CHECK;
              else begin
                qparam_index_d = qparam_index_q + 1'b1;
                qparam_addr_d = qparam_addr_q + 21'd4;
                state_d = ST_QPARAM_REQ;
              end
            end
          end

        ST_QPARAM_CHECK: begin
          // QPARAM validity controls only the next state/status. Iterators
          // are initialized regardless, cutting the wide QPARAM predicate
          // tree away from their D/reset pins.
          row_d = '0;
          col_d = '0;
          src0_row_addr_d = {1'b0, src0_base[19:0]};
          src1_row_addr_d = {1'b0, src1_base[19:0]};
          src2_row_addr_d = {1'b0, src2_base[19:0]};
          dst_row_addr_d = {1'b0, dst_base[19:0]};
          mask_row_addr_d = {1'b0, mask_base[19:0]};
          valid_length_row_addr_d = {1'b0, valid_length_base[19:0]};
          causal_query_position_d = query_position_base;
          stat_dst_addr_d = {1'b0, dst_base[19:0]};
          // Every format error in this state reports the QPARAM record base.
          // Preloading it is harmless on the valid path and removes the
          // large validation predicate from all 48 fault-address data bits.
          status_d = NPU_STATUS_BAD_DESC;
          fault_addr_d = {28'd0, qparams_base[19:0]};
          // Preload the first QACT micro-operation independently of the
          // parameter-validity decision.  On an invalid descriptor this
          // value is unobservable because the command goes directly to
          // ST_DONE; on a cache hit it is overwritten before use.  Keeping
          // the assignment outside the validation tree prevents hundreds
          // of QPARAM bits from feeding math_action_q's control pins.
          if (qact_mode) begin
            math_force_zero_d = 1'b0;
            math_action_d = MA_SRC0_I2F;
          end
          if (qact_mode)
            state_d = ST_QPARAM_CHECK_ACT;
          else if (qnorm_mode)
            state_d = ST_QPARAM_CHECK_NORM;
          else if (qadd_mode)
            state_d = ST_QPARAM_CHECK_ADD;
          else if (qmul_mode) begin
            if (qparam_q[0] != 32'h314c_4d51 ||
                qparam_q[4] < 0 ||
                qparam_q[5] < -31 ||
                qparam_q[8] != 0 || qparam_q[9] != 0 ||
                qparam_q[10] != 0 || qparam_q[11] != 0 ||
                qparam_q[12] != 0 || qparam_q[13] != 0 ||
                qparam_q[14] != 0 || qparam_q[15] != 0)
              begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = {28'd0, qparams_base[19:0]}; state_d = ST_DONE; end
            else if ((src0_dtype == NPU_DTYPE_INT4 ||
                      src0_dtype == NPU_DTYPE_INT8) &&
                     (!fits_shifted_zero_point(qparam_q[1], src0_dtype) ||
                      !fits_shifted_zero_point(qparam_q[2], src0_dtype) ||
                      !fits_signed_dtype(qparam_q[3], src0_dtype) ||
                      qparam_q[5] > 15 ||
                      !fits_signed_dtype(qparam_q[6], src0_dtype) ||
                      !fits_signed_dtype(qparam_q[7], src0_dtype) ||
                      qparam_q[6] > qparam_q[7]))
              begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = {28'd0, qparams_base[19:0]}; state_d = ST_DONE; end
            else if (src0_dtype == NPU_DTYPE_INT16 &&
                     (qparam_q[1] != 0 || qparam_q[2] != 0 ||
                      qparam_q[3] != 0 || qparam_q[5] > 0 ||
                      !fits_signed_dtype(qparam_q[6], src0_dtype) ||
                      !fits_signed_dtype(qparam_q[7], src0_dtype) ||
                      qparam_q[6] > qparam_q[7]))
              begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = {28'd0, qparams_base[19:0]}; state_d = ST_DONE; end
            else
              state_d = ST_ROW_INIT;
          end else if (qrequant_mode) begin
            if (qparam_q[0] != 32'h3151_5251 ||
                qparam_q[2] < 0 ||
                $signed(qparam_q[3]) < -31 ||
                (src0_dtype == NPU_DTYPE_INT8 &&
                 $signed(qparam_q[3]) > 23) ||
                (src0_dtype == NPU_DTYPE_INT16 &&
                 $signed(qparam_q[3]) > 15) ||
                (src0_dtype == NPU_DTYPE_INT32 &&
                 $signed(qparam_q[3]) > 0) ||
                qparam_q[6] != 0 || qparam_q[7] != 0 ||
                qparam_q[8] != 0 || qparam_q[9] != 0 ||
                qparam_q[10] != 0 || qparam_q[11] != 0 ||
                qparam_q[12] != 0 || qparam_q[13] != 0 ||
                qparam_q[14] != 0 || qparam_q[15] != 0)
              begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = {28'd0, qparams_base[19:0]}; state_d = ST_DONE; end
            else if (dst_dtype != NPU_DTYPE_INT32 &&
                     (!fits_signed_dtype(qparam_q[1], dst_dtype) ||
                      !fits_signed_dtype(qparam_q[4], dst_dtype) ||
                      !fits_signed_dtype(qparam_q[5], dst_dtype) ||
                      qparam_q[4] > qparam_q[5]))
              begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = {28'd0, qparams_base[19:0]}; state_d = ST_DONE; end
            else
              state_d = ST_ROW_INIT;
          end else if (qfp32_requant_mode) begin
            if (qparam_q[0] != 32'h3152_4651 ||
                !fp32_finite_positive(qparam_q[1]) ||
                qparam_q[5] != 0 || qparam_q[6] != 0 ||
                qparam_q[7] != 0 || qparam_q[8] != 0 ||
                qparam_q[9] != 0 || qparam_q[10] != 0 ||
                qparam_q[11] != 0 || qparam_q[12] != 0 ||
                qparam_q[13] != 0 || qparam_q[14] != 0 ||
                qparam_q[15] != 0 ||
                !fits_signed_dtype(qparam_q[2], dst_dtype) ||
                !fits_signed_dtype(qparam_q[3], dst_dtype) ||
                !fits_signed_dtype(qparam_q[4], dst_dtype) ||
                $signed(qparam_q[3]) > $signed(qparam_q[4]))
              begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = {28'd0, qparams_base[19:0]}; state_d = ST_DONE; end
            else begin
              math_force_zero_d = 1'b0;
              math_action_d = MA_QFP32_RECIP_SCALE;
              state_d = ST_MATH_REQ;
            end
          end else if (qsoftmax_mode &&
                   (qparam_q[0] != 32'h314d_5351 ||
                    qparam_q[5] != 0 || qparam_q[6] != 0 ||
                    qparam_q[7] != 0 || qparam_q[8] != 0 ||
                    qparam_q[9] != 0 || qparam_q[10] != 0 ||
                    qparam_q[11] != 0 || qparam_q[12] != 0 ||
                    qparam_q[13] != 0 || qparam_q[14] != 0 ||
                    qparam_q[15] != 0 ||
                    !fp32_finite_positive(qparam_q[1]) ||
                    !fp32_finite_positive(qparam_q[2])))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = {28'd0, qparams_base[19:0]}; state_d = ST_DONE; end
          else if (qsoftmax_mode && src0_dtype != NPU_DTYPE_INT32 &&
                   (!fits_signed_dtype(qparam_q[3], src0_dtype) ||
                    !fits_signed_dtype(qparam_q[4], src0_dtype)))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = {28'd0, qparams_base[19:0]}; state_d = ST_DONE; end
          else
            state_d = ST_ROW_INIT;
        end

        ST_QPARAM_CHECK_ACT: begin
          status_d = NPU_STATUS_BAD_DESC;
          fault_addr_d = {28'd0, qparams_base[19:0]};
          if ((qparam_q[0] != QACT_PARAMS_MAGIC &&
               qparam_q[0] != QACT_LUT_PARAMS_MAGIC) ||
              (qparam_q[0] == QACT_LUT_PARAMS_MAGIC &&
               ((function_mode != 3 && function_mode != 26) ||
                src0_dtype != NPU_DTYPE_INT8 ||
                dst_dtype != NPU_DTYPE_INT8 || round_mode != 0)) ||
              (qparam_q[0] == QACT_PARAMS_MAGIC && qparam_q[7] != 0) ||
              (qparam_q[0] == QACT_LUT_PARAMS_MAGIC && qparam_q[7] != 0 &&
               (qparam_q[7][31:20] != 0 || qparam_q[7][2:0] != 0 ||
                qparam_q[7] > 32'h000f_ff00)) ||
              qparam_q[8] != 0 ||
              qparam_q[9] != 0 || qparam_q[10] != 0 ||
              qparam_q[11] != 0 || qparam_q[12] != 0 ||
              qparam_q[13] != 0 || qparam_q[14] != 0 ||
              qparam_q[15] != 0 ||
              !fp32_finite_positive(qparam_q[1]) ||
              !fp32_finite_positive(qparam_q[2]) ||
              qparam_q[5][30:23] == 8'hff ||
              qparam_q[6][30:23] == 8'hff ||
              !fp32_less_than(qparam_q[5], qparam_q[6]))
            state_d = ST_DONE;
          else if (src0_dtype != NPU_DTYPE_INT32 &&
                   (!fits_signed_dtype(qparam_q[3], src0_dtype) ||
                    !fits_signed_dtype(qparam_q[4], src0_dtype)))
            state_d = ST_DONE;
          else
            state_d = ST_QPARAM_ACT_CACHE;
        end

        // Cache comparison is isolated from QACT record validation.  Both
        // paths already have their row/address payload initialized by the
        // dispatch state, so only the microcode launch decision remains.
        ST_QPARAM_ACT_CACHE: begin
          qact_lut_build_active_d = 1'b0;
          if (qact_lut_params &&
              !(qact_lut_cache_valid_q && qact_lut_cache_key_matches)) begin
            qact_lut_build_index_d = 8'd0;
            qact_lut_cache_valid_d = 1'b0;
            phase_d = PH_ELEMENT;
            if (qparam_q[7] != 0) begin
              qact_lut_preload_word_d = 6'd0;
              qact_lut_preload_outstanding_d = 1'b0;
              state_d = ST_QACT_LUT_PRELOAD;
            end else begin
              qact_lut_build_active_d = 1'b1;
              state_d = ST_MATH_REQ;
            end
          end else
            state_d = ST_ROW_INIT;
        end

        ST_QACT_LUT_PRELOAD: begin
          if (mem_req_valid_o && mem_req_ready_i)
            qact_lut_preload_outstanding_d = 1'b1;
          if (mem_rsp_valid_i) begin
            qact_lut_preload_outstanding_d = 1'b0;
            if (mem_rsp_status_i != 0) begin
              status_d = memory_status_to_task(mem_rsp_status_i);
              fault_addr_d = {28'd0, qparam_q[7][19:0]} +
                             {40'd0, qact_lut_preload_word_q, 2'b00};
              state_d = ST_DONE;
            end else if (qact_lut_preload_word_q == 6'd63) begin
              qact_lut_cache_valid_d = 1'b1;
              qact_lut_cache_params_addr_d = qparams_base[19:0];
              for (int index = 0; index < 7; index++)
                qact_lut_cache_key_d[index] = qparam_q[index];
              state_d = ST_ROW_INIT;
            end else begin
              qact_lut_preload_word_d = qact_lut_preload_word_q + 1'b1;
            end
          end
        end

        // QADD has a second, dtype-dependent group of range checks.  Isolate
        // it from the QPARAM format dispatcher so one QADD payload bit cannot
        // traverse every other format's selection/status mux in the same
        // cycle.
        ST_QPARAM_CHECK_ADD: begin
          status_d = NPU_STATUS_BAD_DESC;
          fault_addr_d = {28'd0, qparams_base[19:0]};
          if (qparam_q[0] != 32'h3144_4151 ||
              qparam_q[13] != 0 || qparam_q[14] != 0 ||
              qparam_q[15] != 0 ||
              qparam_q[4] < 0 || qparam_q[5] < 0 ||
              qparam_q[6] < 0 ||
              qparam_q[7] < -31 || qparam_q[7] > 0 ||
              qparam_q[8] < -31 || qparam_q[8] > 0 ||
              qparam_q[9] < -31 || qparam_q[9] > 0 ||
              (qparam_q[7] == 0 &&
               qparam_q[4] > 32'sh4000_0000) ||
              (qparam_q[8] == 0 &&
               qparam_q[5] > 32'sh4000_0000))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = {28'd0, qparams_base[19:0]}; state_d = ST_DONE; end
          else if (src0_dtype != NPU_DTYPE_INT32 &&
                   (!fits_shifted_zero_point(qparam_q[1], src0_dtype) ||
                    !fits_shifted_zero_point(qparam_q[2], src0_dtype) ||
                    !fits_signed_dtype(qparam_q[3], src0_dtype) ||
                    qparam_q[10] !=
                      (src0_dtype == NPU_DTYPE_INT16 ? 15 : 20) ||
                    !fits_signed_dtype(qparam_q[11], src0_dtype) ||
                    !fits_signed_dtype(qparam_q[12], src0_dtype) ||
                    qparam_q[11] > qparam_q[12]))
            begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = {28'd0, qparams_base[19:0]}; state_d = ST_DONE; end
          else
            state_d = ST_ROW_INIT;
        end

        // NORM has the only QPARAM checks controlled by function_mode.
        // Keeping them in a dedicated cycle prevents the function decoder
        // from crossing the validators for every other quantized operation.
        ST_QPARAM_CHECK_NORM: begin
          status_d = NPU_STATUS_BAD_DESC;
          fault_addr_d = {28'd0, qparams_base[19:0]};
          if (qparam_q[0] != 32'h314d_4e51 ||
              qparam_q[10] != 0 || qparam_q[11] != 0 ||
              qparam_q[12] != 0 || qparam_q[13] != 0 ||
              qparam_q[14] != 0 || qparam_q[15] != 0 ||
              !fp32_finite_positive(qparam_q[1]) ||
              !fp32_finite_positive(qparam_q[2]) ||
              !fp32_finite_positive(qparam_q[4]) ||
              !fp32_finite_positive(qparam_q[5]) ||
              (layer_norm_mode &&
               !fp32_finite_positive(qparam_q[3])) ||
              (function_mode == 6 &&
               (qparam_q[3] != 0 || qparam_q[8] != 0)))
            state_d = ST_DONE;
          else if (src0_dtype != NPU_DTYPE_INT32 &&
                   (!fits_signed_dtype(qparam_q[6], src0_dtype) ||
                    !fits_signed_dtype(qparam_q[7], src0_dtype) ||
                    !fits_signed_dtype(qparam_q[9], src0_dtype) ||
                    (layer_norm_mode &&
                     !fits_signed_dtype(qparam_q[8], src0_dtype))))
            state_d = ST_DONE;
          else
            state_d = ST_ROW_INIT;
        end

        ST_ROW_INIT: begin
          col_d = 0;
          current_valid_length_addr_d =
            valid_length_row_addr_q;
          fp_src0_d = 32'd0;
          fp_src1_d = 32'd0;
          fp_src2_d = 32'd0;
          fp_tmp0_d = 32'd0;
          fp_tmp1_d = 32'd0;
          fp_tmp2_d = 32'd0;
          if (!slice_mode) begin
            valid_seen_d = 1'b0;
            stat_sum_d = 64'sd0;
            stat_sumsq_d = 64'sd0;
            stat_max_d = -64'sh3fff_ffff_ffff_ffff;
            stat_argmax_index_d = 32'd0;
            stat_sumsq_overflow_d = 1'b0;
            fp_row_sum_d = 32'd0;
            fp_row_sumsq_d = 32'd0;
            fp_lane_sum_d[0] = 32'd0;
            fp_lane_sum_d[1] = 32'd0;
            fp_lane_sum_d[2] = 32'd0;
            fp_lane_sum_d[3] = 32'd0;
            fp_row_max_d = 32'hff80_0000;
            fp_row_mean_d = 32'd0;
            fp_row_invstd_d = 32'd0;
            fp_row_inverse_d = 32'd0;
            fp_active_inverse_d = 32'd0;
            if (generic_softmax_mode)
              phase_d = PH_SOFT_MAX;
            else if (opcode_q == NPU_COMPLEX_NORM)
              phase_d = PH_NORM_ACC;
            else if (generic_stat_mode ||
                     opcode_q == NPU_COMPLEX_ARGMAX)
              phase_d = PH_STAT_ACC;
            else
              phase_d = PH_ELEMENT;
          end else if (slice_role_phase == SLICE_PHASE_REDUCE0) begin
            if (slice_total_count_q == 0) begin
              valid_seen_d = 1'b0;
              stat_sum_d = 64'sd0;
              stat_sumsq_d = 64'sd0;
              stat_max_d = -64'sh3fff_ffff_ffff_ffff;
              stat_argmax_index_d = 32'd0;
              stat_sumsq_overflow_d = 1'b0;
              fp_row_sum_d = 32'd0;
              fp_row_sumsq_d = 32'd0;
              fp_lane_sum_d[0] = 32'd0;
              fp_lane_sum_d[1] = 32'd0;
              fp_lane_sum_d[2] = 32'd0;
              fp_lane_sum_d[3] = 32'd0;
              fp_row_max_d = 32'hff80_0000;
              fp_row_mean_d = 32'd0;
              fp_row_invstd_d = 32'd0;
              fp_row_inverse_d = 32'd0;
              fp_active_inverse_d = 32'd0;
            end
            if (generic_softmax_mode)
              phase_d = PH_SOFT_MAX;
            else if (opcode_q == NPU_COMPLEX_NORM)
              phase_d = PH_NORM_ACC;
            else
              phase_d = PH_STAT_ACC;
          end else if (slice_role_phase == SLICE_PHASE_REDUCE1) begin
            if (slice_phase_count_q == 0) begin
              fp_lane_sum_d[0] = 32'd0;
              fp_lane_sum_d[1] = 32'd0;
              fp_lane_sum_d[2] = 32'd0;
              fp_lane_sum_d[3] = 32'd0;
            end
            phase_d = generic_softmax_mode ?
                      PH_SOFT_SUM : PH_NORM_VAR;
          end else begin
            phase_d = generic_softmax_mode ?
                      PH_SOFT_OUT : PH_NORM_OUT;
          end

          if (generic_softmax_mode &&
              mask_mode == 3) begin
            state_d = ST_VLEN_CHECK;
          end else begin
            row_key_length_d = length;
            state_d = ST_ELEMENT_BEGIN;
          end
        end

        ST_VLEN_CHECK:
          if (current_valid_length_addr_q[20])
            begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, current_valid_length_addr_q}; state_d = ST_DONE; end
          else if (crosses_beat(current_valid_length_addr_q[2:0],
                           NPU_DTYPE_INT32))
            begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, current_valid_length_addr_q}; state_d = ST_DONE; end
          else
            state_d = ST_VLEN_REQ;

        ST_VLEN_REQ:
          if (mem_req_ready_i)
            state_d = ST_VLEN_RSP;

        ST_VLEN_RSP:
          if (mem_rsp_valid_i) begin
            if (mem_rsp_status_i != 0)
              begin status_d = memory_status_to_task(mem_rsp_status_i); fault_addr_d = {27'd0, current_valid_length_addr_q}; state_d = ST_DONE; end
            else begin
              valid_length_value = mem_rsp_element_i;
              row_key_length_d = valid_length_value[31:0];
              if (valid_length_value < 0 ||
                  valid_length_value > {32'd0, length})
                begin status_d = NPU_STATUS_BAD_SHAPE; fault_addr_d = {27'd0, current_valid_length_addr_q}; state_d = ST_DONE; end
              else
                state_d = ST_ELEMENT_BEGIN;
            end
          end

        ST_ELEMENT_BEGIN: begin
          if (opcode_q == NPU_COMPLEX_ROPE) begin
            src0_addr_d = rope_src0_first_addr;
            src1_addr_d = rope_cos_addr;
            current_dst_addr_d = rope_dst_first_addr;
            rope_read_step_d = 2'd0;
            rope_write_second_d = 1'b0;
          end else begin
            src0_addr_d = src0_addr;
            src1_addr_d = src1_addr;
            current_dst_addr_d = current_dst_addr;
          end
          src2_addr_d = src2_addr;
          mask_addr_d = mask_addr;
          derived_mask_valid_d = derived_mask_valid;
          state_d = ST_ADDR_PREP;
        end

        ST_ADDR_PREP: begin
          if (generic_softmax_mode &&
              mask_mode == 1) begin
            if (mask_addr_q[20])
              begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, mask_addr_q}; state_d = ST_DONE; end
            else
              state_d = ST_MASK_REQ;
          end
          else begin
            current_valid = derived_mask_valid_q;
            if (!current_valid) begin
              if (phase_q == PH_SOFT_OUT) begin
                result_d = 64'sd0;
                state_d = ST_WRITE_REQ;
              end else
                state_d = ST_ADVANCE;
            end else if (src0_addr_q[20])
              begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, src0_addr_q}; state_d = ST_DONE; end
            else if (crosses_beat(src0_addr_q[2:0], src0_dtype))
              begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, src0_addr_q}; state_d = ST_DONE; end
            else if (norm_source_cache_mode)
              // The reduction slices already captured this source element.
              // Keep the output phase's gamma read and bypass only source0.
              state_d = ST_SRC1_REQ;
            else
              state_d = ST_SRC0_REQ;
          end
        end

        ST_MASK_REQ:
          if (mem_req_ready_i)
            state_d = ST_MASK_RSP;

        ST_MASK_RSP:
          if (mem_rsp_valid_i) begin
            if (mem_rsp_status_i != 0)
              begin status_d = memory_status_to_task(mem_rsp_status_i); fault_addr_d = {27'd0, mask_addr_q}; state_d = ST_DONE; end
            else begin
              if (!mem_rsp_mask_nonzero_i) begin
                if (phase_q == PH_SOFT_OUT) begin
                  result_d = 64'sd0;
                  state_d = ST_WRITE_REQ;
                end else
                  state_d = ST_ADVANCE;
              end else if (src0_addr_q[20])
                begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, src0_addr_q}; state_d = ST_DONE; end
              else if (crosses_beat(src0_addr_q[2:0], src0_dtype))
                begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, src0_addr_q}; state_d = ST_DONE; end
              else
                state_d = ST_SRC0_REQ;
            end
          end

        ST_SRC0_REQ, ST_SRC0_RSP:
          if (state_q == ST_SRC0_REQ && !mem_req_ready_i) begin
            state_d = ST_SRC0_REQ;
          end else if (state_q == ST_SRC0_REQ && !mem_rsp_valid_i) begin
            state_d = ST_SRC0_RSP;
          end else if (mem_rsp_valid_i) begin
            if (mem_rsp_status_i != 0)
              begin status_d = memory_status_to_task(mem_rsp_status_i); fault_addr_d = {27'd0, src0_addr_q}; state_d = ST_DONE; end
            else begin
              if (opcode_q == NPU_COMPLEX_ROPE) begin
                state_d = ST_ROPE_CAPTURE;
              end else if (opcode_q == NPU_COMPLEX_ADD_RESCALE ||
                  opcode_q == NPU_COMPLEX_MUL_RESCALE ||
                  phase_q == PH_NORM_OUT) begin
                if (src1_addr_q[20])
                  begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, src1_addr_q}; state_d = ST_DONE; end
                else if (crosses_beat(src1_addr_q[2:0],
                                      src1_dtype))
                  begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, src1_addr_q}; state_d = ST_DONE; end
                else
                  state_d = ST_SRC1_REQ;
              end else if (phase_q == PH_STAT_ACC &&
                           function_mode == 9) begin
                qleft_d = stat_square_operand;
                qright_d = stat_square_operand;
                state_d = ST_STAT_SQUARE;
              end else
                state_d = ST_COMPUTE;
            end
          end

        ST_SRC1_REQ, ST_SRC1_RSP:
          if (state_q == ST_SRC1_REQ && !mem_req_ready_i) begin
            state_d = ST_SRC1_REQ;
          end else if (state_q == ST_SRC1_REQ && !mem_rsp_valid_i) begin
            state_d = ST_SRC1_RSP;
          end else if (mem_rsp_valid_i) begin
            if (mem_rsp_status_i != 0)
              begin status_d = memory_status_to_task(mem_rsp_status_i); fault_addr_d = {27'd0, src1_addr_q}; state_d = ST_DONE; end
            else begin
              if (opcode_q == NPU_COMPLEX_ROPE) begin
                state_d = ST_ROPE_CAPTURE;
              end else if (phase_q == PH_NORM_OUT && layer_norm_mode) begin
                if (src2_addr_q[20])
                  begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, src2_addr_q}; state_d = ST_DONE; end
                else if (crosses_beat(src2_addr_q[2:0],
                                      src2_dtype))
                  begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, src2_addr_q}; state_d = ST_DONE; end
                else
                  state_d = ST_SRC2_REQ;
              end else
                state_d = ST_COMPUTE;
            end
          end

        ST_SRC2_REQ, ST_SRC2_RSP:
          if (state_q == ST_SRC2_REQ && !mem_req_ready_i) begin
            state_d = ST_SRC2_REQ;
          end else if (state_q == ST_SRC2_REQ && !mem_rsp_valid_i) begin
            state_d = ST_SRC2_RSP;
          end else if (mem_rsp_valid_i) begin
            if (mem_rsp_status_i != 0)
              begin status_d = memory_status_to_task(mem_rsp_status_i); fault_addr_d = {27'd0, src2_addr_q}; state_d = ST_DONE; end
            else begin
              state_d = ST_COMPUTE;
            end
          end

        ST_ROPE_CAPTURE: begin
          unique case (rope_read_step_q)
            2'd0: begin
              rope_x0_d = src0_value_q;
              src0_addr_d = rope_src0_second_addr;
              rope_read_step_d = 2'd1;
              if (rope_src0_second_addr[20] ||
                  crosses_beat(rope_src0_second_addr[2:0],
                               NPU_DTYPE_INT16)) begin
                status_d = NPU_STATUS_ADDR_FAULT;
                fault_addr_d = {27'd0, rope_src0_second_addr};
                state_d = ST_DONE;
              end else
                state_d = ST_SRC0_REQ;
            end
            2'd1: begin
              rope_x1_d = src0_value_q;
              src1_addr_d = rope_cos_addr;
              rope_read_step_d = 2'd2;
              if (rope_cos_addr[20] ||
                  crosses_beat(rope_cos_addr[2:0], NPU_DTYPE_INT16)) begin
                status_d = NPU_STATUS_ADDR_FAULT;
                fault_addr_d = {27'd0, rope_cos_addr};
                state_d = ST_DONE;
              end else
                state_d = ST_SRC1_REQ;
            end
            2'd2: begin
              rope_cos_d = src1_value_q;
              src1_addr_d = rope_sin_addr;
              rope_read_step_d = 2'd3;
              if (rope_sin_addr[20] ||
                  crosses_beat(rope_sin_addr[2:0], NPU_DTYPE_INT16)) begin
                status_d = NPU_STATUS_ADDR_FAULT;
                fault_addr_d = {27'd0, rope_sin_addr};
                state_d = ST_DONE;
              end else
                state_d = ST_SRC1_REQ;
            end
            default: begin
              rope_sin_d = src1_value_q;
              if (rope_dst_first_addr[20] || rope_dst_second_addr[20]) begin
                status_d = NPU_STATUS_ADDR_FAULT;
                fault_addr_d = rope_dst_first_addr[20]
                  ? {27'd0, rope_dst_first_addr}
                  : {27'd0, rope_dst_second_addr};
                state_d = ST_DONE;
              end else
                state_d = ST_ROPE_ENQUEUE;
            end
          endcase
        end

        ST_ROPE_ENQUEUE: begin
          if (rope_req_ready_i) begin
            rope_enqueue_pending_d = 1'b0;
            rope_submitted_d = rope_submitted_q + 1'b1;
            if (col_q + 1'b1 < rope_half[8:0]) begin
              col_d = col_q + 1'b1;
              state_d = ST_ELEMENT_BEGIN;
            end else if (row_q + 1'b1 < rows[5:0]) begin
              row_d = row_q + 1'b1;
              col_d = '0;
              src0_row_addr_d =
                src0_row_addr_q + {1'b0, src0_row_stride};
              src1_row_addr_d =
                src1_row_addr_q + {1'b0, src1_row_stride};
              dst_row_addr_d =
                dst_row_addr_q + {1'b0, dst_row_stride};
              state_d = ST_ELEMENT_BEGIN;
            end else begin
              rope_loading_done_d = 1'b1;
              state_d = ST_ROPE_RESULT;
            end
          end else if (rope_rsp_valid_i) begin
            // The two elastic compute stages are full. Drain one completed
            // pair, then retry this already-captured operand tuple.
            rope_enqueue_pending_d = 1'b1;
            state_d = ST_ROPE_RESULT;
          end
        end

        ST_ROPE_RESULT: begin
          if (rope_rsp_valid_i) begin
            result_d = {{48{rope_y0_i[15]}}, rope_y0_i};
            rope_output1_d = {{16{rope_y1_i[15]}}, rope_y1_i};
            current_dst_addr_d = {1'b0, rope_rsp_dst0_addr_i};
            rope_output1_addr_d = rope_rsp_dst1_addr_i;
            rope_write_second_d = 1'b0;
            state_d = ST_WRITE_REQ;
          end else if (!rope_loading_done_q && !rope_enqueue_pending_q) begin
            state_d = ST_ELEMENT_BEGIN;
          end
        end

        ST_COMPUTE: begin
          if (qact_lut_lookup_active) begin
            result_d = {{56{qact_lut_scalar_value[7]}},
                        qact_lut_scalar_value};
            state_d = ST_WRITE_REQ;
          end else if (qfp32_requant_mode) begin
            fp_tmp0_d = src0_value_q[31:0];
            math_force_zero_d = src0_value_q[30:0] == 31'd0;
            math_action_d = MA_F2I;
            state_d = ST_MATH_REQ;
          end else if (qadd_mode || qmul_mode || qrequant_mode) begin
            qvalue0_d = $signed(src0_value_q[31:0]) +
              (qrequant_mode ? 32'sd0 : qparam_q[1]);
            qvalue1_d = $signed(src1_value_q[31:0]) + qparam_q[2];
            qstep_d = qadd_mode ? 2'd0 : 2'd3;
            qraw_d = qmul_mode;
            qoffset_d = qparam_q[qrequant_mode ? 1 : 3];
            qmin_d = qparam_q[qadd_mode ? 11 : (qmul_mode ? 6 : 4)];
            qmax_d = qparam_q[qadd_mode ? 12 : (qmul_mode ? 7 : 5)];
            if (qmul_mode) begin
              qleft_d = $signed(src0_value_q[31:0]) + qparam_q[1];
              qright_d = $signed(src1_value_q[31:0]) + qparam_q[2];
            end
            state_d = ST_QPREP;
          end else if (phase_q == PH_STAT_ACC) begin
            if (function_mode == 9) begin
              qleft_d = stat_square_operand;
              qright_d = stat_square_operand;
              state_d = ST_STAT_SQUARE;
            end else begin
              if (function_mode == 7)
                next_stat = stat_sum_q + src0_stat_value;
              else if (function_mode == 20 && internal_fp32_enable)
                next_stat = stat_max_q;
              else
                next_stat =
                  ((!slice_mode && col_q == 0) ||
                   (slice_mode && slice_total_count_q == 0 && col_q == 0) ||
                   src0_stat_value > stat_max_q) ?
                  src0_stat_value : stat_max_q;
              if (function_mode == 7)
                stat_sum_d = next_stat;
              else begin
                if (function_mode == 20 && internal_fp32_enable) begin
                  if (fp32_is_nan(src0_value_q[31:0]) ||
                      fp32_is_inf(src0_value_q[31:0])) begin
                    status_d = NPU_STATUS_NUMERIC_EXCEPTION;
                    fault_addr_d = {27'd0, src0_addr_q};
                    state_d = ST_DONE;
                  end else if ((!slice_mode && col_q == 0) ||
                               (slice_mode &&
                                slice_total_count_q == 0 && col_q == 0) ||
                               fp32_less_than(
                                 fp_row_max_q, src0_value_q[31:0])) begin
                    fp_row_max_d = src0_value_q[31:0];
                    stat_argmax_index_d =
                      (slice_mode ? slice_total_count_q : 32'd0) +
                      {23'd0, col_q};
                  end
                end else
                  stat_max_d = next_stat;
                if (function_mode == 20 &&
                    !internal_fp32_enable &&
                    ((!slice_mode && col_q == 0) ||
                     (slice_mode && slice_total_count_q == 0 && col_q == 0) ||
                     src0_stat_value > stat_max_q))
                  stat_argmax_index_d =
                    (slice_mode ? slice_total_count_q : 32'd0) +
                    {23'd0, col_q};
              end

              if (state_d != ST_DONE && col_q + 1 == active_columns) begin
                if (slice_mode)
                  slice_total_count_d =
                    slice_total_count_q + {23'd0, active_columns};
                if (slice_mode && !slice_role_final) begin
                  status_d = NPU_STATUS_SUCCESS;
                  state_d = ST_DONE;
                end else
                  state_d = ST_STAT_FINISH;
              end else
                state_d = ST_ADVANCE;
            end
          end else if (raw_fp32_norm) begin
            /* Values arrive as binary32 payloads, so bypass the I2F stage.
             * The following reduction/rsqrt/FMA actions are unchanged and
             * still use the shared math pipeline. */
            fp_src0_d = src0_value_q[31:0];
            if (phase_q == PH_NORM_OUT) begin
              fp_src1_d = src1_value_q[31:0];
              if (layer_norm_mode)
                fp_src2_d = src2_value_q[31:0];
            end
            if (phase_q == PH_NORM_ACC) begin
              if (layer_norm_mode && stats_mode == 1)
                begin math_action_d = MA_WELFORD_DELTA; state_d = ST_MATH_REQ; end
              else if (function_mode == 6)
                begin math_action_d = MA_NORM_SQUARE; state_d = ST_MATH_REQ; end
              else
                begin math_action_d = MA_LANE_ADD; state_d = ST_MATH_REQ; end
            end else if (phase_q == PH_NORM_VAR)
              begin math_action_d = MA_NORM_CENTER; state_d = ST_MATH_REQ; end
            else if (layer_norm_mode)
              begin math_action_d = MA_NORM_CENTER; state_d = ST_MATH_REQ; end
            else
              begin math_action_d = MA_NORM_BASE; state_d = ST_MATH_REQ; end
          end else begin
            begin math_action_d = MA_SRC0_I2F; state_d = ST_MATH_REQ; end
          end
        end

        ST_STAT_FINISH: begin
          next_stat = function_mode == 7 ? stat_sum_q :
              function_mode == 9 ? stat_sumsq_q : stat_max_q;
          output_overflow = function_mode == 20 ? 1'b0 :
              function_mode == 9 ? stat_sumsq_overflow_q :
              next_stat < dtype_min(NPU_DTYPE_INT32) ||
              next_stat > dtype_max(NPU_DTYPE_INT32);
          if (output_overflow &&
              (function_mode == 9
                 ? stat_square_overflow_mode_q : overflow_mode) == 1)
            begin status_d = NPU_STATUS_NUMERIC_EXCEPTION; fault_addr_d = {27'd0, stat_dst_addr_q}; state_d = ST_DONE; end
          else begin
            if (function_mode == 20)
              result_d = {32'd0, stat_argmax_index_q};
            else if (function_mode == 9 && output_overflow &&
                     stat_square_overflow_mode_q != 2)
              result_d = dtype_max(NPU_DTYPE_INT32);
            else
              result_d = (function_mode == 9
                  ? stat_square_overflow_mode_q : overflow_mode) == 2 ?
                wrap_to_dtype(next_stat[31:0], NPU_DTYPE_INT32) :
                clip_to_dtype(next_stat, NPU_DTYPE_INT32);
            phase_d = PH_STAT_OUT;
            current_dst_addr_d = stat_dst_addr_q;
            if (crosses_beat(stat_dst_addr_q[2:0], NPU_DTYPE_INT32))
              begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, stat_dst_addr_q}; state_d = ST_DONE; end
            else
              state_d = ST_WRITE_REQ;
          end
        end

        ST_QPREP: begin
          if (qraw_q) begin
            qvalue0_d = qfull_product[31:0];
            qraw_d = 1'b0;
          end else if (qadd_mode) begin
            qinput = qstep_q == 0 ? qvalue0_q :
                     qstep_q == 1 ? qvalue1_q : qvalue0_q + qvalue1_q;
            qleft_d = qstep_q == 2 ? qinput :
                       qinput <<< qparam_q[10][4:0];
            qright_d = qparam_q[4 + {30'd0, qstep_q}];
            qexponent_d = 5'(-qparam_q[7 + {30'd0, qstep_q}]);
          end else begin
            qshift = qparam_q[qrequant_mode ? 3 : 5];
            qleft_d = qshift > 0 ? qvalue0_q <<< qshift[4:0] : qvalue0_q;
            qright_d = qparam_q[qrequant_mode ? 2 : 4];
            qexponent_d = qshift > 0 ? 5'd0 : 5'(-qshift);
          end
          state_d = qraw_q ? ST_QPREP : ST_QMULT;
          if (!qadd_mode && ((qraw_q && (qvalue0_q == 0 || qvalue1_q == 0)) ||
              (!qraw_q && (qvalue0_q == 0 || qparam_q[qrequant_mode ? 2 : 4] == 0)))) begin
            qoutput_d = {qoffset_q[31], qoffset_q};
            state_d = ST_QCLAMP;
          end
        end

        ST_QMULT: begin
          // SRDHM equals the high product plus its rounding bit, including
          // negative halfway values. The sole saturating case is MIN * MIN.
          // Keep the long multiply cone separate from the 32-bit rounding
          // carry and the following variable shift.
          qhigh_d = qleft_q == 32'sh8000_0000 && qright_q == 32'sh8000_0000
              ? 32'sh7fff_ffff : $signed(qfull_product[62:31]);
          qhigh_increment_d = !(qleft_q == 32'sh8000_0000 && qright_q == 32'sh8000_0000)
              && qfull_product[30];
          state_d = ST_QHIGH_INCREMENT;
        end

        ST_QHIGH_INCREMENT: begin
          qhigh_d = qhigh_q + {31'd0, qhigh_increment_q};
          qhigh_increment_d = 1'b0;
          state_d = ST_QROUND;
        end

        ST_QROUND: begin
          if (qadd_mode && qstep_q < 2) begin
            if (qstep_q == 0) qvalue0_d = qrounded;
            else qvalue1_d = qrounded;
            qstep_d = qstep_q + 1'b1;
            state_d = ST_QPREP;
          end else begin
            qoutput_d = $signed({qrounded[31], qrounded}) +
                        $signed({qoffset_q[31], qoffset_q});
            state_d = ST_QCLAMP;
          end
        end

        ST_QCLAMP: begin
          if (qoutput_q < $signed({qmin_q[31], qmin_q}))
            result_d = {{32{qmin_q[31]}}, qmin_q};
          else if (qoutput_q > $signed({qmax_q[31], qmax_q}))
            result_d = {{32{qmax_q[31]}}, qmax_q};
          else
            result_d = {{31{qoutput_q[32]}}, qoutput_q};
          state_d = ST_WRITE_REQ;
        end

        ST_STAT_SQUARE: begin
          // A signed INT32 square is nonnegative and fits in 63 bits,
          // including INT32_MIN squared (2^62).
          stat_square_d = {1'b0, qfull_product};
          stat_square_last_d = col_q + 1 == active_columns;
          stat_square_overflow_mode_d = overflow_mode;
          state_d = ST_STAT_ACCUM;
        end

        ST_STAT_ACCUM: begin
          next_stat = stat_sumsq_q + stat_square_q;
          stat_sumsq_d = next_stat;
          output_overflow =
            stat_sumsq_overflow_q || |next_stat[63:31];
          stat_sumsq_overflow_d = output_overflow;
          if (stat_square_last_q) begin
            if (slice_mode)
              slice_total_count_d =
                slice_total_count_q + {23'd0, active_columns};
            if (slice_mode && !slice_role_final) begin
              status_d = NPU_STATUS_SUCCESS;
              state_d = ST_DONE;
            end else
              state_d = ST_STAT_FINISH;
          end else
            state_d = ST_ADVANCE;
        end

        ST_MATH_REQ:
          if (math_req_ready)
            state_d = ST_MATH_RSP;

        ST_MATH_RSP:
          if (math_rsp_valid) begin
            case (math_action_q)
              MA_SRC0_I2F: begin
                fp_src0_d = math_rsp_result;
                case (phase_q)
                  PH_ELEMENT: begin
                    if (opcode_q == NPU_COMPLEX_ACT) begin
                      activation_value = math_rsp_result;
                      if (fp32_less_than(
                            activation_value, input_clip_min_bits
                          ))
                        activation_value = input_clip_min_bits;
                      else if (fp32_less_than(
                                 input_clip_max_bits, activation_value
                               ))
                        activation_value = input_clip_max_bits;
                      begin math_action_d = MA_ACT_VALUE; state_d = ST_MATH_REQ; end
                    end else begin
                      begin math_action_d = MA_SRC1_I2F; state_d = ST_MATH_REQ; end
                    end
                  end

                  PH_SOFT_MAX: begin
                    if (!valid_seen_q ||
                        fp32_less_than(fp_row_max_q, math_rsp_result))
                      fp_row_max_d = math_rsp_result;
                    valid_seen_d = 1'b1;
                    state_d = ST_ADVANCE;
                  end

                  PH_SOFT_SUM,
                  PH_SOFT_OUT:
                    begin math_action_d = MA_SOFT_DIFF; state_d = ST_MATH_REQ; end

                  PH_NORM_ACC: begin
                    if (layer_norm_mode && stats_mode == 1)
                      begin math_action_d = MA_WELFORD_DELTA; state_d = ST_MATH_REQ; end
                    else if (function_mode == 6)
                      begin math_action_d = MA_NORM_SQUARE; state_d = ST_MATH_REQ; end
                    else
                      begin math_action_d = MA_LANE_ADD; state_d = ST_MATH_REQ; end
                  end

                  PH_NORM_VAR:
                    begin math_action_d = MA_NORM_CENTER; state_d = ST_MATH_REQ; end

                  PH_NORM_OUT:
                    begin math_action_d = MA_SRC1_I2F; state_d = ST_MATH_REQ; end

                  default:
                    begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = {27'd0, current_dst_addr_q}; state_d = ST_DONE; end
                endcase
              end

              MA_SRC1_I2F: begin
                fp_src1_d = math_rsp_result;
                if (phase_q == PH_ELEMENT)
                  begin math_action_d = MA_ADD_VALUE; state_d = ST_MATH_REQ; end
                else if (layer_norm_mode)
                  begin math_action_d = MA_SRC2_I2F; state_d = ST_MATH_REQ; end
                else
                  begin math_action_d = MA_NORM_BASE; state_d = ST_MATH_REQ; end
              end

              MA_SRC2_I2F: begin
                fp_src2_d = math_rsp_result;
                begin math_action_d = MA_NORM_CENTER; state_d = ST_MATH_REQ; end
              end

              MA_ACT_VALUE,
              MA_ADD_VALUE,
              MA_SOFT_VALUE:
                begin math_force_zero_d = (math_rsp_result) == 0; math_action_d = MA_F2I; state_d = ST_MATH_REQ; end

              MA_NORM_VALUE:
                if (raw_fp32_norm) begin
                  result_d = {32'd0, math_rsp_result};
                  state_d = ST_WRITE_REQ;
                end else begin
                  math_force_zero_d = (math_rsp_result) == 0;
                  math_action_d = MA_F2I;
                  state_d = ST_MATH_REQ;
                end

              MA_SOFT_DIFF: begin
                softmax_difference = math_rsp_result;
                if (fp32_less_than(
                      softmax_difference, input_clip_min_bits
                    ))
                  softmax_difference = input_clip_min_bits;
                else if (fp32_less_than(
                           32'd0, softmax_difference
                         ))
                  softmax_difference = 32'd0;
                begin math_action_d = MA_SOFT_EXP; state_d = ST_MATH_REQ; end
              end

              MA_SOFT_EXP: begin
                if (phase_q == PH_SOFT_SUM)
                  begin math_action_d = MA_LANE_ADD; state_d = ST_MATH_REQ; end
                else if (fp32_is_zero(fp_row_sum_q))
                  begin math_force_zero_d = (32'd0) == 0; math_action_d = MA_F2I; state_d = ST_MATH_REQ; end
                else
                  begin math_action_d = MA_SOFT_VALUE; state_d = ST_MATH_REQ; end
              end

              MA_LANE_ADD: begin
                case (slice_lane_index)
                  2'd0: fp_lane_sum_d[0] = math_rsp_result;
                  2'd1: fp_lane_sum_d[1] = math_rsp_result;
                  2'd2: fp_lane_sum_d[2] = math_rsp_result;
                  default: fp_lane_sum_d[3] = math_rsp_result;
                endcase
                state_d = ST_ADVANCE;
              end

              MA_NORM_SQUARE:
                begin math_action_d = MA_LANE_ADD; state_d = ST_MATH_REQ; end

              MA_NORM_CENTER: begin
                if (phase_q == PH_NORM_VAR) begin
                  fp_tmp0_d = math_rsp_result;
                  begin math_action_d = MA_NORM_SQUARE; state_d = ST_MATH_REQ; end
                end else
                  begin math_action_d = MA_NORM_BASE; state_d = ST_MATH_REQ; end
              end

              MA_NORM_BASE:
                begin math_action_d = MA_NORM_SCALED; state_d = ST_MATH_REQ; end

              MA_NORM_SCALED:
                begin math_action_d = MA_NORM_VALUE; state_d = ST_MATH_REQ; end

              MA_WELFORD_DELTA: begin
                fp_tmp0_d = math_rsp_result;
                begin math_action_d = MA_WELFORD_COUNT_FP; state_d = ST_MATH_REQ; end
              end

              MA_WELFORD_COUNT_FP:
                begin math_action_d = MA_WELFORD_COUNT_INV; state_d = ST_MATH_REQ; end

              MA_WELFORD_COUNT_INV:
                begin math_action_d = MA_WELFORD_MEAN_STEP; state_d = ST_MATH_REQ; end

              MA_WELFORD_MEAN_STEP:
                begin math_action_d = MA_WELFORD_MEAN_NEW; state_d = ST_MATH_REQ; end

              MA_WELFORD_MEAN_NEW: begin
                fp_tmp1_d = math_rsp_result;
                begin math_action_d = MA_WELFORD_X_DIFF; state_d = ST_MATH_REQ; end
              end

              MA_WELFORD_X_DIFF:
                begin math_action_d = MA_WELFORD_M2_TERM; state_d = ST_MATH_REQ; end

              MA_WELFORD_M2_TERM:
                begin math_action_d = MA_WELFORD_DONE; state_d = ST_MATH_REQ; end

              MA_WELFORD_DONE: begin
                fp_row_mean_d = fp_tmp1_q;
                fp_row_sumsq_d = math_rsp_result;
                state_d = ST_ADVANCE;
              end

              MA_TOTAL_01: begin
                fp_tmp0_d = math_rsp_result;
                begin math_action_d = MA_TOTAL_23; state_d = ST_MATH_REQ; end
              end

              MA_TOTAL_23: begin
                fp_tmp1_d = math_rsp_result;
                begin math_action_d = MA_TOTAL_FINAL; state_d = ST_MATH_REQ; end
              end

              MA_TOTAL_FINAL: begin
                fp_tmp2_d = math_rsp_result;
                if (phase_q == PH_SOFT_SUM) begin
                  fp_row_sum_d = math_rsp_result;
                  begin math_action_d = MA_COUNT_INV; state_d = ST_MATH_REQ; end
                end else if (phase_q == PH_NORM_VAR)
                  begin math_action_d = MA_VARIANCE; state_d = ST_MATH_REQ; end
                else
                  begin math_action_d = MA_COUNT_FP; state_d = ST_MATH_REQ; end
              end

              MA_COUNT_FP:
                begin math_action_d = MA_COUNT_INV; state_d = ST_MATH_REQ; end

              MA_COUNT_INV: begin
                if (phase_q == PH_SOFT_SUM) begin
                  fp_row_inverse_d = math_rsp_result;
                  if (slice_mode) begin
                    slice_phase_d = SLICE_PHASE_OUTPUT;
                    slice_output_count_d = 32'd0;
                    status_d = NPU_STATUS_SUCCESS;
                    state_d = ST_DONE;
                  end else begin
                    phase_d = PH_SOFT_OUT;
                    state_d = ST_ELEMENT_BEGIN;
                  end
                end else begin
                  fp_active_inverse_d = math_rsp_result;
                  if (layer_norm_mode && stats_mode == 0)
                    begin math_action_d = MA_MEAN_DONE; state_d = ST_MATH_REQ; end
                  else
                    begin math_action_d = MA_VARIANCE; state_d = ST_MATH_REQ; end
                end
              end

              MA_MEAN_DONE: begin
                fp_row_mean_d = math_rsp_result;
                fp_lane_sum_d[0] = 32'd0;
                fp_lane_sum_d[1] = 32'd0;
                fp_lane_sum_d[2] = 32'd0;
                fp_lane_sum_d[3] = 32'd0;
                phase_d = PH_NORM_VAR;
                col_d = '0;
                if (slice_mode) begin
                  slice_phase_d = SLICE_PHASE_REDUCE1;
                  slice_phase_count_d = 32'd0;
                  status_d = NPU_STATUS_SUCCESS;
                  state_d = ST_DONE;
                end else
                  state_d = ST_ELEMENT_BEGIN;
              end

              MA_VARIANCE: begin

                begin math_action_d = MA_VARIANCE_EPSILON; state_d = ST_MATH_REQ; end
              end

              MA_VARIANCE_EPSILON:
                begin math_action_d = MA_INVSTD; state_d = ST_MATH_REQ; end

              MA_INVSTD: begin
                fp_row_invstd_d = math_rsp_result;
                if (slice_mode) begin
                  slice_phase_d = SLICE_PHASE_OUTPUT;
                  slice_output_count_d = 32'd0;
                  status_d = NPU_STATUS_SUCCESS;
                  state_d = ST_DONE;
                end else begin
                  phase_d = PH_NORM_OUT;
                  col_d = '0;
                  state_d = ST_ELEMENT_BEGIN;
                end
              end

              MA_QFP32_RECIP_SCALE: begin
                qfp32_recip_scale_d = math_rsp_result;
                state_d = ST_ROW_INIT;
              end

              MA_F2I: begin
                f2i_input_d = math_rsp_result;
                f2i_sign_d = math_rsp_result[31];
                f2i_round_mode_d = round_mode;
                f2i_dst_dtype_d = dst_dtype;
                f2i_overflow_mode_d = overflow_mode;
                f2i_phase_d = phase_q;
                f2i_dst_addr_d = current_dst_addr_q;
                state_d = ST_F2I_PREP;
              end

              default:
                begin status_d = NPU_STATUS_BAD_DESC; fault_addr_d = {27'd0, current_dst_addr_q}; state_d = ST_DONE; end
            endcase
          end

        ST_F2I_PREP: begin
                f2i_significand_d =
                  f2i_input_q[30:23] == 0 ?
                  {1'b0, f2i_input_q[22:0]} :
                  {1'b1, f2i_input_q[22:0]};
                f2i_unbiased_d =
                  f2i_input_q[30:23] == 0 ?
                  -10'sd126 :
                  $signed({2'd0, f2i_input_q[30:23]}) - 10'sd127;
                f2i_force_limit_d = fp32_is_inf(f2i_input_q);
                f2i_exceptional_d =
                  fp32_is_nan(f2i_input_q) || fp32_is_inf(f2i_input_q);
                state_d = ST_F2I_ALIGN;
        end

        ST_F2I_ALIGN: begin
                f2i_quotient = 33'd0;
                f2i_remainder = 24'd0;
                f2i_halfway = 24'd0;
                f2i_force_limit = f2i_force_limit_q;

                if (!f2i_exceptional_q && f2i_significand_q != 0) begin
                  if (f2i_unbiased_q >= 10'sd32)
                    f2i_force_limit = 1'b1;
                  else if (f2i_unbiased_q >= 10'sd23)
                    f2i_quotient =
                      {9'd0, f2i_significand_q} <<
                      (f2i_unbiased_q - 10'sd23);
                  else begin
                    f2i_shift_amount = 32'sd23 -
                        32'($signed(f2i_unbiased_q));
                    if (f2i_shift_amount >= 25) begin
                      f2i_remainder = f2i_significand_q;
                      f2i_halfway = 24'hff_ffff;
                    end else begin
                      f2i_quotient =
                        {9'd0, f2i_significand_q} >>
                        f2i_shift_amount;
                      f2i_remainder_mask =
                        (24'd1 << f2i_shift_amount) - 1;
                      f2i_remainder =
                        f2i_significand_q & f2i_remainder_mask;
                      f2i_halfway =
                        24'd1 << (f2i_shift_amount - 1);
                    end
                  end
                end

                f2i_quotient_d = f2i_quotient;
                f2i_remainder_d = f2i_remainder;
                f2i_halfway_d = f2i_halfway;
                f2i_force_limit_d = f2i_force_limit;
                state_d = ST_F2I_ROUND;
        end

        ST_F2I_ROUND: begin
          f2i_increment = 1'b0;
          case (f2i_round_mode_q)
            2'd0:
              f2i_increment =
                f2i_remainder_q > f2i_halfway_q ||
                (f2i_remainder_q == f2i_halfway_q &&
                 f2i_quotient_q[0]);
            2'd2:
              f2i_increment =
                !f2i_sign_q && f2i_remainder_q != 0;
            2'd3:
              f2i_increment =
                f2i_sign_q && f2i_remainder_q != 0;
            default: f2i_increment = 1'b0;
          endcase
          f2i_increment_d = f2i_increment;
          state_d = ST_F2I_MAG;
        end

        ST_F2I_MAG: begin
          if (f2i_force_limit_q)
            f2i_magnitude_d = 33'h1_0000_0000;
          else
            f2i_magnitude_d =
              f2i_quotient_q + {32'd0, f2i_increment_q};
          state_d = ST_F2I_SIGN;
        end

        ST_F2I_SIGN: begin
          if (f2i_sign_q)
            f2i_rounded_d =
              -$signed({1'b0, f2i_magnitude_q});
          else
            f2i_rounded_d =
              $signed({1'b0, f2i_magnitude_q});
          state_d = ST_F2I_OFFSET;
        end

        ST_F2I_OFFSET: begin
          f2i_output_integer_d =
            f2i_rounded_q +
            {{2{active_dst_zero_point[31]}}, active_dst_zero_point};
          state_d = ST_F2I_FINISH;
        end

        ST_F2I_FINISH: begin
          case (f2i_dst_dtype_q)
            NPU_DTYPE_INT4: begin
              output_overflow =
                f2i_output_integer_q < -34'sd8 ||
                f2i_output_integer_q > 34'sd7;
              if (f2i_output_integer_q < -34'sd8)
                result_d = -64'sd8;
              else if (f2i_output_integer_q > 34'sd7)
                result_d = 64'sd7;
              else
                result_d =
                  {{30{f2i_output_integer_q[33]}},
                   f2i_output_integer_q};
            end
            NPU_DTYPE_INT8: begin
              output_overflow =
                f2i_output_integer_q < -34'sd128 ||
                f2i_output_integer_q > 34'sd127;
              if (f2i_output_integer_q < -34'sd128)
                result_d = -64'sd128;
              else if (f2i_output_integer_q > 34'sd127)
                result_d = 64'sd127;
              else
                result_d =
                  {{30{f2i_output_integer_q[33]}},
                   f2i_output_integer_q};
            end
            NPU_DTYPE_INT16: begin
              output_overflow =
                f2i_output_integer_q < -34'sd32768 ||
                f2i_output_integer_q > 34'sd32767;
              if (f2i_output_integer_q < -34'sd32768)
                result_d = -64'sd32768;
              else if (f2i_output_integer_q > 34'sd32767)
                result_d = 64'sd32767;
              else
                result_d =
                  {{30{f2i_output_integer_q[33]}},
                   f2i_output_integer_q};
            end
            default: begin
              output_overflow =
                f2i_output_integer_q < -34'sd2147483648 ||
                f2i_output_integer_q > 34'sd2147483647;
              if (f2i_output_integer_q < -34'sd2147483648)
                result_d = -64'sd2147483648;
              else if (f2i_output_integer_q > 34'sd2147483647)
                result_d = 64'sd2147483647;
              else
                result_d =
                  {{30{f2i_output_integer_q[33]}},
                   f2i_output_integer_q};
            end
          endcase
          if (qfp32_requant_mode) begin
            if (f2i_output_integer_q < qfp32_activation_min)
              result_d = {{32{qparam_q[3][31]}}, qparam_q[3]};
            else if (f2i_output_integer_q > qfp32_activation_max)
              result_d = {{32{qparam_q[4][31]}}, qparam_q[4]};
          end
          if (qact_lut_build_active_q) begin
            qact_lut_store_d = 1'b1;
            qact_lut_store_index_d = qact_lut_build_index_q;
            qact_lut_store_value_d = result_d[7:0];
            state_d = ST_QACT_LUT_STORE;
          end else if (f2i_phase_q == PH_ELEMENT &&
              (output_overflow || f2i_exceptional_q) &&
              f2i_overflow_mode_q == 1)
            begin status_d = NPU_STATUS_NUMERIC_EXCEPTION; fault_addr_d = {27'd0, f2i_dst_addr_q}; state_d = ST_DONE; end
          else if (crosses_beat(
                     f2i_dst_addr_q[2:0], f2i_dst_dtype_q
                   ))
            begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, f2i_dst_addr_q}; state_d = ST_DONE; end
          else
            state_d = ST_WRITE_REQ;
        end

        ST_QACT_LUT_STORE: begin
          if (qact_lut_build_index_q == 8'hff) begin
            qact_lut_build_active_d = 1'b0;
            qact_lut_cache_valid_d = 1'b1;
            qact_lut_cache_params_addr_d = qparams_base[19:0];
            for (int index = 0; index < 7; index++)
              qact_lut_cache_key_d[index] = qparam_q[index];
            state_d = ST_ROW_INIT;
          end else begin
            qact_lut_build_index_d = qact_lut_build_index_q + 1'b1;
            math_force_zero_d = 1'b0;
            math_action_d = MA_SRC0_I2F;
            state_d = ST_MATH_REQ;
          end
        end

        ST_ADVANCE: begin
          if (col_q + 1 < active_columns) begin
            col_d = col_q + 1;
            state_d = ST_ELEMENT_BEGIN;
          end else begin
            col_d = 0;
            case (phase_q)
              PH_SOFT_MAX: begin
                if (!valid_seen_q && all_mask_mode == 1)
                  begin status_d = NPU_STATUS_NUMERIC_EXCEPTION; fault_addr_d = dst_base[47:0]; state_d = ST_DONE; end
                else if (slice_mode) begin
                  slice_total_count_d =
                    slice_total_count_q + {23'd0, active_columns};
                  if (slice_role_final) begin
                    slice_phase_d = SLICE_PHASE_REDUCE1;
                    slice_phase_count_d = 32'd0;
                    fp_row_sum_d = 32'd0;
                    fp_lane_sum_d[0] = 32'd0;
                    fp_lane_sum_d[1] = 32'd0;
                    fp_lane_sum_d[2] = 32'd0;
                    fp_lane_sum_d[3] = 32'd0;
                  end
                  status_d = NPU_STATUS_SUCCESS;
                  state_d = ST_DONE;
                end
                else begin
                  fp_row_sum_d = 32'd0;
                  fp_lane_sum_d[0] = 32'd0;
                  fp_lane_sum_d[1] = 32'd0;
                  fp_lane_sum_d[2] = 32'd0;
                  fp_lane_sum_d[3] = 32'd0;
                  phase_d = !valid_seen_q ?
                             PH_SOFT_OUT : PH_SOFT_SUM;
                  state_d = ST_ELEMENT_BEGIN;
                end
              end
              PH_SOFT_SUM: begin
                if (slice_mode) begin
                  slice_phase_count_d =
                    slice_phase_count_q + {23'd0, active_columns};
                  if (slice_role_final)
                    begin math_action_d = MA_TOTAL_01; state_d = ST_MATH_REQ; end
                  else begin
                    status_d = NPU_STATUS_SUCCESS;
                    state_d = ST_DONE;
                  end
                end else
                  begin math_action_d = MA_TOTAL_01; state_d = ST_MATH_REQ; end
              end
              PH_NORM_ACC: begin
                if (slice_mode) begin
                  slice_total_count_d =
                    slice_total_count_q + {23'd0, active_columns};
                  if (slice_role_final)
                    begin
                      norm_source_cache_valid_d =
                        function_mode == 6 && src0_dtype == NPU_DTYPE_INT16;
                      math_action_d = MA_TOTAL_01;
                      state_d = ST_MATH_REQ;
                    end
                  else begin
                    status_d = NPU_STATUS_SUCCESS;
                    state_d = ST_DONE;
                  end
                end else if (layer_norm_mode && stats_mode == 1) begin
                  fp_tmp2_d = fp_row_sumsq_q;
                  begin math_action_d = MA_COUNT_FP; state_d = ST_MATH_REQ; end
                end else
                  begin math_action_d = MA_TOTAL_01; state_d = ST_MATH_REQ; end
              end
              PH_NORM_VAR: begin
                if (slice_mode) begin
                  slice_phase_count_d =
                    slice_phase_count_q + {23'd0, active_columns};
                  if (slice_role_final)
                    begin math_action_d = MA_TOTAL_01; state_d = ST_MATH_REQ; end
                  else begin
                    status_d = NPU_STATUS_SUCCESS;
                    state_d = ST_DONE;
                  end
                end else
                  begin math_action_d = MA_TOTAL_01; state_d = ST_MATH_REQ; end
              end
              default: state_d = ST_ELEMENT_BEGIN;
            endcase
          end
        end

        ST_WRITE_REQ:
          if (current_dst_addr_q[20])
            begin status_d = NPU_STATUS_ADDR_FAULT; fault_addr_d = {27'd0, current_dst_addr_q}; state_d = ST_DONE; end
          else if (packed_int4_defer_write) begin
            int4_low_result_d = result_q[3:0];
            state_d = ST_ADVANCE;
          end
          else if (mem_req_ready_i)
            state_d = ST_WRITE_RSP;

        ST_WRITE_RSP:
          if (mem_rsp_valid_i) begin
            if (mem_rsp_status_i != 0)
              begin status_d = memory_status_to_task(mem_rsp_status_i); fault_addr_d = {27'd0, current_dst_addr_q}; state_d = ST_DONE; end
            else begin
              progress_d = progress_q +
                ((packed_int4_dst && col_q[0]) ? 16'd2 : 16'd1);
              if (phase_q == PH_STAT_OUT) begin
                if (slice_mode) begin
                  slice_active_d = 1'b0;
                  status_d = NPU_STATUS_SUCCESS;
                  state_d = ST_DONE;
                end else if (row_q + 1'b1 < rows[5:0]) begin
                  row_d = row_q + 1;
                  src0_row_addr_d =
                    src0_row_addr_q +
                    {1'b0, src0_row_stride};
                  src1_row_addr_d =
                    src1_row_addr_q +
                    {1'b0, src1_row_stride};
                  src2_row_addr_d =
                    src2_row_addr_q +
                    {1'b0, src2_row_stride};
                  dst_row_addr_d =
                    dst_row_addr_q +
                    {1'b0, dst_row_stride};
                  mask_row_addr_d =
                    mask_row_addr_q +
                    {1'b0, mask_row_stride[19:0]};
                  valid_length_row_addr_d =
                    valid_length_row_addr_q +
                    {1'b0, valid_length_stride[19:0]};
                  causal_query_position_d =
                    causal_query_position_q +
                    query_position_step;
                  stat_dst_addr_d =
                    stat_dst_addr_q +
                    {1'b0, dst_row_stride};
                  state_d = ST_ROW_INIT;
                end else begin
                  status_d = NPU_STATUS_SUCCESS;
                  state_d = ST_DONE;
                end
              end else if (opcode_q == NPU_COMPLEX_ROPE &&
                           !rope_write_second_q) begin
                rope_write_second_d = 1'b1;
                current_dst_addr_d = {1'b0, rope_output1_addr_q};
                result_d = {{32{rope_output1_q[31]}}, rope_output1_q};
                state_d = ST_WRITE_REQ;
              end else if (opcode_q == NPU_COMPLEX_ROPE) begin
                rope_write_second_d = 1'b0;
                rope_completed_d = rope_completed_q + 1'b1;
                if (rope_loading_done_q &&
                    rope_completed_q + 1'b1 == rope_submitted_q) begin
                  status_d = NPU_STATUS_SUCCESS;
                  state_d = ST_DONE;
                end else if (rope_enqueue_pending_q)
                  state_d = ST_ROPE_ENQUEUE;
                else if (rope_rsp_valid_i || rope_loading_done_q)
                  state_d = ST_ROPE_RESULT;
                else
                  state_d = ST_ELEMENT_BEGIN;
              end else if (col_q + 1 < active_columns) begin
                col_d = col_q + 1;
                state_d = ST_ELEMENT_BEGIN;
              end else if (row_q + 1'b1 < rows[5:0]) begin
                row_d = row_q + 1;
                src0_row_addr_d =
                  src0_row_addr_q +
                  {1'b0, src0_row_stride};
                src1_row_addr_d =
                  src1_row_addr_q +
                  {1'b0, src1_row_stride};
                src2_row_addr_d =
                  src2_row_addr_q +
                  {1'b0, src2_row_stride};
                dst_row_addr_d =
                  dst_row_addr_q +
                  {1'b0, dst_row_stride};
                mask_row_addr_d =
                  mask_row_addr_q +
                  {1'b0, mask_row_stride[19:0]};
                valid_length_row_addr_d =
                  valid_length_row_addr_q +
                  {1'b0, valid_length_stride[19:0]};
                causal_query_position_d =
                  causal_query_position_q +
                  query_position_step;
                state_d = ST_ROW_INIT;
              end else begin
                if (slice_mode &&
                    (phase_q == PH_SOFT_OUT ||
                     phase_q == PH_NORM_OUT)) begin
                  slice_output_count_d =
                    slice_output_count_q + {23'd0, active_columns};
                  if (slice_role_final)
                    slice_active_d = 1'b0;
                end
                status_d = NPU_STATUS_SUCCESS;
                state_d = ST_DONE;
              end
            end
          end

        ST_DONE: begin
          status_d = status_q;
          fault_addr_d = fault_addr_q;
          if (status_q != NPU_STATUS_SUCCESS)
            slice_active_d = 1'b0;
          if (done_ready_i)
            state_d = ST_IDLE;
        end

        default: state_d = ST_IDLE;
      endcase
    end
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= ST_IDLE;
      phase_q <= PH_ELEMENT;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= 48'd0;
      progress_q <= '0;
      qparam_index_q <= 4'd0;
      qparam_addr_q <= 21'd0;
      qfp32_recip_scale_q <= 32'h3f80_0000;
      qact_lut_build_active_q <= 1'b0;
      qact_lut_build_index_q <= 8'd0;
      qact_lut_preload_word_q <= 6'd0;
      qact_lut_preload_outstanding_q <= 1'b0;
      qact_lut_cache_valid_q <= 1'b0;
      qact_lut_cache_params_addr_q <= 20'd0;
      for (int index = 0; index < 7; index++)
        qact_lut_cache_key_q[index] <= 32'd0;
      causal_query_position_q <= 32'd0;
      src0_row_addr_q <= 21'd0;
      src1_row_addr_q <= 21'd0;
      src2_row_addr_q <= 21'd0;
      dst_row_addr_q <= 21'd0;
      mask_row_addr_q <= 21'd0;
      valid_length_row_addr_q <= 21'd0;
      src0_addr_q <= 21'd0;
      src1_addr_q <= 21'd0;
      src2_addr_q <= 21'd0;
      current_dst_addr_q <= 21'd0;
      mask_addr_q <= 21'd0;
      current_valid_length_addr_q <= 21'd0;
      derived_mask_valid_q <= 1'b0;
      slice_active_q <= 1'b0;
      slice_opcode_q <= 8'd0;
      slice_function_q <= 32'd0;
      slice_dtype_tuple_q <= 8'd0;
      slice_argmax_fp32_q <= 1'b0;
      slice_argmax_tiled_c_q <= 1'b0;
      slice_qparams_addr_q <= 20'd0;
      slice_phase_q <= SLICE_PHASE_REDUCE0;
      slice_total_count_q <= 32'd0;
      slice_phase_count_q <= 32'd0;
      slice_output_count_q <= 32'd0;
      norm_source_cache_valid_q <= 1'b0;
      rope_read_step_q <= 2'd0;
      rope_write_second_q <= 1'b0;
      rope_loading_done_q <= 1'b0;
      rope_enqueue_pending_q <= 1'b0;
      rope_submitted_q <= 32'd0;
      rope_completed_q <= 32'd0;
      int4_low_result_q <= 4'd0;
    end else begin
      state_q <= state_d;
      status_q <= status_d;
      fault_addr_q <= fault_addr_d;
      src0_row_addr_q <= src0_row_addr_d;
      src1_row_addr_q <= src1_row_addr_d;
      src2_row_addr_q <= src2_row_addr_d;
      dst_row_addr_q <= dst_row_addr_d;
      mask_row_addr_q <= mask_row_addr_d;
      valid_length_row_addr_q <= valid_length_row_addr_d;
      causal_query_position_q <= causal_query_position_d;
      phase_q <= phase_d;
      progress_q <= progress_d;
      qparam_index_q <= qparam_index_d;
      qparam_addr_q <= qparam_addr_d;
      qfp32_recip_scale_q <= qfp32_recip_scale_d;
      qact_lut_build_active_q <= qact_lut_build_active_d;
      qact_lut_build_index_q <= qact_lut_build_index_d;
      qact_lut_preload_word_q <= qact_lut_preload_word_d;
      qact_lut_preload_outstanding_q <= qact_lut_preload_outstanding_d;
      qact_lut_cache_valid_q <= qact_lut_cache_valid_d;
      qact_lut_cache_params_addr_q <= qact_lut_cache_params_addr_d;
      for (int index = 0; index < 7; index++)
        qact_lut_cache_key_q[index] <= qact_lut_cache_key_d[index];
      src0_addr_q <= src0_addr_d;
      src1_addr_q <= src1_addr_d;
      src2_addr_q <= src2_addr_d;
      current_dst_addr_q <= current_dst_addr_d;
      mask_addr_q <= mask_addr_d;
      current_valid_length_addr_q <= current_valid_length_addr_d;
      derived_mask_valid_q <= derived_mask_valid_d;
      slice_active_q <= slice_active_d;
      slice_opcode_q <= slice_opcode_d;
      slice_function_q <= slice_function_d;
      slice_dtype_tuple_q <= slice_dtype_tuple_d;
      slice_argmax_fp32_q <= slice_argmax_fp32_d;
      slice_argmax_tiled_c_q <= slice_argmax_tiled_c_d;
      slice_qparams_addr_q <= slice_qparams_addr_d;
      slice_phase_q <= slice_phase_d;
      slice_total_count_q <= slice_total_count_d;
      slice_phase_count_q <= slice_phase_count_d;
      slice_output_count_q <= slice_output_count_d;
      norm_source_cache_valid_q <= norm_source_cache_valid_d;
      rope_read_step_q <= rope_read_step_d;
      rope_write_second_q <= rope_write_second_d;
      rope_loading_done_q <= rope_loading_done_d;
      rope_enqueue_pending_q <= rope_enqueue_pending_d;
      rope_submitted_q <= rope_submitted_d;
      rope_completed_q <= rope_completed_d;
      int4_low_result_q <= int4_low_result_d;
    end
  end

  always_ff @(posedge clk_i) begin
    begin
      math_action_q <= math_action_d;
      math_force_zero_q <= math_force_zero_d;
      row_q <= row_d;
      col_q <= col_d;
      stat_dst_addr_q <= stat_dst_addr_d;
      desc_storage_q <= desc_d;
      opcode_storage_q <= opcode_d;
      for (int index = 0; index < 16; index++) qparam_q[index] <= qparam_d[index];
      valid_seen_q <= valid_seen_d;
      stat_sum_q <= stat_sum_d;
      stat_sumsq_q <= stat_sumsq_d;
      stat_max_q <= stat_max_d;
      stat_argmax_index_q <= stat_argmax_index_d;
      stat_sumsq_overflow_q <= stat_sumsq_overflow_d;
      fp_row_sum_q <= fp_row_sum_d;
      fp_row_sumsq_q <= fp_row_sumsq_d;
      for (int index = 0; index < 4; index++) fp_lane_sum_q[index] <= fp_lane_sum_d[index];
      fp_row_max_q <= fp_row_max_d;
      fp_row_mean_q <= fp_row_mean_d;
      fp_row_invstd_q <= fp_row_invstd_d;
      fp_row_inverse_q <= fp_row_inverse_d;
      fp_src0_q <= fp_src0_d;
      fp_src1_q <= fp_src1_d;
      fp_src2_q <= fp_src2_d;
      fp_active_inverse_q <= fp_active_inverse_d;
      fp_tmp0_q <= fp_tmp0_d;
      fp_tmp1_q <= fp_tmp1_d;
      fp_tmp2_q <= fp_tmp2_d;
      row_key_length_q <= row_key_length_d;
      result_q <= result_d;
      rope_x0_q <= rope_x0_d;
      rope_x1_q <= rope_x1_d;
      rope_cos_q <= rope_cos_d;
      rope_sin_q <= rope_sin_d;
      rope_output1_q <= rope_output1_d;
      rope_output1_addr_q <= rope_output1_addr_d;
      qvalue0_q <= qvalue0_d;
      qvalue1_q <= qvalue1_d;
      qstep_q <= qstep_d;
      qraw_q <= qraw_d;
      qoffset_q <= qoffset_d;
      qmin_q <= qmin_d;
      qmax_q <= qmax_d;
      qleft_q <= qleft_d;
      qright_q <= qright_d;
      qexponent_q <= qexponent_d;

      qhigh_q <= qhigh_d;
      qhigh_increment_q <= qhigh_increment_d;

      qoutput_q <= qoutput_d;
      stat_square_q <= stat_square_d;
      stat_square_last_q <= stat_square_last_d;
      stat_square_overflow_mode_q <= stat_square_overflow_mode_d;
      f2i_quotient_q <= f2i_quotient_d;
      f2i_input_q <= f2i_input_d;
      f2i_significand_q <= f2i_significand_d;
      f2i_unbiased_q <= f2i_unbiased_d;
      f2i_remainder_q <= f2i_remainder_d;
      f2i_halfway_q <= f2i_halfway_d;
      f2i_sign_q <= f2i_sign_d;
      f2i_force_limit_q <= f2i_force_limit_d;
      f2i_exceptional_q <= f2i_exceptional_d;
      f2i_round_mode_q <= f2i_round_mode_d;
      f2i_dst_dtype_q <= f2i_dst_dtype_d;
      f2i_overflow_mode_q <= f2i_overflow_mode_d;
      f2i_phase_q <= f2i_phase_d;
      f2i_dst_addr_q <= f2i_dst_addr_d;
      f2i_increment_q <= f2i_increment_d;
      f2i_magnitude_q <= f2i_magnitude_d;
      f2i_rounded_q <= f2i_rounded_d;
      f2i_output_integer_q <= f2i_output_integer_d;
    end
  end

endmodule
