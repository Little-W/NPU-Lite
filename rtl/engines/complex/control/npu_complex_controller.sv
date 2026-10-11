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
  import npu_complex_controller_pkg::*;
  import npu_complex_qparam_validation_pkg::*;
  import npu_complex_control_step_pkg::*;
  complex_control_registers_t control_q, control_d;

  // control_q.state_q 是单条 Complex 指令的唯一控制状态；响应/请求握手决定状态推进。
  // 描述符仅在未启用 INPUT_STABLE_FOR_TASK 时本地锁存，执行期地址均从该快照派生。
  wire [1631:0] desc_q = INPUT_STABLE_FOR_TASK ? desc_i : control_q.desc_storage_q;
  wire [7:0] opcode_q = INPUT_STABLE_FOR_TASK ? opcode_i : control_q.opcode_storage_q;
  npu_complex_desc_decode_pkg::npu_complex_desc_fields_t desc_fields;
  npu_complex_desc_decode u_desc_decode (.desc_i(desc_q), .fields_o(desc_fields));
  // control_q.row_key_length_q 界定当前行的有效元素数，避免尾部 padding 参与归约。
  // 当前元素的读写地址寄存器；地址生成先于访存请求，响应阶段不得重算。
  // 分片累加只在 control_q.slice_active_q 置位期间延续；最终分片完成后清除会话状态。
  logic [15:0] norm_source_cache_word;
  wire [31:0] norm_source_cache_rdata =
      {{16{norm_source_cache_word[15]}}, norm_source_cache_word};
  // RoPE 输入、系数和输出均为 INT16；只保存实际参与计算/写回的半字。
  // Per-command progress is bounded by the row/element counters; sliced
  // reduction state has its own counters. The public result stays 64-bit.

  // 描述符合法性独立于执行状态机；阶段和字段快照通过 package 结构传递。
  npu_complex_validation_pkg::npu_complex_validation_req_t validation_req;
  npu_complex_validation_pkg::npu_complex_validation_rsp_t validation_rsp;
  always_comb begin
    validation_req = '0;
    validation_req.opcode = opcode_q;
    validation_req.raw_fp32_norm_flag = desc_q[16'haf * 8];
    validation_req.compact_a_row_bytes = compact_a_row_bytes;
    validation_req.desc = desc_fields;
    unique case (control_q.state_q)
      ST_CHECK: validation_req.stage = npu_complex_validation_pkg::CV_CHECK;
      ST_CHECK_FUNCTION: validation_req.stage = npu_complex_validation_pkg::CV_FUNCTION;
      ST_CHECK_MISC: validation_req.stage = npu_complex_validation_pkg::CV_MISC;
      ST_CHECK_ADDR: validation_req.stage = npu_complex_validation_pkg::CV_ADDR;
      ST_CHECK_MODE: validation_req.stage = npu_complex_validation_pkg::CV_MODE;
      default: validation_req.stage = npu_complex_validation_pkg::CV_CHECK;
    endcase
  end
  npu_complex_descriptor_validation #(
    .ENABLE_GENERIC_SOFTMAX_STAT(ENABLE_GENERIC_SOFTMAX_STAT),
    .ENABLE_LAYER_NORM(ENABLE_LAYER_NORM)
  ) u_descriptor_validation (
    .req_i(validation_req), .rsp_o(validation_rsp)
  );

  // The cache is a generic 256-byte INT8 mapping. Four single-write byte
  // banks allow both one-code builds and four-code static preloads without
  // turning the nine asynchronous lookup ports into a register mux table.
  wire [71:0] qact_lut_read_data;
  wire [7:0] qact_lut_scalar_value = qact_lut_read_data[71:64];

  wire mask_value_q = mask_value_i;
  wire signed [31:0] src0_value_q = src0_value_i;
  wire signed [31:0] src1_value_q = src1_value_i;
  wire signed [31:0] src2_value_q = src2_value_i;

  wire [1:0] src0_dtype = desc_fields.numeric_cfg[1:0];
  wire [1:0] src1_dtype = desc_fields.numeric_cfg[3:2];
  wire [1:0] src2_dtype = desc_fields.numeric_cfg[5:4];
  wire [1:0] dst_dtype = desc_fields.numeric_cfg[7:6];
  wire [1:0] round_mode = desc_fields.numeric_cfg[11:10];
  wire zero_point_enable = desc_fields.numeric_cfg[15];
  wire internal_fp32_enable = desc_fields.numeric_cfg[16];
  wire matrix_compact_a = desc_fields.numeric_cfg[17];
  wire matrix_tiled_c_input = matrix_compact_a &&
    opcode_q == NPU_COMPLEX_ARGMAX;
  complex_task_modes_t task_modes;
  npu_complex_task_mode_registers #(
    .ENABLE_GENERIC_SOFTMAX_STAT(ENABLE_GENERIC_SOFTMAX_STAT)
  ) u_task_modes (
    .clk_i(clk_i), .reset_n(reset_n), .capture_i(task_valid_i && task_ready_o),
    .opcode_i(opcode_i), .zero_point_enable_i(desc_i[448+15]), .modes_o(task_modes)
  );
  // 准入时预解码统计/归约功能；避免32-bit function比较接在宽累加与饱和前。
  // CHECK 仍验证外部完整32-bit编码（合法值<=26），非法高位不得进入COMPUTE。
  // 原CHECK阶段隔离接收与消费，执行快照不增加执行延迟。
  logic [4:0] compute_function_q;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) compute_function_q <= '0;
    else if (task_valid_i && task_ready_o)
      compute_function_q <= desc_i[16'h4c*8 +:5];
  end
  wire qadd_mode = task_modes.qadd;
  wire qmul_mode = task_modes.qmul;
  wire qrequant_mode = task_modes.qrequant;
  wire qact_mode = task_modes.qact;
  wire qact_lut_params = qact_mode &&
                         control_q.qparam_q[0] == QACT_LUT_PARAMS_MAGIC;
  // 参数装载/缓存发布后至少经过 ROW_INIT 才使用匹配值；这里不增加执行拍。
  // 每词比较先寄存，避免七个32-bit key 的组合归约进入量化乘法器控制端。
  logic [6:0] qact_key_word_match_q;
  for (genvar word=0;word<7;word++) begin : g_qact_key_snapshot
    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) qact_key_word_match_q[word] <= 1'b0;
      else qact_key_word_match_q[word] <=
          control_q.qact_lut_cache_key_q[word] == control_q.qparam_q[word];
    end
  end
  wire qact_lut_cache_key_matches = &qact_key_word_match_q;
  wire qact_lut_lookup_active = qact_lut_params &&
                                control_q.qact_lut_cache_valid_q &&
                                qact_lut_cache_key_matches &&
                                !control_q.qact_lut_build_active_q;
  // Reinterpret an unsigned table slot as the raw signed INT8 source value.
  // Slot 0 is -128 and slot 255 is +127, independent of the zero point.
  wire signed [31:0] qact_lut_build_raw =
    $signed({24'd0, control_q.qact_lut_build_index_q}) - 32'sd128;
  assign qact_lut_cache_valid_o = control_q.qact_lut_cache_valid_q;
  assign qact_lut_cache_params_addr_o = control_q.qact_lut_cache_params_addr_q;
  assign qact_lut_value0_o = qact_lut_read_data[0 +: 8];
  assign qact_lut_value1_o = qact_lut_read_data[8 +: 8];
  assign qact_lut_value2_o = qact_lut_read_data[16 +: 8];
  assign qact_lut_value3_o = qact_lut_read_data[24 +: 8];
  assign qact_lut_value4_o = qact_lut_read_data[32 +: 8];
  assign qact_lut_value5_o = qact_lut_read_data[40 +: 8];
  assign qact_lut_value6_o = qact_lut_read_data[48 +: 8];
  assign qact_lut_value7_o = qact_lut_read_data[56 +: 8];
  wire generic_softmax_mode = task_modes.generic_softmax;
  wire generic_stat_mode = task_modes.generic_stat;
  wire qsoftmax_mode = task_modes.qsoftmax;
  wire qnorm_mode = task_modes.qnorm;
  // 下列描述符字段被 raw-FP32 NORM 合法性检查复用，提前声明以保持工具解析顺序清晰。

  /* The raw normalization ABI deliberately uses the existing NORM opcode:
   * matching INT32 containers hold IEEE binary32 payloads and every scale is
   * one.  It lets an GROUP_REQUANT FP32 epilogue remain in the shared Complex math
   * pipeline instead of being rounded into the legacy fixed-point path. */
  wire raw_fp32_norm = ENABLE_RAW_FP32_NORM &&
      opcode_q == NPU_COMPLEX_NORM && !qnorm_mode &&
      desc_q[16'haf * 8] &&
      src0_dtype == NPU_DTYPE_INT32 && src1_dtype == NPU_DTYPE_INT32 &&
      dst_dtype == NPU_DTYPE_INT32 &&
      (desc_fields.function_mode != 5 || src2_dtype == NPU_DTYPE_INT32) &&
      desc_fields.src0_scale_bits == 32'h3f80_0000 &&
      desc_fields.src1_scale_bits == 32'h3f80_0000 &&
      desc_fields.dst_scale_bits == 32'h3f80_0000 &&
      (desc_fields.function_mode != 5 || desc_fields.src2_scale_bits == 32'h3f80_0000);
  wire qfp32_requant_mode = task_modes.qfp32_requant;
  wire packed_int4_dst =
    dst_dtype == NPU_DTYPE_INT4 &&
    (qrequant_mode || qfp32_requant_mode);
  wire matrix_compact_a_dst = matrix_compact_a &&
    (qrequant_mode || qfp32_requant_mode);
  wire qparam_mode = qadd_mode || qmul_mode || qrequant_mode || qact_mode ||
                     qsoftmax_mode || qnorm_mode || qfp32_requant_mode;
  wire unused_result_upper = ^control_q.result_q[63:32];
  wire unused_desc_fields = ^{
    desc_q[1407:1392],
    desc_q[1375:1344],
    desc_q[511:480],
    desc_q[403:384],
    desc_q[339:320],
    desc_q[63:32]
  };

  wire [9:0] compact_a_group_count =
    ({1'b0, desc_fields.length[8:0]} + 10'd3) >> 2;
  wire [19:0] compact_a_row_bytes =
    {7'd0, compact_a_group_count, 3'b000};

  wire layer_norm_mode = ENABLE_LAYER_NORM && (desc_fields.function_mode == 32'd5);

  // QPARAM 内容比较由独立组合模块承担；状态机仍控制阶段、错误地址和后续动作。
  npu_complex_qparam_validation_cfg_t qparam_validation_cfg;
  logic qparam_validation_fail;
  always_comb begin
    qparam_validation_cfg = '0;
    qparam_validation_cfg.src_dtype = src0_dtype;
    qparam_validation_cfg.dst_dtype = dst_dtype;
    qparam_validation_cfg.round_mode = round_mode;
    qparam_validation_cfg.function_mode = desc_fields.function_mode;
    qparam_validation_cfg.layer_norm_mode = layer_norm_mode;
    unique case (control_q.state_q)
      ST_QPARAM_CHECK: begin
        if (qact_mode) qparam_validation_cfg.stage = QPV_ACT;
        else if (qnorm_mode) qparam_validation_cfg.stage = QPV_NORM;
        else if (qadd_mode) qparam_validation_cfg.stage = QPV_ADD;
        else if (qmul_mode) qparam_validation_cfg.stage = QPV_MUL;
        else if (qrequant_mode) qparam_validation_cfg.stage = QPV_REQUANT;
        else if (qfp32_requant_mode) qparam_validation_cfg.stage = QPV_FP32_REQUANT;
        else if (qsoftmax_mode) qparam_validation_cfg.stage = QPV_SOFTMAX;
      end
      ST_QPARAM_CHECK_ACT: qparam_validation_cfg.stage = QPV_ACT;
      ST_QPARAM_CHECK_ADD: qparam_validation_cfg.stage = QPV_ADD;
      ST_QPARAM_CHECK_NORM: qparam_validation_cfg.stage = QPV_NORM;
      default: qparam_validation_cfg.stage = QPV_NONE;
    endcase
  end
  npu_complex_qparam_array_t qparam_validation_array;
  for (genvar index=0; index<16; index++) begin : g_qparam_validation_array
    assign qparam_validation_array[index] = control_q.qparam_q[index];
  end
  npu_complex_qparam_validation u_qparam_validation (
    .cfg_i(qparam_validation_cfg),
    .qparam_i(qparam_validation_array),
    .fail_o(qparam_validation_fail)
  );

  wire slice_role_partial = desc_fields.slice_role == SLICE_REDUCE0_PARTIAL ||
                            desc_fields.slice_role == SLICE_REDUCE1_PARTIAL ||
                            desc_fields.slice_role == SLICE_OUTPUT_PARTIAL;
  wire [1:0] slice_role_phase =
    desc_fields.slice_role <= SLICE_REDUCE0_FINAL ? SLICE_PHASE_REDUCE0 :
    desc_fields.slice_role <= SLICE_REDUCE1_FINAL ? SLICE_PHASE_REDUCE1 :
                                        SLICE_PHASE_OUTPUT;
  wire slice_role_final = desc_fields.slice_role == SLICE_REDUCE0_FINAL ||
                          desc_fields.slice_role == SLICE_REDUCE1_FINAL ||
                          desc_fields.slice_role == SLICE_OUTPUT_FINAL;
  wire slice_mode = slice_role_partial || slice_role_final;
  wire [31:0] active_src0_scale_bits =
    (qact_mode || qsoftmax_mode || qnorm_mode) ?
      $signed(control_q.qparam_q[1]) : desc_fields.src0_scale_bits;
  wire [31:0] active_src1_scale_bits =
    qnorm_mode ? $signed(control_q.qparam_q[2]) : desc_fields.src1_scale_bits;
  wire [31:0] active_src2_scale_bits =
    qnorm_mode ? $signed(control_q.qparam_q[3]) : desc_fields.src2_scale_bits;
  wire [31:0] active_dst_scale_bits =
    qfp32_requant_mode ? $signed(control_q.qparam_q[1]) :
    (qnorm_mode ? $signed(control_q.qparam_q[4]) :
    ((qact_mode || qsoftmax_mode) ? $signed(control_q.qparam_q[2]) : desc_fields.dst_scale_bits));
  wire signed [31:0] active_src0_zero_point =
    qnorm_mode ? $signed($signed(control_q.qparam_q[6])) :
    ((qact_mode || qsoftmax_mode) ?
      $signed($signed(control_q.qparam_q[3])) : desc_fields.src0_zero_point);
  wire signed [31:0] active_src1_zero_point =
    qnorm_mode ? $signed($signed(control_q.qparam_q[7])) : desc_fields.src1_zero_point;
  wire signed [31:0] active_src2_zero_point =
    qnorm_mode ? $signed($signed(control_q.qparam_q[8])) : desc_fields.src2_zero_point;
  wire signed [31:0] active_dst_zero_point =
    qfp32_requant_mode ? $signed($signed(control_q.qparam_q[2])) :
    (qnorm_mode ? $signed($signed(control_q.qparam_q[9])) :
    ((qact_mode || qsoftmax_mode) ?
      $signed($signed(control_q.qparam_q[4])) : desc_fields.dst_zero_point));
  wire signed [33:0] qfp32_activation_min =
    {{2{control_q.qparam_q[3][31]}}, $signed(control_q.qparam_q[3])};
  wire signed [33:0] qfp32_activation_max =
    {{2{control_q.qparam_q[4][31]}}, $signed(control_q.qparam_q[4])};
  wire [31:0] active_epsilon_bits =
    qnorm_mode ? $signed(control_q.qparam_q[5]) : desc_fields.epsilon_bits;
  wire [31:0] active_input_clip_min_bits =
    qact_mode ? $signed(control_q.qparam_q[5]) : desc_fields.input_clip_min_bits;
  wire [31:0] active_input_clip_max_bits =
    qact_mode ? $signed(control_q.qparam_q[6]) : desc_fields.input_clip_max_bits;

  wire [8:0] active_columns =
    (control_q.row_q + 1'b1 == desc_fields.rows[5:0]) ? desc_fields.valid_length[8:0] : desc_fields.length[8:0];
  wire packed_int4_defer_write =
    packed_int4_dst && !control_q.col_q[0] && control_q.col_q + 1 < active_columns;
  wire [20:0] src0_addr = matrix_tiled_c_input
    ? control_q.src0_row_addr_q + {11'd0, control_q.col_q[7:4], 6'd0} +
      {17'd0, control_q.col_q[3:0]}
    : element_addr(control_q.src0_row_addr_q, {11'd0, control_q.col_q}, src0_dtype);
  wire norm_parameter_phase =
    opcode_q == NPU_COMPLEX_NORM && control_q.phase_q == PH_NORM_OUT;
  wire [20:0] src1_addr = element_addr(
    norm_parameter_phase ?
    {1'b0, desc_fields.src1_base[19:0]} : control_q.src1_row_addr_q,
    (qadd_mode || qmul_mode) &&
    (desc_fields.src1_broadcast == 1 || desc_fields.src1_broadcast == 2) ?
      20'd0 : {11'd0, control_q.col_q},
    src1_dtype
  );
  wire [20:0] src2_addr = element_addr(
    norm_parameter_phase ?
    {1'b0, desc_fields.src2_base[19:0]} : control_q.src2_row_addr_q,
    {11'd0, control_q.col_q}, src2_dtype
  );
  wire [20:0] normal_dst_addr = packed_int4_dst
    ? control_q.dst_row_addr_q + {12'd0, control_q.col_q[8:1]}
    : matrix_compact_a_dst
      ? control_q.dst_row_addr_q + {11'd0, control_q.col_q[8:2], 3'b000} +
        {19'd0, control_q.col_q[1:0]}
    : element_addr(control_q.dst_row_addr_q, {11'd0, control_q.col_q}, dst_dtype);
  wire [20:0] current_dst_addr =
    control_q.phase_q == PH_STAT_OUT ?
    control_q.stat_dst_addr_q : normal_dst_addr;
  wire [20:0] mask_addr =
    control_q.mask_row_addr_q + {11'd0, control_q.col_q};
  wire [19:0] rope_half = desc_fields.length[20:1];
  wire [20:0] rope_src0_first_addr = element_addr(
    control_q.src0_row_addr_q, {11'd0, control_q.col_q}, NPU_DTYPE_INT16
  );
  wire [20:0] rope_src0_second_addr = element_addr(
    control_q.src0_row_addr_q, {11'd0, control_q.col_q} + rope_half, NPU_DTYPE_INT16
  );
  wire [20:0] rope_cos_addr = element_addr(
    control_q.src1_row_addr_q, {11'd0, control_q.col_q}, NPU_DTYPE_INT16
  );
  wire [20:0] rope_sin_addr = element_addr(
    control_q.src1_row_addr_q, {11'd0, control_q.col_q} + rope_half, NPU_DTYPE_INT16
  );
  wire [20:0] rope_dst_first_addr = element_addr(
    control_q.dst_row_addr_q, {11'd0, control_q.col_q}, NPU_DTYPE_INT16
  );
  wire [20:0] rope_dst_second_addr = element_addr(
    control_q.dst_row_addr_q, {11'd0, control_q.col_q} + rope_half, NPU_DTYPE_INT16
  );

  wire causal_valid =
    desc_fields.key_position_base + {23'd0, control_q.col_q} <=
    control_q.causal_query_position_q;
  wire derived_mask_valid =
    desc_fields.mask_mode == 0 ? 1'b1 :
    desc_fields.mask_mode == 2 ? causal_valid :
    desc_fields.mask_mode == 3 ? {23'd0, control_q.col_q} < control_q.row_key_length_q :
    mask_value_q;

  // One registered multiplier serves QADD's three rescalings, QMUL's
  // element product and rescaling, and REQUANTIZE. Parameter validation is
  // unchanged. Every narrowing point preserves the integer ABI's wrap and
  // rounding rules; no source-to-result chain crosses multiple multiplies.

  logic [3:0] math_operation;
  logic [31:0] math_operand0;
  logic [31:0] math_operand1;
  math_decode_request_t math_decode_request;
  math_decode_response_t math_decode_response;
  wire math_req_ready = math_req_ready_i;
  wire math_rsp_valid = math_rsp_valid_i;
  wire [31:0] math_rsp_result = math_rsp_result_i;
  logic [31:0] fp_lane_selected;
  logic f2i_start;
  logic f2i_valid;
  logic f2i_exceptional;
  logic signed [33:0] f2i_value;

  wire [11:0] norm_source_cache_position =
    control_q.slice_output_count_q + {23'd0, control_q.col_q};
  wire [11:0] norm_source_reduce_position =
    control_q.slice_total_count_q + {23'd0, control_q.col_q};
  wire norm_source_cache_mode =
    slice_mode && control_q.norm_source_cache_valid_q &&
    opcode_q == NPU_COMPLEX_NORM && desc_fields.function_mode == 6 &&
    src0_dtype == NPU_DTYPE_INT16 && control_q.phase_q == PH_NORM_OUT;
  wire signed [31:0] norm_src0_value = norm_source_cache_mode
    ? $signed(norm_source_cache_rdata)
    : src0_value_q;

  wire signed [31:0] src0_centered_integer =
    (control_q.qact_lut_build_active_q ? qact_lut_build_raw : norm_src0_value) -
    active_src0_zero_point;
  wire signed [31:0] src1_centered_integer =
    src1_value_q - active_src1_zero_point;
  wire signed [31:0] src2_centered_integer =
    src2_value_q - active_src2_zero_point;
  wire signed [63:0] src0_stat_value =
    {{32{src0_value_q[31]}}, src0_value_q};
  wire signed [31:0] stat_square_operand =
    src0_value_q;
  wire [1:0] slice_lane_index = control_q.col_q[1:0] +
    (slice_mode ?
      (slice_role_phase == SLICE_PHASE_REDUCE0 ?
        control_q.slice_total_count_q[1:0] : control_q.slice_phase_count_q[1:0]) : 2'd0);
  wire [31:0] normalization_count =
    slice_mode ? control_q.slice_total_count_q : {23'd0, active_columns};
  always_comb begin
    math_decode_request = '0;
    math_decode_request.action = control_q.math_action_q;
    math_decode_request.function_mode = desc_fields.function_mode;
    math_decode_request.opcode = opcode_q;
    math_decode_request.phase = control_q.phase_q;
    math_decode_request.layer_norm_mode = layer_norm_mode;
    math_decode_request.qfp32_requant_mode = qfp32_requant_mode;
    math_decode_request.force_zero = control_q.math_force_zero_q;
    math_decode_request.src0_centered = src0_centered_integer;
    math_decode_request.src1_centered = src1_centered_integer;
    math_decode_request.src2_centered = src2_centered_integer;
    math_decode_request.src0_scale = active_src0_scale_bits;
    math_decode_request.src1_scale = active_src1_scale_bits;
    math_decode_request.src2_scale = active_src2_scale_bits;
    math_decode_request.src0 = control_q.fp_src0_q;
    math_decode_request.src1 = control_q.fp_src1_q;
    math_decode_request.src2 = control_q.fp_src2_q;
    math_decode_request.active_inverse = control_q.fp_active_inverse_q;
    math_decode_request.reciprocal_scale = control_q.qfp32_recip_scale_q;
    math_decode_request.tmp0 = control_q.fp_tmp0_q;
    math_decode_request.tmp2 = control_q.fp_tmp2_q;
    math_decode_request.row_max = control_q.fp_row_max_q;
    math_decode_request.row_mean = control_q.fp_row_mean_q;
    math_decode_request.row_inverse = control_q.fp_row_inverse_q;
    math_decode_request.row_invstd = control_q.fp_row_invstd_q;
    math_decode_request.row_sumsq = control_q.fp_row_sumsq_q;
    math_decode_request.lane_sum = {control_q.fp_lane_sum_q[3], control_q.fp_lane_sum_q[2],
                                    control_q.fp_lane_sum_q[1], control_q.fp_lane_sum_q[0]};
    math_decode_request.math_result = math_rsp_result;
    math_decode_request.active_clip_min = active_input_clip_min_bits;
    math_decode_request.active_clip_max = active_input_clip_max_bits;
    math_decode_request.input_clip_min = desc_fields.input_clip_min_bits;
    math_decode_request.active_epsilon = active_epsilon_bits;
    math_decode_request.dst_scale = active_dst_scale_bits;
    math_decode_request.normalization_count = normalization_count;
    math_decode_request.column = {23'd0, control_q.col_q};
    math_decode_request.lane_selected = fp_lane_selected;
  end
  npu_complex_math_request_decode u_math_request_decode (
    .request_i(math_decode_request), .response_o(math_decode_response)
  );
  assign math_operation = math_decode_response.operation;
  assign math_operand0 = math_decode_response.operand0;
  assign math_operand1 = math_decode_response.operand1;
  always_comb begin
    case (slice_lane_index)
      2'd0: fp_lane_selected = control_q.fp_lane_sum_q[0];
      2'd1: fp_lane_selected = control_q.fp_lane_sum_q[1];
      2'd2: fp_lane_selected = control_q.fp_lane_sum_q[2];
      default: fp_lane_selected = control_q.fp_lane_sum_q[3];
    endcase
  end

  assign math_req_valid_o = control_q.state_q == ST_MATH_REQ;
  assign math_operation_o = math_operation;
  assign math_operand0_o = math_operand0;
  assign math_operand1_o = math_operand1;
  assign math_rsp_ready_o = control_q.state_q == ST_MATH_RSP;

  assign rope_req_valid_o = control_q.state_q == ST_ROPE_ENQUEUE;
  assign rope_x0_o = control_q.rope_x0_q[15:0];
  assign rope_x1_o = control_q.rope_x1_q[15:0];
  assign rope_cos_o = control_q.rope_cos_q[15:0];
  assign rope_sin_o = control_q.rope_sin_q[15:0];
  assign rope_dst0_addr_o = rope_dst_first_addr[19:0];
  assign rope_dst1_addr_o = rope_dst_second_addr[19:0];
  assign rope_rsp_ready_o = control_q.state_q == ST_ROPE_RESULT &&
                            rope_rsp_valid_i;

  logic qact_lut_store_d;
  logic [7:0] qact_lut_store_index_d;
  logic [7:0] qact_lut_store_value_d;

  // F2I 的舍入与零点偏移由独立六级流水完成；结果在原 FINISH 周期可见。
  assign f2i_start = control_q.state_q == ST_MATH_RSP && math_rsp_valid &&
                     control_q.math_action_q == MA_F2I;
  npu_complex_fp32_to_int_pipeline u_fp32_to_int (
    .clk_i,
    .reset_n,
    .start_i(f2i_start),
    .fp32_i(math_rsp_result),
    .zero_point_i(active_dst_zero_point),
    .round_mode_i(round_mode),
    .valid_o(f2i_valid),
    .exceptional_o(f2i_exceptional),
    .value_o(f2i_value)
  );

  // Sliced INT16 RMSNorm reads its source row once during reduction and
  // again during output. Keep the reduction values in BRAM-inferable
  // storage so the output phase does not re-arbitrate those L1 lines.
  wire norm_source_cache_write = control_q.state_q == ST_COMPUTE && slice_mode &&
      control_q.phase_q == PH_NORM_ACC && desc_fields.function_mode == 6 &&
      src0_dtype == NPU_DTYPE_INT16;
  wire norm_source_cache_read = control_q.state_q == ST_ADDR_PREP &&
      norm_source_cache_mode;

  // Replay is enabled only for sliced INT16 RMSNorm. Store its native
  // signed payload; regenerate the repeated sign bits after the RAM read.
  npu_sync_sdp_ram #(.WIDTH(16), .DEPTH(4096), .BLOCK_RAM(1'b1)) u_norm_source_cache (
    .clk_i(clk_i),
    .write_valid_i(norm_source_cache_write),
    .write_addr_i(norm_source_reduce_position),
    .write_data_i(src0_value_i[15:0]),
    .read_valid_i(norm_source_cache_read),
    .read_addr_i(norm_source_cache_position),
    .read_data_o(norm_source_cache_word)
  );

  npu_byte_lookup_table #(.READ_PORTS(9), .SYNC_READ(1)) u_qact_lookup_table (
    .clk_i(clk_i),
    // The scalar source and its table value are captured on the same edge.
    // This retains the existing SRC0_RSP -> COMPUTE latency.
    .read_enable_i({((control_q.state_q == ST_SRC0_REQ || control_q.state_q == ST_SRC0_RSP) &&
        mem_rsp_valid_i && mem_rsp_ready_o && mem_rsp_status_i == 0),
        {8{qact_lut_read_valid_i}}}),
    .byte_write_i(qact_lut_store_d),
    .byte_addr_i(qact_lut_store_index_d),
    .byte_data_i(qact_lut_store_value_d),
    .row_write_i(control_q.state_q == ST_QACT_LUT_PRELOAD && mem_rsp_valid_i &&
        mem_rsp_ready_o && mem_rsp_status_i == 0),
    .row_addr_i(control_q.qact_lut_preload_word_q),
    .row_data_i(mem_rsp_element_i[31:0]),
    .read_addr_i({(qact_source_byte_i ^ 8'h80), qact_lut_index7_i,
        qact_lut_index6_i, qact_lut_index5_i, qact_lut_index4_i,
        qact_lut_index3_i, qact_lut_index2_i, qact_lut_index1_i,
        qact_lut_index0_i}),
    .read_data_o(qact_lut_read_data)
  );

  assign input_word_o = {control_q.src2_addr_q[19:3], control_q.src1_addr_q[19:3], control_q.src0_addr_q[19:3]};
  assign write_intent_addr_o = control_q.current_dst_addr_q[19:0];

  npu_complex_mem_request_pkg::npu_complex_mem_request_inputs_t mem_request_input;
  npu_complex_mem_request_pkg::npu_complex_mem_request_t mem_request_output;
  always_comb begin
    mem_request_input = '0;
    mem_request_input.qparam_req = control_q.state_q == ST_QPARAM_REQ;
    mem_request_input.lut_preload = control_q.state_q == ST_QACT_LUT_PRELOAD;
    mem_request_input.lut_preload_outstanding = control_q.qact_lut_preload_outstanding_q;
    mem_request_input.qparam_addr = control_q.qparam_addr_q[19:0];
    mem_request_input.lut_table_addr = control_q.qparam_q[7][19:0];
    mem_request_input.lut_word = control_q.qact_lut_preload_word_q;
    mem_request_input.vlen_req = control_q.state_q == ST_VLEN_REQ;
    mem_request_input.vlen_addr = control_q.current_valid_length_addr_q[19:0];
    mem_request_input.mask_req = control_q.state_q == ST_MASK_REQ;
    mem_request_input.mask_addr = control_q.mask_addr_q[19:0];
    mem_request_input.src0_req = control_q.state_q == ST_SRC0_REQ;
    mem_request_input.src0_addr = control_q.src0_addr_q[19:0];
    mem_request_input.src0_dtype = src0_dtype;
    mem_request_input.src1_req = control_q.state_q == ST_SRC1_REQ;
    mem_request_input.src1_addr = control_q.src1_addr_q[19:0];
    mem_request_input.src1_dtype = src1_dtype;
    mem_request_input.src2_req = control_q.state_q == ST_SRC2_REQ;
    mem_request_input.src2_addr = control_q.src2_addr_q[19:0];
    mem_request_input.src2_dtype = src2_dtype;
    mem_request_input.write_req = control_q.state_q == ST_WRITE_REQ;
    mem_request_input.dst_addr = control_q.current_dst_addr_q;
    mem_request_input.packed_int4_defer = packed_int4_defer_write;
    mem_request_input.packed_int4_dst = packed_int4_dst;
    mem_request_input.dst_dtype = dst_dtype;
    mem_request_input.col_lsb = control_q.col_q[0];
    mem_request_input.int4_low_result = control_q.int4_low_result_q;
    mem_request_input.result = control_q.result_q[31:0];
    mem_request_input.response_wait =
      control_q.state_q == ST_VLEN_RSP || control_q.state_q == ST_QPARAM_RSP ||
      control_q.state_q == ST_MASK_RSP || control_q.state_q == ST_SRC0_RSP ||
      control_q.state_q == ST_SRC1_RSP || control_q.state_q == ST_SRC2_RSP ||
      control_q.state_q == ST_WRITE_RSP;
  end

  npu_complex_mem_request_encode u_mem_request_encode (
    .input_i(mem_request_input), .output_o(mem_request_output)
  );
  assign mem_req_valid_o = mem_request_output.valid;
  assign mem_req_write_o = mem_request_output.write;
  assign mem_req_kind_o = mem_request_output.kind;
  assign mem_req_addr_o = mem_request_output.addr;
  assign mem_req_dtype_o = mem_request_output.dtype;
  assign mem_req_value_o = mem_request_output.value;
  assign mem_rsp_ready_o = mem_request_output.response_ready;

  always_comb begin
    task_ready_o = (control_q.state_q == ST_IDLE);
    done_valid_o = (control_q.state_q == ST_DONE);
    done_status_o = control_q.status_q;
    done_fault_addr_o = control_q.fault_addr_q;
    done_progress_o = {{48{1'b0}}, control_q.progress_q};
  end

  // STAT square, raw integer multiply, and Q31 scaling run in disjoint
  // states. Load their operands into qleft/qright before reaching the shared
  // multiplier. This removes a state-controlled mux from both DSP inputs and
  // keeps the multiplier-to-register path within one pipeline stage.
  wire signed [62:0] qfull_product = 63'($signed(control_q.qleft_q) * $signed(control_q.qright_q));
  wire signed [31:0] qrounded =
    qadd_rounding_divide_by_pot(control_q.qhigh_q, control_q.qexponent_q);

  complex_admission_step_req_t admission_step_req;
  complex_admission_step_rsp_t admission_step_rsp;
  for (genvar index=0; index<=3; index++) begin : g_admission_fp_lane_sum_q
    assign admission_step_req.fp_lane_sum_q[index] = control_q.fp_lane_sum_q[index];
  end
  for (genvar index=0; index<=6; index++) begin : g_admission_qact_lut_cache_key_q
    assign admission_step_req.qact_lut_cache_key_q[index] = control_q.qact_lut_cache_key_q[index];
  end
  for (genvar index=0; index<=15; index++) begin : g_admission_qparam_q
    assign admission_step_req.qparam_q[index] = $signed(control_q.qparam_q[index]);
  end
  assign admission_step_req.causal_query_position_q = control_q.causal_query_position_q; assign admission_step_req.col_q = control_q.col_q; assign admission_step_req.current_valid_length_addr_q = control_q.current_valid_length_addr_q;
  assign admission_step_req.desc_fields = desc_fields; assign admission_step_req.desc_i = desc_i; assign admission_step_req.desc_q = desc_q;
  assign admission_step_req.dst_dtype = dst_dtype; assign admission_step_req.dst_row_addr_q = control_q.dst_row_addr_q; assign admission_step_req.fp_active_inverse_q = control_q.fp_active_inverse_q;
  assign admission_step_req.fp_row_inverse_q = control_q.fp_row_inverse_q; assign admission_step_req.fp_row_invstd_q = control_q.fp_row_invstd_q; assign admission_step_req.fp_row_max_q = control_q.fp_row_max_q;
  assign admission_step_req.fp_row_mean_q = control_q.fp_row_mean_q; assign admission_step_req.fp_row_sum_q = control_q.fp_row_sum_q; assign admission_step_req.fp_row_sumsq_q = control_q.fp_row_sumsq_q;
  assign admission_step_req.fp_src0_q = control_q.fp_src0_q; assign admission_step_req.fp_src1_q = control_q.fp_src1_q; assign admission_step_req.fp_src2_q = control_q.fp_src2_q;
  assign admission_step_req.fp_tmp0_q = control_q.fp_tmp0_q; assign admission_step_req.fp_tmp1_q = control_q.fp_tmp1_q; assign admission_step_req.fp_tmp2_q = control_q.fp_tmp2_q;
  assign admission_step_req.generic_softmax_mode = generic_softmax_mode; assign admission_step_req.generic_stat_mode = generic_stat_mode; assign admission_step_req.internal_fp32_enable = internal_fp32_enable;
  assign admission_step_req.mask_row_addr_q = control_q.mask_row_addr_q; assign admission_step_req.math_action_q = control_q.math_action_q; assign admission_step_req.math_force_zero_q = control_q.math_force_zero_q;
  assign admission_step_req.matrix_tiled_c_input = matrix_tiled_c_input; assign admission_step_req.mem_req_ready_i = mem_req_ready_i; assign admission_step_req.mem_req_valid_o = mem_req_valid_o;
  assign admission_step_req.mem_rsp_element_i = mem_rsp_element_i; assign admission_step_req.mem_rsp_status_i = mem_rsp_status_i; assign admission_step_req.mem_rsp_valid_i = mem_rsp_valid_i;
  assign admission_step_req.norm_source_cache_valid_q = control_q.norm_source_cache_valid_q; assign admission_step_req.opcode_i = opcode_i; assign admission_step_req.opcode_q = opcode_q;
  assign admission_step_req.phase_q = control_q.phase_q; assign admission_step_req.progress_q = control_q.progress_q; assign admission_step_req.qact_lut_build_active_q = control_q.qact_lut_build_active_q;
  assign admission_step_req.qact_lut_build_index_q = control_q.qact_lut_build_index_q; assign admission_step_req.qact_lut_cache_key_matches = qact_lut_cache_key_matches; assign admission_step_req.qact_lut_cache_params_addr_q = control_q.qact_lut_cache_params_addr_q;
  assign admission_step_req.qact_lut_cache_valid_q = control_q.qact_lut_cache_valid_q; assign admission_step_req.qact_lut_params = qact_lut_params; assign admission_step_req.qact_lut_preload_outstanding_q = control_q.qact_lut_preload_outstanding_q;
  assign admission_step_req.qact_lut_preload_word_q = control_q.qact_lut_preload_word_q; assign admission_step_req.qact_mode = qact_mode; assign admission_step_req.qadd_mode = qadd_mode;
  assign admission_step_req.qfp32_requant_mode = qfp32_requant_mode; assign admission_step_req.qmul_mode = qmul_mode; assign admission_step_req.qnorm_mode = qnorm_mode;
  assign admission_step_req.qparam_addr_q = control_q.qparam_addr_q; assign admission_step_req.qparam_index_q = control_q.qparam_index_q; assign admission_step_req.qparam_mode = qparam_mode;
  assign admission_step_req.qparam_validation_fail = qparam_validation_fail; assign admission_step_req.qrequant_mode = qrequant_mode; assign admission_step_req.qsoftmax_mode = qsoftmax_mode;
  assign admission_step_req.raw_fp32_norm = raw_fp32_norm; assign admission_step_req.rope_completed_q = control_q.rope_completed_q; assign admission_step_req.rope_enqueue_pending_q = control_q.rope_enqueue_pending_q;
  assign admission_step_req.rope_loading_done_q = control_q.rope_loading_done_q; assign admission_step_req.rope_submitted_q = control_q.rope_submitted_q; assign admission_step_req.row_key_length_q = control_q.row_key_length_q;
  assign admission_step_req.row_q = control_q.row_q; assign admission_step_req.slice_active_q = control_q.slice_active_q; assign admission_step_req.slice_argmax_fp32_q = control_q.slice_argmax_fp32_q;
  assign admission_step_req.slice_argmax_tiled_c_q = control_q.slice_argmax_tiled_c_q; assign admission_step_req.slice_dtype_tuple_q = control_q.slice_dtype_tuple_q; assign admission_step_req.slice_function_q = control_q.slice_function_q;
  assign admission_step_req.slice_mode = slice_mode; assign admission_step_req.slice_opcode_q = control_q.slice_opcode_q; assign admission_step_req.slice_output_count_q = control_q.slice_output_count_q;
  assign admission_step_req.slice_phase_count_q = control_q.slice_phase_count_q; assign admission_step_req.slice_phase_q = control_q.slice_phase_q; assign admission_step_req.slice_qparams_addr_q = control_q.slice_qparams_addr_q;
  assign admission_step_req.slice_role_final = slice_role_final; assign admission_step_req.slice_role_phase = slice_role_phase; assign admission_step_req.slice_total_count_q = control_q.slice_total_count_q;
  assign admission_step_req.src0_dtype = src0_dtype; assign admission_step_req.src0_row_addr_q = control_q.src0_row_addr_q; assign admission_step_req.src1_dtype = src1_dtype;
  assign admission_step_req.src1_row_addr_q = control_q.src1_row_addr_q; assign admission_step_req.src2_dtype = src2_dtype; assign admission_step_req.src2_row_addr_q = control_q.src2_row_addr_q;
  assign admission_step_req.stat_argmax_index_q = control_q.stat_argmax_index_q; assign admission_step_req.stat_dst_addr_q = control_q.stat_dst_addr_q; assign admission_step_req.stat_max_q = control_q.stat_max_q;
  assign admission_step_req.stat_sum_q = control_q.stat_sum_q; assign admission_step_req.stat_sumsq_overflow_q = control_q.stat_sumsq_overflow_q; assign admission_step_req.stat_sumsq_q = control_q.stat_sumsq_q;
  assign admission_step_req.state_q = control_q.state_q; assign admission_step_req.task_valid_i = task_valid_i; assign admission_step_req.valid_length_row_addr_q = control_q.valid_length_row_addr_q;
  assign admission_step_req.valid_seen_q = control_q.valid_seen_q; assign admission_step_req.validation_rsp = validation_rsp;
  npu_complex_control_admission_step u_admission_step (.req_i(admission_step_req), .rsp_o(admission_step_rsp));

  complex_load_step_req_t load_step_req;
  complex_load_step_rsp_t load_step_rsp;
  assign load_step_req.col_q = control_q.col_q; assign load_step_req.current_dst_addr = current_dst_addr; assign load_step_req.current_dst_addr_q = control_q.current_dst_addr_q;
  assign load_step_req.current_valid_length_addr_q = control_q.current_valid_length_addr_q; assign load_step_req.derived_mask_valid = derived_mask_valid; assign load_step_req.derived_mask_valid_q = control_q.derived_mask_valid_q;
  assign load_step_req.desc_fields = desc_fields; assign load_step_req.dst_row_addr_q = control_q.dst_row_addr_q; assign load_step_req.generic_softmax_mode = generic_softmax_mode;
  assign load_step_req.layer_norm_mode = layer_norm_mode; assign load_step_req.mask_addr = mask_addr; assign load_step_req.mask_addr_q = control_q.mask_addr_q;
  assign load_step_req.mem_req_ready_i = mem_req_ready_i; assign load_step_req.mem_rsp_element_i = mem_rsp_element_i; assign load_step_req.mem_rsp_mask_nonzero_i = mem_rsp_mask_nonzero_i;
  assign load_step_req.mem_rsp_status_i = mem_rsp_status_i; assign load_step_req.mem_rsp_valid_i = mem_rsp_valid_i; assign load_step_req.norm_source_cache_mode = norm_source_cache_mode;
  assign load_step_req.opcode_q = opcode_q; assign load_step_req.phase_q = control_q.phase_q; assign load_step_req.qleft_q = control_q.qleft_q;
  assign load_step_req.qright_q = control_q.qright_q; assign load_step_req.result_q = control_q.result_q; assign load_step_req.rope_cos_addr = rope_cos_addr;
  assign load_step_req.rope_cos_q = control_q.rope_cos_q; assign load_step_req.rope_dst_first_addr = rope_dst_first_addr; assign load_step_req.rope_dst_second_addr = rope_dst_second_addr;
  assign load_step_req.rope_enqueue_pending_q = control_q.rope_enqueue_pending_q; assign load_step_req.rope_half = rope_half; assign load_step_req.rope_loading_done_q = control_q.rope_loading_done_q;
  assign load_step_req.rope_output1_addr_q = control_q.rope_output1_addr_q; assign load_step_req.rope_output1_q = control_q.rope_output1_q; assign load_step_req.rope_read_step_q = control_q.rope_read_step_q;
  assign load_step_req.rope_req_ready_i = rope_req_ready_i; assign load_step_req.rope_rsp_dst0_addr_i = rope_rsp_dst0_addr_i; assign load_step_req.rope_rsp_dst1_addr_i = rope_rsp_dst1_addr_i;
  assign load_step_req.rope_rsp_valid_i = rope_rsp_valid_i; assign load_step_req.rope_sin_addr = rope_sin_addr; assign load_step_req.rope_sin_q = control_q.rope_sin_q;
  assign load_step_req.rope_src0_first_addr = rope_src0_first_addr; assign load_step_req.rope_src0_second_addr = rope_src0_second_addr; assign load_step_req.rope_submitted_q = control_q.rope_submitted_q;
  assign load_step_req.rope_write_second_q = control_q.rope_write_second_q; assign load_step_req.rope_x0_q = control_q.rope_x0_q; assign load_step_req.rope_x1_q = control_q.rope_x1_q;
  assign load_step_req.rope_y0_i = rope_y0_i; assign load_step_req.rope_y1_i = rope_y1_i; assign load_step_req.row_key_length_q = control_q.row_key_length_q;
  assign load_step_req.row_q = control_q.row_q; assign load_step_req.src0_addr = src0_addr; assign load_step_req.src0_addr_q = control_q.src0_addr_q;
  assign load_step_req.src0_dtype = src0_dtype; assign load_step_req.src0_row_addr_q = control_q.src0_row_addr_q; assign load_step_req.src0_value_q = src0_value_q;
  assign load_step_req.src1_addr = src1_addr; assign load_step_req.src1_addr_q = control_q.src1_addr_q; assign load_step_req.src1_dtype = src1_dtype;
  assign load_step_req.src1_row_addr_q = control_q.src1_row_addr_q; assign load_step_req.src1_value_q = src1_value_q; assign load_step_req.src2_addr = src2_addr;
  assign load_step_req.src2_addr_q = control_q.src2_addr_q; assign load_step_req.src2_dtype = src2_dtype; assign load_step_req.stat_square_operand = stat_square_operand;
  assign load_step_req.state_q = control_q.state_q;
  npu_complex_control_load_step u_load_step (.req_i(load_step_req), .rsp_o(load_step_rsp));

  complex_compute_step_req_t compute_step_req;
  complex_compute_step_rsp_t compute_step_rsp;
  for (genvar index=0; index<=15; index++) begin : g_compute_qparam_q
    assign compute_step_req.qparam_q[index] = $signed(control_q.qparam_q[index]);
  end
  assign compute_step_req.function_code = compute_function_q;
  assign compute_step_req.active_columns = active_columns; assign compute_step_req.col_q = control_q.col_q; assign compute_step_req.current_dst_addr_q = control_q.current_dst_addr_q;
  assign compute_step_req.desc_fields = desc_fields; assign compute_step_req.fp_row_max_q = control_q.fp_row_max_q; assign compute_step_req.fp_src0_q = control_q.fp_src0_q;
  assign compute_step_req.fp_src1_q = control_q.fp_src1_q; assign compute_step_req.fp_src2_q = control_q.fp_src2_q; assign compute_step_req.fp_tmp0_q = control_q.fp_tmp0_q;
  assign compute_step_req.internal_fp32_enable = internal_fp32_enable; assign compute_step_req.layer_norm_mode = layer_norm_mode; assign compute_step_req.math_action_q = control_q.math_action_q;
  assign compute_step_req.math_force_zero_q = control_q.math_force_zero_q; assign compute_step_req.phase_q = control_q.phase_q; assign compute_step_req.qact_lut_lookup_active = qact_lut_lookup_active;
  assign compute_step_req.qact_lut_scalar_value = qact_lut_scalar_value; assign compute_step_req.qadd_mode = qadd_mode; assign compute_step_req.qexponent_q = control_q.qexponent_q;
  assign compute_step_req.qfp32_requant_mode = qfp32_requant_mode; assign compute_step_req.qfull_product = qfull_product; assign compute_step_req.qhigh_increment_q = control_q.qhigh_increment_q;
  assign compute_step_req.qhigh_q = control_q.qhigh_q; assign compute_step_req.qleft_q = control_q.qleft_q; assign compute_step_req.qmax_q = control_q.qmax_q;
  assign compute_step_req.qmin_q = control_q.qmin_q; assign compute_step_req.qmul_mode = qmul_mode; assign compute_step_req.qoffset_q = control_q.qoffset_q;
  assign compute_step_req.qoutput_q = control_q.qoutput_q; assign compute_step_req.qraw_q = control_q.qraw_q; assign compute_step_req.qrequant_mode = qrequant_mode;
  assign compute_step_req.qright_q = control_q.qright_q; assign compute_step_req.qrounded = qrounded; assign compute_step_req.qstep_q = control_q.qstep_q;
  assign compute_step_req.qvalue0_q = control_q.qvalue0_q; assign compute_step_req.qvalue1_q = control_q.qvalue1_q; assign compute_step_req.raw_fp32_norm = raw_fp32_norm;
  assign compute_step_req.result_q = control_q.result_q; assign compute_step_req.slice_mode = slice_mode; assign compute_step_req.slice_role_final = slice_role_final;
  assign compute_step_req.slice_total_count_q = control_q.slice_total_count_q; assign compute_step_req.src0_addr_q = control_q.src0_addr_q; assign compute_step_req.src0_stat_value = src0_stat_value;
  assign compute_step_req.src0_value_q = src0_value_q; assign compute_step_req.src1_value_q = src1_value_q; assign compute_step_req.src2_value_q = src2_value_q;
  assign compute_step_req.stat_argmax_index_q = control_q.stat_argmax_index_q; assign compute_step_req.stat_dst_addr_q = control_q.stat_dst_addr_q; assign compute_step_req.stat_max_q = control_q.stat_max_q;
  assign compute_step_req.stat_square_last_q = control_q.stat_square_last_q; assign compute_step_req.stat_square_operand = stat_square_operand; assign compute_step_req.stat_square_overflow_mode_q = control_q.stat_square_overflow_mode_q;
  assign compute_step_req.stat_square_q = control_q.stat_square_q; assign compute_step_req.stat_sum_q = control_q.stat_sum_q; assign compute_step_req.stat_sumsq_overflow_q = control_q.stat_sumsq_overflow_q;
  assign compute_step_req.stat_sumsq_q = control_q.stat_sumsq_q; assign compute_step_req.state_q = control_q.state_q;
  npu_complex_control_compute_step u_compute_step (.req_i(compute_step_req), .rsp_o(compute_step_rsp));

  complex_math_step_req_t math_step_req;
  complex_math_step_rsp_t math_step_rsp;
  for (genvar index=0; index<=3; index++) begin : g_math_fp_lane_sum_q
    assign math_step_req.fp_lane_sum_q[index] = control_q.fp_lane_sum_q[index];
  end
  for (genvar index=0; index<=6; index++) begin : g_math_qact_lut_cache_key_q
    assign math_step_req.qact_lut_cache_key_q[index] = control_q.qact_lut_cache_key_q[index];
  end
  for (genvar index=0; index<=15; index++) begin : g_math_qparam_q
    assign math_step_req.qparam_q[index] = $signed(control_q.qparam_q[index]);
  end
  assign math_step_req.col_q = control_q.col_q; assign math_step_req.current_dst_addr_q = control_q.current_dst_addr_q; assign math_step_req.desc_fields = desc_fields;
  assign math_step_req.dst_dtype = dst_dtype; assign math_step_req.f2i_dst_addr_q = control_q.f2i_dst_addr_q; assign math_step_req.f2i_dst_dtype_q = control_q.f2i_dst_dtype_q;
  assign math_step_req.f2i_exceptional = f2i_exceptional; assign math_step_req.f2i_overflow_mode_q = control_q.f2i_overflow_mode_q; assign math_step_req.f2i_phase_q = control_q.f2i_phase_q;
  assign math_step_req.f2i_valid = f2i_valid; assign math_step_req.f2i_value = f2i_value; assign math_step_req.fp_active_inverse_q = control_q.fp_active_inverse_q;
  assign math_step_req.fp_row_inverse_q = control_q.fp_row_inverse_q; assign math_step_req.fp_row_invstd_q = control_q.fp_row_invstd_q; assign math_step_req.fp_row_max_q = control_q.fp_row_max_q;
  assign math_step_req.fp_row_mean_q = control_q.fp_row_mean_q; assign math_step_req.fp_row_sum_q = control_q.fp_row_sum_q; assign math_step_req.fp_row_sumsq_q = control_q.fp_row_sumsq_q;
  assign math_step_req.fp_src0_q = control_q.fp_src0_q; assign math_step_req.fp_src1_q = control_q.fp_src1_q; assign math_step_req.fp_src2_q = control_q.fp_src2_q;
  assign math_step_req.fp_tmp0_q = control_q.fp_tmp0_q; assign math_step_req.fp_tmp1_q = control_q.fp_tmp1_q; assign math_step_req.fp_tmp2_q = control_q.fp_tmp2_q;
  assign math_step_req.layer_norm_mode = layer_norm_mode; assign math_step_req.math_action_q = control_q.math_action_q; assign math_step_req.math_force_zero_q = control_q.math_force_zero_q;
  assign math_step_req.math_req_ready = math_req_ready; assign math_step_req.math_rsp_result = math_rsp_result; assign math_step_req.math_rsp_valid = math_rsp_valid;
  assign math_step_req.opcode_q = opcode_q; assign math_step_req.phase_q = control_q.phase_q; assign math_step_req.qact_lut_build_active_q = control_q.qact_lut_build_active_q;
  assign math_step_req.qact_lut_build_index_q = control_q.qact_lut_build_index_q; assign math_step_req.qact_lut_cache_params_addr_q = control_q.qact_lut_cache_params_addr_q; assign math_step_req.qact_lut_cache_valid_q = control_q.qact_lut_cache_valid_q;
  assign math_step_req.qfp32_activation_max = qfp32_activation_max; assign math_step_req.qfp32_activation_min = qfp32_activation_min; assign math_step_req.qfp32_recip_scale_q = control_q.qfp32_recip_scale_q;
  assign math_step_req.qfp32_requant_mode = qfp32_requant_mode; assign math_step_req.raw_fp32_norm = raw_fp32_norm; assign math_step_req.result_q = control_q.result_q;
  assign math_step_req.slice_lane_index = slice_lane_index; assign math_step_req.slice_mode = slice_mode; assign math_step_req.slice_output_count_q = control_q.slice_output_count_q;
  assign math_step_req.slice_phase_count_q = control_q.slice_phase_count_q; assign math_step_req.slice_phase_q = control_q.slice_phase_q; assign math_step_req.state_q = control_q.state_q;
  assign math_step_req.valid_seen_q = control_q.valid_seen_q;
  npu_complex_control_math_step u_math_step (.req_i(math_step_req), .rsp_o(math_step_rsp));

  complex_retire_step_req_t retire_step_req;
  complex_retire_step_rsp_t retire_step_rsp;
  for (genvar index=0; index<=3; index++) begin : g_retire_fp_lane_sum_q
    assign retire_step_req.fp_lane_sum_q[index] = control_q.fp_lane_sum_q[index];
  end
  assign retire_step_req.active_columns = active_columns; assign retire_step_req.causal_query_position_q = control_q.causal_query_position_q; assign retire_step_req.col_q = control_q.col_q;
  assign retire_step_req.current_dst_addr_q = control_q.current_dst_addr_q; assign retire_step_req.desc_fields = desc_fields; assign retire_step_req.done_ready_i = done_ready_i;
  assign retire_step_req.dst_row_addr_q = control_q.dst_row_addr_q; assign retire_step_req.fault_addr_q = control_q.fault_addr_q; assign retire_step_req.fp_row_sum_q = control_q.fp_row_sum_q;
  assign retire_step_req.fp_row_sumsq_q = control_q.fp_row_sumsq_q; assign retire_step_req.fp_tmp2_q = control_q.fp_tmp2_q; assign retire_step_req.int4_low_result_q = control_q.int4_low_result_q;
  assign retire_step_req.layer_norm_mode = layer_norm_mode; assign retire_step_req.mask_row_addr_q = control_q.mask_row_addr_q; assign retire_step_req.math_action_q = control_q.math_action_q;
  assign retire_step_req.mem_req_ready_i = mem_req_ready_i; assign retire_step_req.mem_rsp_status_i = mem_rsp_status_i; assign retire_step_req.mem_rsp_valid_i = mem_rsp_valid_i;
  assign retire_step_req.norm_source_cache_valid_q = control_q.norm_source_cache_valid_q; assign retire_step_req.opcode_q = opcode_q; assign retire_step_req.packed_int4_defer_write = packed_int4_defer_write;
  assign retire_step_req.packed_int4_dst = packed_int4_dst; assign retire_step_req.phase_q = control_q.phase_q; assign retire_step_req.progress_q = control_q.progress_q;
  assign retire_step_req.result_q = control_q.result_q; assign retire_step_req.rope_completed_q = control_q.rope_completed_q; assign retire_step_req.rope_enqueue_pending_q = control_q.rope_enqueue_pending_q;
  assign retire_step_req.rope_loading_done_q = control_q.rope_loading_done_q; assign retire_step_req.rope_output1_addr_q = control_q.rope_output1_addr_q; assign retire_step_req.rope_output1_q = control_q.rope_output1_q;
  assign retire_step_req.rope_rsp_valid_i = rope_rsp_valid_i; assign retire_step_req.rope_submitted_q = control_q.rope_submitted_q; assign retire_step_req.rope_write_second_q = control_q.rope_write_second_q;
  assign retire_step_req.row_q = control_q.row_q; assign retire_step_req.slice_active_q = control_q.slice_active_q; assign retire_step_req.slice_mode = slice_mode;
  assign retire_step_req.slice_output_count_q = control_q.slice_output_count_q; assign retire_step_req.slice_phase_count_q = control_q.slice_phase_count_q; assign retire_step_req.slice_phase_q = control_q.slice_phase_q;
  assign retire_step_req.slice_role_final = slice_role_final; assign retire_step_req.slice_total_count_q = control_q.slice_total_count_q; assign retire_step_req.src0_dtype = src0_dtype;
  assign retire_step_req.src0_row_addr_q = control_q.src0_row_addr_q; assign retire_step_req.src1_row_addr_q = control_q.src1_row_addr_q; assign retire_step_req.src2_row_addr_q = control_q.src2_row_addr_q;
  assign retire_step_req.stat_dst_addr_q = control_q.stat_dst_addr_q; assign retire_step_req.state_q = control_q.state_q; assign retire_step_req.status_q = control_q.status_q;
  assign retire_step_req.valid_length_row_addr_q = control_q.valid_length_row_addr_q; assign retire_step_req.valid_seen_q = control_q.valid_seen_q;
  npu_complex_control_retire_step u_retire_step (.req_i(retire_step_req), .rsp_o(retire_step_rsp));

  // 单一寄存器组保持任务状态；按状态选择一个阶段的更新，默认保持原值。
  always_comb begin
    control_d.math_action_q = control_q.math_action_q;
    control_d.qfp32_recip_scale_q = control_q.qfp32_recip_scale_q;
    control_d.state_q = control_q.state_q;
    control_d.math_force_zero_q = control_q.math_force_zero_q;
    // Status and fault address are only architecturally observed in ST_DONE.
    // Defaulting them removes a 48-bit feedback input from the large error
    // mux; ST_DONE explicitly retains the completed record under backpressure.
    control_d.status_q = NPU_STATUS_SUCCESS;
    control_d.fault_addr_q = 48'd0;
    control_d.row_q = control_q.row_q;
    control_d.col_q = control_q.col_q;
    control_d.src0_row_addr_q = control_q.src0_row_addr_q;
    control_d.src1_row_addr_q = control_q.src1_row_addr_q;
    control_d.src2_row_addr_q = control_q.src2_row_addr_q;
    control_d.dst_row_addr_q = control_q.dst_row_addr_q;
    control_d.mask_row_addr_q = control_q.mask_row_addr_q;
    control_d.valid_length_row_addr_q = control_q.valid_length_row_addr_q;
    control_d.causal_query_position_q = control_q.causal_query_position_q;
    control_d.stat_dst_addr_q = control_q.stat_dst_addr_q;
    control_d.phase_q = control_q.phase_q;
    control_d.progress_q = control_q.progress_q;
    control_d.qparam_index_q = control_q.qparam_index_q;
    control_d.qparam_addr_q = control_q.qparam_addr_q;
    control_d.qact_lut_build_active_q = control_q.qact_lut_build_active_q;
    control_d.qact_lut_build_index_q = control_q.qact_lut_build_index_q;
    control_d.qact_lut_preload_word_q = control_q.qact_lut_preload_word_q;
    control_d.qact_lut_preload_outstanding_q = control_q.qact_lut_preload_outstanding_q;
    control_d.qact_lut_cache_valid_q = control_q.qact_lut_cache_valid_q;
    control_d.qact_lut_cache_params_addr_q = control_q.qact_lut_cache_params_addr_q;
    for (int index = 0; index < 7; index++)
      control_d.qact_lut_cache_key_q[index] = control_q.qact_lut_cache_key_q[index];
    qact_lut_store_d = 1'b0;
    qact_lut_store_index_d = 8'd0;
    qact_lut_store_value_d = 8'd0;
    control_d.src0_addr_q = control_q.src0_addr_q;
    control_d.src1_addr_q = control_q.src1_addr_q;
    control_d.src2_addr_q = control_q.src2_addr_q;
    control_d.current_dst_addr_q = control_q.current_dst_addr_q;
    control_d.mask_addr_q = control_q.mask_addr_q;
    control_d.current_valid_length_addr_q = control_q.current_valid_length_addr_q;
    control_d.derived_mask_valid_q = control_q.derived_mask_valid_q;
    control_d.desc_storage_q = desc_q;
    control_d.opcode_storage_q = opcode_q;
    for (int index = 0; index < 16; index++) control_d.qparam_q[index] = $signed(control_q.qparam_q[index]);
    control_d.valid_seen_q = control_q.valid_seen_q;
    control_d.stat_sum_q = control_q.stat_sum_q;
    control_d.stat_sumsq_q = control_q.stat_sumsq_q;
    control_d.stat_max_q = control_q.stat_max_q;
    control_d.stat_argmax_index_q = control_q.stat_argmax_index_q;
    control_d.stat_sumsq_overflow_q = control_q.stat_sumsq_overflow_q;
    control_d.fp_row_sum_q = control_q.fp_row_sum_q;
    control_d.fp_row_sumsq_q = control_q.fp_row_sumsq_q;
    for (int index = 0; index < 4; index++) control_d.fp_lane_sum_q[index] = control_q.fp_lane_sum_q[index];
    control_d.fp_row_max_q = control_q.fp_row_max_q;
    control_d.fp_row_mean_q = control_q.fp_row_mean_q;
    control_d.fp_row_invstd_q = control_q.fp_row_invstd_q;
    control_d.fp_row_inverse_q = control_q.fp_row_inverse_q;
    control_d.slice_active_q = control_q.slice_active_q;
    control_d.slice_opcode_q = control_q.slice_opcode_q;
    control_d.slice_function_q = control_q.slice_function_q;
    control_d.slice_dtype_tuple_q = control_q.slice_dtype_tuple_q;
    control_d.slice_argmax_fp32_q = control_q.slice_argmax_fp32_q;
    control_d.slice_argmax_tiled_c_q = control_q.slice_argmax_tiled_c_q;
    control_d.slice_qparams_addr_q = control_q.slice_qparams_addr_q;
    control_d.slice_phase_q = control_q.slice_phase_q;
    control_d.slice_total_count_q = control_q.slice_total_count_q;
    control_d.slice_phase_count_q = control_q.slice_phase_count_q;
    control_d.slice_output_count_q = control_q.slice_output_count_q;
    control_d.norm_source_cache_valid_q = control_q.norm_source_cache_valid_q;
    control_d.fp_src0_q = control_q.fp_src0_q;
    control_d.fp_src1_q = control_q.fp_src1_q;
    control_d.fp_src2_q = control_q.fp_src2_q;
    control_d.fp_active_inverse_q = control_q.fp_active_inverse_q;
    control_d.fp_tmp0_q = control_q.fp_tmp0_q;
    control_d.fp_tmp1_q = control_q.fp_tmp1_q;
    control_d.fp_tmp2_q = control_q.fp_tmp2_q;
    control_d.row_key_length_q = control_q.row_key_length_q;
    control_d.result_q = control_q.result_q;
    control_d.int4_low_result_q = control_q.int4_low_result_q;
    control_d.rope_read_step_q = control_q.rope_read_step_q;
    control_d.rope_write_second_q = control_q.rope_write_second_q;
    control_d.rope_loading_done_q = control_q.rope_loading_done_q;
    control_d.rope_enqueue_pending_q = control_q.rope_enqueue_pending_q;
    control_d.rope_submitted_q = control_q.rope_submitted_q;
    control_d.rope_completed_q = control_q.rope_completed_q;
    control_d.rope_x0_q = control_q.rope_x0_q;
    control_d.rope_x1_q = control_q.rope_x1_q;
    control_d.rope_cos_q = control_q.rope_cos_q;
    control_d.rope_sin_q = control_q.rope_sin_q;
    control_d.rope_output1_q = control_q.rope_output1_q;
    control_d.rope_output1_addr_q = control_q.rope_output1_addr_q;
    control_d.qvalue0_q = control_q.qvalue0_q;
    control_d.qvalue1_q = control_q.qvalue1_q;
    control_d.qstep_q = control_q.qstep_q;
    control_d.qraw_q = control_q.qraw_q;
    control_d.qoffset_q = control_q.qoffset_q;
    control_d.qmin_q = control_q.qmin_q;
    control_d.qmax_q = control_q.qmax_q;
    control_d.qleft_q = control_q.qleft_q;
    control_d.qright_q = control_q.qright_q;
    control_d.qexponent_q = control_q.qexponent_q;

    control_d.qhigh_q = control_q.qhigh_q;
    control_d.qhigh_increment_q = control_q.qhigh_increment_q;

    control_d.qoutput_q = control_q.qoutput_q;
    control_d.stat_square_q = control_q.stat_square_q;
    control_d.stat_square_last_q = control_q.stat_square_last_q;
    control_d.stat_square_overflow_mode_q = control_q.stat_square_overflow_mode_q;
    control_d.f2i_dst_dtype_q = control_q.f2i_dst_dtype_q;
    control_d.f2i_overflow_mode_q = control_q.f2i_overflow_mode_q;
    control_d.f2i_phase_q = control_q.f2i_phase_q;
    control_d.f2i_dst_addr_q = control_q.f2i_dst_addr_q;
    case (control_q.state_q)
      ST_IDLE, ST_CHECK, ST_CHECK_FUNCTION, ST_CHECK_MISC, ST_CHECK_ADDR, ST_CHECK_MODE, ST_CHECK_SLICE, ST_QPARAM_REQ, ST_QPARAM_RSP, ST_QPARAM_CHECK, ST_QPARAM_CHECK_ACT, ST_QPARAM_ACT_CACHE, ST_QACT_LUT_PRELOAD, ST_QPARAM_CHECK_ADD, ST_QPARAM_CHECK_NORM, ST_ROW_INIT: begin
        for (int index=0; index<=3; index++) control_d.fp_lane_sum_q[index] = admission_step_rsp.fp_lane_sum_d[index];
        for (int index=0; index<=6; index++) control_d.qact_lut_cache_key_q[index] = admission_step_rsp.qact_lut_cache_key_d[index];
        for (int index=0; index<=15; index++) control_d.qparam_q[index] = admission_step_rsp.qparam_d[index];
        control_d.causal_query_position_q = admission_step_rsp.causal_query_position_d; control_d.col_q = admission_step_rsp.col_d; control_d.current_valid_length_addr_q = admission_step_rsp.current_valid_length_addr_d;
        control_d.desc_storage_q = admission_step_rsp.desc_d; control_d.dst_row_addr_q = admission_step_rsp.dst_row_addr_d; control_d.fault_addr_q = admission_step_rsp.fault_addr_d;
        control_d.fp_active_inverse_q = admission_step_rsp.fp_active_inverse_d; control_d.fp_row_inverse_q = admission_step_rsp.fp_row_inverse_d; control_d.fp_row_invstd_q = admission_step_rsp.fp_row_invstd_d;
        control_d.fp_row_max_q = admission_step_rsp.fp_row_max_d; control_d.fp_row_mean_q = admission_step_rsp.fp_row_mean_d; control_d.fp_row_sum_q = admission_step_rsp.fp_row_sum_d;
        control_d.fp_row_sumsq_q = admission_step_rsp.fp_row_sumsq_d; control_d.fp_src0_q = admission_step_rsp.fp_src0_d; control_d.fp_src1_q = admission_step_rsp.fp_src1_d;
        control_d.fp_src2_q = admission_step_rsp.fp_src2_d; control_d.fp_tmp0_q = admission_step_rsp.fp_tmp0_d; control_d.fp_tmp1_q = admission_step_rsp.fp_tmp1_d;
        control_d.fp_tmp2_q = admission_step_rsp.fp_tmp2_d; control_d.mask_row_addr_q = admission_step_rsp.mask_row_addr_d; control_d.math_action_q = admission_step_rsp.math_action_d;
        control_d.math_force_zero_q = admission_step_rsp.math_force_zero_d; control_d.norm_source_cache_valid_q = admission_step_rsp.norm_source_cache_valid_d; control_d.opcode_storage_q = admission_step_rsp.opcode_d;
        control_d.phase_q = admission_step_rsp.phase_d; control_d.progress_q = admission_step_rsp.progress_d; control_d.qact_lut_build_active_q = admission_step_rsp.qact_lut_build_active_d;
        control_d.qact_lut_build_index_q = admission_step_rsp.qact_lut_build_index_d; control_d.qact_lut_cache_params_addr_q = admission_step_rsp.qact_lut_cache_params_addr_d; control_d.qact_lut_cache_valid_q = admission_step_rsp.qact_lut_cache_valid_d;
        control_d.qact_lut_preload_outstanding_q = admission_step_rsp.qact_lut_preload_outstanding_d; control_d.qact_lut_preload_word_q = admission_step_rsp.qact_lut_preload_word_d; control_d.qparam_addr_q = admission_step_rsp.qparam_addr_d;
        control_d.qparam_index_q = admission_step_rsp.qparam_index_d; control_d.rope_completed_q = admission_step_rsp.rope_completed_d; control_d.rope_enqueue_pending_q = admission_step_rsp.rope_enqueue_pending_d;
        control_d.rope_loading_done_q = admission_step_rsp.rope_loading_done_d; control_d.rope_submitted_q = admission_step_rsp.rope_submitted_d; control_d.row_q = admission_step_rsp.row_d;
        control_d.row_key_length_q = admission_step_rsp.row_key_length_d; control_d.slice_active_q = admission_step_rsp.slice_active_d; control_d.slice_argmax_fp32_q = admission_step_rsp.slice_argmax_fp32_d;
        control_d.slice_argmax_tiled_c_q = admission_step_rsp.slice_argmax_tiled_c_d; control_d.slice_dtype_tuple_q = admission_step_rsp.slice_dtype_tuple_d; control_d.slice_function_q = admission_step_rsp.slice_function_d;
        control_d.slice_opcode_q = admission_step_rsp.slice_opcode_d; control_d.slice_output_count_q = admission_step_rsp.slice_output_count_d; control_d.slice_phase_count_q = admission_step_rsp.slice_phase_count_d;
        control_d.slice_phase_q = admission_step_rsp.slice_phase_d; control_d.slice_qparams_addr_q = admission_step_rsp.slice_qparams_addr_d; control_d.slice_total_count_q = admission_step_rsp.slice_total_count_d;
        control_d.src0_row_addr_q = admission_step_rsp.src0_row_addr_d; control_d.src1_row_addr_q = admission_step_rsp.src1_row_addr_d; control_d.src2_row_addr_q = admission_step_rsp.src2_row_addr_d;
        control_d.stat_argmax_index_q = admission_step_rsp.stat_argmax_index_d; control_d.stat_dst_addr_q = admission_step_rsp.stat_dst_addr_d; control_d.stat_max_q = admission_step_rsp.stat_max_d;
        control_d.stat_sum_q = admission_step_rsp.stat_sum_d; control_d.stat_sumsq_q = admission_step_rsp.stat_sumsq_d; control_d.stat_sumsq_overflow_q = admission_step_rsp.stat_sumsq_overflow_d;
        control_d.state_q = admission_step_rsp.state_d; control_d.status_q = admission_step_rsp.status_d; control_d.valid_length_row_addr_q = admission_step_rsp.valid_length_row_addr_d;
        control_d.valid_seen_q = admission_step_rsp.valid_seen_d;
      end
      ST_VLEN_CHECK, ST_VLEN_REQ, ST_VLEN_RSP, ST_ELEMENT_BEGIN, ST_ADDR_PREP, ST_MASK_REQ, ST_MASK_RSP, ST_SRC0_REQ, ST_SRC0_RSP, ST_SRC1_REQ, ST_SRC1_RSP, ST_SRC2_REQ, ST_SRC2_RSP, ST_ROPE_CAPTURE, ST_ROPE_ENQUEUE, ST_ROPE_RESULT: begin
        control_d.col_q = load_step_rsp.col_d; control_d.current_dst_addr_q = load_step_rsp.current_dst_addr_d; control_d.derived_mask_valid_q = load_step_rsp.derived_mask_valid_d;
        control_d.dst_row_addr_q = load_step_rsp.dst_row_addr_d; control_d.fault_addr_q = load_step_rsp.fault_addr_d; control_d.mask_addr_q = load_step_rsp.mask_addr_d;
        control_d.qleft_q = load_step_rsp.qleft_d; control_d.qright_q = load_step_rsp.qright_d; control_d.result_q = load_step_rsp.result_d;
        control_d.rope_cos_q = load_step_rsp.rope_cos_d; control_d.rope_enqueue_pending_q = load_step_rsp.rope_enqueue_pending_d; control_d.rope_loading_done_q = load_step_rsp.rope_loading_done_d;
        control_d.rope_output1_addr_q = load_step_rsp.rope_output1_addr_d; control_d.rope_output1_q = load_step_rsp.rope_output1_d; control_d.rope_read_step_q = load_step_rsp.rope_read_step_d;
        control_d.rope_sin_q = load_step_rsp.rope_sin_d; control_d.rope_submitted_q = load_step_rsp.rope_submitted_d; control_d.rope_write_second_q = load_step_rsp.rope_write_second_d;
        control_d.rope_x0_q = load_step_rsp.rope_x0_d; control_d.rope_x1_q = load_step_rsp.rope_x1_d; control_d.row_q = load_step_rsp.row_d;
        control_d.row_key_length_q = load_step_rsp.row_key_length_d; control_d.src0_addr_q = load_step_rsp.src0_addr_d; control_d.src0_row_addr_q = load_step_rsp.src0_row_addr_d;
        control_d.src1_addr_q = load_step_rsp.src1_addr_d; control_d.src1_row_addr_q = load_step_rsp.src1_row_addr_d; control_d.src2_addr_q = load_step_rsp.src2_addr_d;
        control_d.state_q = load_step_rsp.state_d; control_d.status_q = load_step_rsp.status_d;
      end
      ST_COMPUTE, ST_STAT_FINISH, ST_QPREP, ST_QMULT, ST_QHIGH_INCREMENT, ST_QROUND, ST_QCLAMP, ST_STAT_SQUARE, ST_STAT_ACCUM: begin
        control_d.current_dst_addr_q = compute_step_rsp.current_dst_addr_d; control_d.fault_addr_q = compute_step_rsp.fault_addr_d; control_d.fp_row_max_q = compute_step_rsp.fp_row_max_d;
        control_d.fp_src0_q = compute_step_rsp.fp_src0_d; control_d.fp_src1_q = compute_step_rsp.fp_src1_d; control_d.fp_src2_q = compute_step_rsp.fp_src2_d;
        control_d.fp_tmp0_q = compute_step_rsp.fp_tmp0_d; control_d.math_action_q = compute_step_rsp.math_action_d; control_d.math_force_zero_q = compute_step_rsp.math_force_zero_d;
        control_d.phase_q = compute_step_rsp.phase_d; control_d.qexponent_q = compute_step_rsp.qexponent_d; control_d.qhigh_q = compute_step_rsp.qhigh_d;
        control_d.qhigh_increment_q = compute_step_rsp.qhigh_increment_d; control_d.qleft_q = compute_step_rsp.qleft_d; control_d.qmax_q = compute_step_rsp.qmax_d;
        control_d.qmin_q = compute_step_rsp.qmin_d; control_d.qoffset_q = compute_step_rsp.qoffset_d; control_d.qoutput_q = compute_step_rsp.qoutput_d;
        control_d.qraw_q = compute_step_rsp.qraw_d; control_d.qright_q = compute_step_rsp.qright_d; control_d.qstep_q = compute_step_rsp.qstep_d;
        control_d.qvalue0_q = compute_step_rsp.qvalue0_d; control_d.qvalue1_q = compute_step_rsp.qvalue1_d; control_d.result_q = compute_step_rsp.result_d;
        control_d.slice_total_count_q = compute_step_rsp.slice_total_count_d; control_d.stat_argmax_index_q = compute_step_rsp.stat_argmax_index_d; control_d.stat_max_q = compute_step_rsp.stat_max_d;
        control_d.stat_square_q = compute_step_rsp.stat_square_d; control_d.stat_square_last_q = compute_step_rsp.stat_square_last_d; control_d.stat_square_overflow_mode_q = compute_step_rsp.stat_square_overflow_mode_d;
        control_d.stat_sum_q = compute_step_rsp.stat_sum_d; control_d.stat_sumsq_q = compute_step_rsp.stat_sumsq_d; control_d.stat_sumsq_overflow_q = compute_step_rsp.stat_sumsq_overflow_d;
        control_d.state_q = compute_step_rsp.state_d; control_d.status_q = compute_step_rsp.status_d;
      end
      ST_MATH_REQ, ST_MATH_RSP, ST_F2I_WAIT, ST_QACT_LUT_STORE: begin
        for (int index=0; index<=3; index++) control_d.fp_lane_sum_q[index] = math_step_rsp.fp_lane_sum_d[index];
        for (int index=0; index<=6; index++) control_d.qact_lut_cache_key_q[index] = math_step_rsp.qact_lut_cache_key_d[index];
        control_d.col_q = math_step_rsp.col_d; control_d.f2i_dst_addr_q = math_step_rsp.f2i_dst_addr_d; control_d.f2i_dst_dtype_q = math_step_rsp.f2i_dst_dtype_d;
        control_d.f2i_overflow_mode_q = math_step_rsp.f2i_overflow_mode_d; control_d.f2i_phase_q = math_step_rsp.f2i_phase_d; control_d.fault_addr_q = math_step_rsp.fault_addr_d;
        control_d.fp_active_inverse_q = math_step_rsp.fp_active_inverse_d; control_d.fp_row_inverse_q = math_step_rsp.fp_row_inverse_d; control_d.fp_row_invstd_q = math_step_rsp.fp_row_invstd_d;
        control_d.fp_row_max_q = math_step_rsp.fp_row_max_d; control_d.fp_row_mean_q = math_step_rsp.fp_row_mean_d; control_d.fp_row_sum_q = math_step_rsp.fp_row_sum_d;
        control_d.fp_row_sumsq_q = math_step_rsp.fp_row_sumsq_d; control_d.fp_src0_q = math_step_rsp.fp_src0_d; control_d.fp_src1_q = math_step_rsp.fp_src1_d;
        control_d.fp_src2_q = math_step_rsp.fp_src2_d; control_d.fp_tmp0_q = math_step_rsp.fp_tmp0_d; control_d.fp_tmp1_q = math_step_rsp.fp_tmp1_d;
        control_d.fp_tmp2_q = math_step_rsp.fp_tmp2_d; control_d.math_action_q = math_step_rsp.math_action_d; control_d.math_force_zero_q = math_step_rsp.math_force_zero_d;
        control_d.phase_q = math_step_rsp.phase_d; control_d.qact_lut_build_active_q = math_step_rsp.qact_lut_build_active_d; control_d.qact_lut_build_index_q = math_step_rsp.qact_lut_build_index_d;
        control_d.qact_lut_cache_params_addr_q = math_step_rsp.qact_lut_cache_params_addr_d; control_d.qact_lut_cache_valid_q = math_step_rsp.qact_lut_cache_valid_d; qact_lut_store_d = math_step_rsp.qact_lut_store_d;
        qact_lut_store_index_d = math_step_rsp.qact_lut_store_index_d; qact_lut_store_value_d = math_step_rsp.qact_lut_store_value_d; control_d.qfp32_recip_scale_q = math_step_rsp.qfp32_recip_scale_d;
        control_d.result_q = math_step_rsp.result_d; control_d.slice_output_count_q = math_step_rsp.slice_output_count_d; control_d.slice_phase_count_q = math_step_rsp.slice_phase_count_d;
        control_d.slice_phase_q = math_step_rsp.slice_phase_d; control_d.state_q = math_step_rsp.state_d; control_d.status_q = math_step_rsp.status_d;
        control_d.valid_seen_q = math_step_rsp.valid_seen_d;
      end
      ST_ADVANCE, ST_WRITE_REQ, ST_WRITE_RSP, ST_DONE: begin
        for (int index=0; index<=3; index++) control_d.fp_lane_sum_q[index] = retire_step_rsp.fp_lane_sum_d[index];
        control_d.causal_query_position_q = retire_step_rsp.causal_query_position_d; control_d.col_q = retire_step_rsp.col_d; control_d.current_dst_addr_q = retire_step_rsp.current_dst_addr_d;
        control_d.dst_row_addr_q = retire_step_rsp.dst_row_addr_d; control_d.fault_addr_q = retire_step_rsp.fault_addr_d; control_d.fp_row_sum_q = retire_step_rsp.fp_row_sum_d;
        control_d.fp_tmp2_q = retire_step_rsp.fp_tmp2_d; control_d.int4_low_result_q = retire_step_rsp.int4_low_result_d; control_d.mask_row_addr_q = retire_step_rsp.mask_row_addr_d;
        control_d.math_action_q = retire_step_rsp.math_action_d; control_d.norm_source_cache_valid_q = retire_step_rsp.norm_source_cache_valid_d; control_d.phase_q = retire_step_rsp.phase_d;
        control_d.progress_q = retire_step_rsp.progress_d; control_d.result_q = retire_step_rsp.result_d; control_d.rope_completed_q = retire_step_rsp.rope_completed_d;
        control_d.rope_write_second_q = retire_step_rsp.rope_write_second_d; control_d.row_q = retire_step_rsp.row_d; control_d.slice_active_q = retire_step_rsp.slice_active_d;
        control_d.slice_output_count_q = retire_step_rsp.slice_output_count_d; control_d.slice_phase_count_q = retire_step_rsp.slice_phase_count_d; control_d.slice_phase_q = retire_step_rsp.slice_phase_d;
        control_d.slice_total_count_q = retire_step_rsp.slice_total_count_d; control_d.src0_row_addr_q = retire_step_rsp.src0_row_addr_d; control_d.src1_row_addr_q = retire_step_rsp.src1_row_addr_d;
        control_d.src2_row_addr_q = retire_step_rsp.src2_row_addr_d; control_d.stat_dst_addr_q = retire_step_rsp.stat_dst_addr_d; control_d.state_q = retire_step_rsp.state_d;
        control_d.status_q = retire_step_rsp.status_d; control_d.valid_length_row_addr_q = retire_step_rsp.valid_length_row_addr_d;
      end
      default: control_d.state_q = ST_IDLE;
    endcase
  end

  // 五个组合阶段共享一个状态快照；所有更新在此寄存器边界同时提交。
  npu_complex_control_registers u_control_registers (
    .clk_i, .reset_n, .next_i(control_d), .state_o(control_q)
  );

endmodule
