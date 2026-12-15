/* Executable tiled GROUP_REQUANT controller.  Each 128-element W4A8 group is
 * evaluated by the existing Direct engine; this controller only performs
 * zero-point correction, shared scale multiplication and wide accumulation. */
module npu_matrix_group_requant_controller #(
  parameter bit DIRECT_RESULT_BYPASS = 1'b0
) (
  input logic clk_i, input logic reset_n,
  input logic task_valid_i, output logic task_ready_o,
  input logic [7:0] opcode_i,
  input logic [2047:0] desc_i, output logic task_supported_o,
  output logic direct_task_valid_o, input logic direct_task_ready_i,
  output logic [2047:0] direct_desc_o,
  input logic direct_done_valid_i, output logic direct_done_ready_o,
  input logic [7:0] direct_done_status_i,
  input logic [47:0] direct_done_fault_addr_i,
  input logic direct_activation_sum_capable_i,direct_activation_sum_valid_i,
  input logic signed [31:0] direct_activation_sum_i,
  input logic [16*32-1:0] direct_result_i,
  output logic done_valid_o, input logic done_ready_i,
  output logic [7:0] done_status_o,
  output logic [47:0] done_fault_addr_o,
  output logic [63:0] done_progress_o,
  output npu_rtl_pkg::npu_numeric_event_t numeric_event_o,
  output logic l1_req_valid_o, input logic l1_req_ready_i,
  output logic l1_req_write_o, output logic [20:0] l1_req_addr_o,
  output logic [63:0] l1_req_wdata_o, output logic [7:0] l1_req_wstrb_o,
  input logic l1_rsp_valid_i, output logic l1_rsp_ready_o,
  input logic [63:0] l1_rsp_rdata_i, input logic [2:0] l1_rsp_status_i
);
  import npu_engine_pkg::*;
  import npu_matrix_group_requant_context_pkg::*;
  import npu_matrix_group_requant_control_pkg::*;

  group_requant_control_state_t capture_base;
  // control_q.state_q 控制 GROUP_REQUANT 的校验、分组 GEMM、公共指数累加与最终输出阶段。

  // mem_* 保存唯一未完成的 L1 事务；响应返回前地址与写数据保持稳定。

  logic desc_valid;
  /* Keep the full descriptor in desc_q for validation, but size execution
   * registers from the accepted L1 contract: N/tile base <= 20 bits,
   * K <= 4864, tile columns <= 16, rows <= 4, and summary tiles <= 32767. */

  npu_matrix_group_requant_context_t task_context;
  wire desc_first = task_context.desc_first;
  wire desc_last = task_context.desc_last;
  wire desc_compact_wide = task_context.desc_compact_wide;
  wire [1:0] desc_phase = task_context.desc_phase;
  wire [2:0] desc_rows = task_context.desc_rows;
  wire [19:0] desc_n = task_context.desc_n;
  wire [12:0] desc_k = task_context.desc_k;
  wire [20:0] desc_tile_base = task_context.desc_tile_base;
  wire [4:0] desc_tile_cols = task_context.desc_tile_cols;
  wire [14:0] desc_total_tiles = task_context.desc_total_tiles;
  wire [20:0] weights_addr_base = task_context.weights_addr_base;
  wire [20:0] profile_addr_base = task_context.profile_addr_base;
  wire [20:0] output_addr_base = task_context.output_addr_base;
  wire [20:0] activation_addr_base = task_context.activation_addr_base;
  wire [20:0] wide_addr_base = task_context.wide_addr_base;
  wire [20:0] shift_addr_base = task_context.shift_addr_base;
  wire [20:0] output_scale_addr_base = task_context.output_scale_addr_base;
  wire [20:0] state_addr_base = task_context.state_addr_base;
  wire [20:0] summary_addr_base = task_context.summary_addr_base;
  logic [20:0] weights_addr, profile_addr, output_addr, activation_addr;
  logic [20:0] wide_addr, shift_addr, output_scale_addr;
  logic [20:0] state_addr, summary_addr;
  wire [63:0] profile_bytes = task_context.profile_bytes;

  // 三个计数分别跟踪部分和累加、分块归约和最终输出，互不复用以避免阶段交叠误判。

  // Direct 子引擎可以与上一组的归约/搬运重叠；pending/inflight/done 表示其生命周期。

  /* Once the previous group's scale consumers release the profile registers,
   * load the current group's profile/activation sum while its Direct child is
   * still running.  The captured partial is read only after both producers
   * are ready, so no second profile bank or scratch RAM is required. */

  /* Every N tile of one Linear consumes the same quantized activation row.
   * Retain its 128-element group sums after the first tile so later tiles do
   * not rescan K bytes solely for affine zero-point correction.  first_tile
   * is the generation boundary, so reuse never depends on an L1 address
   * heuristic when the compiler reuses the activation scratch address. */

  // 该缓存只在同一 K 尺寸的后续 N tile 复用，首 tile 或 K 改变时失效。

  logic [31:0] activation_sum_cache_rdata;

  logic [30:0] weight_multiplier_q [0:15];
  // 每列静态 Q31 参数与宽部分和配对，直到对应 tile 完成后才可覆盖。
  logic [7:0] weight_shift_q [0:15];
  logic signed [7:0] weight_zero_q [0:15];
  /* Version 2 retains two 64-bit beats per column.  Version 3 stores the same
   * profiled signed 64-bit accumulator in one beat, removing redundant sign
   * extension traffic without changing the arithmetic. */
  logic signed [63:0] wide_q [0:15];

  logic [SCALE_LANES-1:0] mul_start, mul_ready, mul_valid, mul_overflow;
  logic [SCALE_LANES-1:0] mul_lane_active;
  logic mul_issue_ready, mul_response_valid;
  logic mul_narrow;
  logic acc_mode_q;
  logic signed [63:0] mul_value [0:SCALE_LANES-1];
  logic signed [94:0] mul_result [0:SCALE_LANES-1];
  logic [30:0] mul_multiplier [0:SCALE_LANES-1];
  logic [0:ACCUM_LANES-1][3:0] acc_commit_column;
  logic [ACCUM_LANES-1:0] acc_commit_valid;
  wire [3:0] scale_read_column = control_q.column_q[3:0];
  logic acc_mul_start, acc_done, acc_error, acc_released;

  wire profile_active = control_q.state_q == PROF_ENTRY ||
      (control_q.state_q == ACC_PIPE && control_q.profile_prefetch_q);
  logic signed [63:0] acc_mul_value;
  logic signed [0:ACCUM_LANES-1][63:0] acc_commit_value;
  logic [30:0] acc_mul_multiplier;
  logic [0:ACCUM_LANES-1][7:0] acc_commit_shift;
  // 把多阶段共享对齐数据通路的控制字段集中打包，避免 FSM 与移位器实现混在一起。
  npu_matrix_group_requant_scale_align_pkg::npu_matrix_group_requant_scale_align_req_t
    scale_align_req;
  npu_matrix_group_requant_scale_align_pkg::npu_matrix_group_requant_scale_align_rsp_t
    scale_align_rsp;
  npu_matrix_group_requant_address_pkg::npu_matrix_group_requant_address_req_t address_req;
  npu_matrix_group_requant_address_pkg::npu_matrix_group_requant_address_rsp_t address_rsp;

  logic signed [15:0] final_code [0:SCALE_LANES-1];
  logic [SCALE_LANES-1:0] final_round_overflow;
  logic [SCALE_LANES-1:0] final_saturated;
  logic [SCALE_LANES-1:0] rne_start, rne_ready, rne_valid;
  logic rne_issue_ready, rne_response_valid;
  logic fin_active_q,fin_mul_start,fin_rne_start,fin_commit,fin_done,fin_error;
  logic [3:0] fin_select,fin_commit_column,fin_align_amount;
  logic signed [63:0] fin_align_value,fin_mul_value;
  // FIN_WIDE0 末拍无错返回当拍即启动 u_final_pipeline，消除 1 拍 FIN_ALIGN_PREP 气泡。
  wire fin_wide_last_clean = (control_q.state_q == FIN_WIDE0) && final_wide_rsp_fire &&
      !control_q.final_wide_error_q && (l1_rsp_status_i == 3'd0) &&
      !final_wide_high_invalid &&
      (control_q.final_wide_rsp_q + 6'd1 >= final_wide_beat_count);
  wire fin_start = (control_q.state_q == FIN_ALIGN_PREP) || fin_wide_last_clean;
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)fin_active_q<=0;
    else if(fin_start)fin_active_q<=1;
    else if(fin_done)fin_active_q<=0;

  logic [63:0] store_data;
  logic [7:0] store_strobe;
  logic [63:0] shift_store_data0, shift_store_data1;
  logic [7:0] shift_store_strobe0, shift_store_strobe1;
  npu_matrix_group_requant_store_pack_pkg::npu_matrix_group_requant_store_pack_req_t
    store_pack_req;
  npu_matrix_group_requant_store_pack_pkg::npu_matrix_group_requant_store_pack_rsp_t
    store_pack_rsp;

  wire [31:0] tile_index = {11'd0, desc_tile_base} >> 4;
  wire task_fire = task_valid_i && task_ready_o;
  wire [31:0] batch_row_next = {30'd0,control_q.batch_row_q}+32'd1;
  wire batch_row_last = batch_row_next >= desc_rows;
  /* Advance registered row pointers only at a completed row boundary.
   * Strides are prepared in CHECK, removing row*stride and base+offset from
   * every request and fault-address path. The scratch-C pointer is shared
   * between rows in ACCUM; only FINAL advances the output pointer. */
  wire shift_wr_last_clean = (control_q.state_q == SHIFT_WR) && accum_meta_rsp_fire &&
      !control_q.accum_meta_error_q && (l1_rsp_status_i == 3'd0) &&
      (control_q.accum_meta_rsp_q + 4'd1 >= accum_meta_beat_count);
  wire red_wr_last_clean = (control_q.state_q == RED_MAX1) && red_wr_rsp_fire &&
      !control_q.accum_meta_error_q && (l1_rsp_status_i == 3'd0) &&
      (control_q.accum_meta_rsp_q == 4'd6);
  wire fin_store_last_clean = (control_q.state_q == FIN_STORE) && fin_store_rsp_fire &&
      !control_q.accum_meta_error_q && (l1_rsp_status_i == 3'd0) &&
      (control_q.accum_meta_rsp_q + 4'd1 >= fin_store_total_beats);
  wire batch_advance = !batch_row_last &&
    ((control_q.state_q == RED_FINISH || red_wr_last_clean) ||
      ((control_q.state_q == ACC_FINISH || shift_wr_last_clean ||
        control_q.state_q == FIN_FINISH || fin_store_last_clean) &&
        desc_last == (tile_index+32'd1 == {17'd0, desc_total_tiles})));
  // descriptor 字段、静态地址和 batch 行游标由独立上下文寄存器组维护。
  npu_matrix_group_requant_context u_task_context (
    .clk_i,
    .reset_n,
    .task_fire_i(task_fire),
    .batch_advance_i(batch_advance),
    .check_state_i(control_q.state_q == CHECK),
    .desc_i,
    .context_o(task_context)
  );
  /* Two compact-C images let Direct fill one 64-byte bank while SCRATCH
   * drains the other.  A 64-byte output region remains the compatible
   * single-buffer path for older descriptors. */
  wire double_scratch = desc_phase == 2'd1 &&
                        task_context.output_bytes >= 64'd128;
  wire [5:0] direct_descriptor_group =
    control_q.pipe_direct_pending_q || control_q.pipe_direct_inflight_q
      ? control_q.direct_group_q : control_q.group_q;

  // 每个互斥内存流使用自己的 valid 生成 fire，不能把其他状态的长度/错误
  // 条件经全局 OR 反馈到本流计数器和 FSM。输出仍合并为一个 L1 请求端口。
  wire state_req_valid = control_q.state_q == STATE0 && !control_q.state_error_q &&
      control_q.state_req_q < 3'd5;
  wire profile_header_req_valid = control_q.state_q == PROF_HEAD && !control_q.profile_header_error_q &&
      control_q.profile_header_req_q < 4'd8;
  wire profile_req_valid = profile_active && !control_q.profile_error_q &&
      control_q.profile_req_q < control_q.profile_beat_count_q;
  wire scratch_req_valid = control_q.state_q == SCRATCH && !control_q.scratch_error_q &&
      control_q.scratch_req_q < 4'd8;
  wire activation_req_valid = control_q.state_q == ACT_SUM && !control_q.activation_error_q &&
      control_q.activation_req_q < 5'd16;
  wire wide_req_valid = control_q.state_q == WIDE_LO && !control_q.wide_error_q &&
      control_q.wide_req_q < wide_beat_count;
  wire final_wide_req_valid = control_q.state_q == FIN_WIDE0 && !control_q.final_wide_error_q &&
      control_q.final_wide_req_q < final_wide_beat_count;
  wire accum_meta_req_valid = control_q.state_q == SHIFT_WR && !control_q.accum_meta_error_q &&
      control_q.accum_meta_req_q < accum_meta_beat_count;
  // REDUCE/FINAL 流式 L1 读写握手信号：消除单拍 MEM_REQ/MEM_WAIT 往返气泡。
  wire red_read_req_valid = (control_q.state_q == RED0) && !control_q.state_error_q &&
      ({16'd0, control_q.red_req_tile_q} < {17'd0, desc_total_tiles}) &&
      (control_q.accum_meta_req_q < 4'd8);
  wire red_wr_req_valid = (control_q.state_q == RED_MAX1) && !control_q.accum_meta_error_q &&
      (control_q.accum_meta_req_q < 4'd7);
  wire [3:0] fin_shift_beats = (desc_tile_cols > 5'd8) ? 4'd2 : 4'd1;
  wire fin_shift_req_valid = (control_q.state_q == FIN_SHIFT) && !control_q.accum_meta_error_q &&
      (control_q.accum_meta_req_q < fin_shift_beats);
  wire [3:0] fin_store_data_beats = 4'(({1'b0, desc_tile_cols} + 6'd3) >> 2);
  wire [3:0] fin_store_total_beats = fin_store_data_beats + 4'd1;
  wire fin_store_req_valid = (control_q.state_q == FIN_STORE) && !control_q.accum_meta_error_q &&
      (control_q.accum_meta_req_q < fin_store_total_beats);

  wire profile_req_fire = profile_req_valid && l1_req_ready_i;
  wire profile_rsp_fire = profile_active && l1_rsp_valid_i;
  wire profile_header_req_fire = profile_header_req_valid && l1_req_ready_i;
  wire profile_header_rsp_fire = control_q.state_q == PROF_HEAD && l1_rsp_valid_i;
  wire state_req_fire = state_req_valid && l1_req_ready_i;
  wire state_rsp_fire = control_q.state_q == STATE0 && l1_rsp_valid_i;
  wire scratch_req_fire = scratch_req_valid && l1_req_ready_i;
  wire scratch_rsp_fire = control_q.state_q == SCRATCH && l1_rsp_valid_i;
  wire activation_req_fire = activation_req_valid && l1_req_ready_i;
  wire activation_rsp_fire = control_q.state_q == ACT_SUM && l1_rsp_valid_i;
  wire wide_req_fire = wide_req_valid && l1_req_ready_i;
  wire wide_rsp_fire = control_q.state_q == WIDE_LO && l1_rsp_valid_i;
  wire final_wide_req_fire = final_wide_req_valid && l1_req_ready_i;
  wire final_wide_rsp_fire = control_q.state_q == FIN_WIDE0 && l1_rsp_valid_i;
  wire accum_meta_req_fire = accum_meta_req_valid && l1_req_ready_i;
  wire accum_meta_rsp_fire = control_q.state_q == SHIFT_WR && l1_rsp_valid_i;
  wire red_read_req_fire = red_read_req_valid && l1_req_ready_i;
  wire red_read_rsp_fire = (control_q.state_q == RED0) && l1_rsp_valid_i;
  wire red_wr_req_fire = red_wr_req_valid && l1_req_ready_i;
  wire red_wr_rsp_fire = (control_q.state_q == RED_MAX1) && l1_rsp_valid_i;
  wire fin_shift_req_fire = fin_shift_req_valid && l1_req_ready_i;
  wire fin_shift_rsp_fire = (control_q.state_q == FIN_SHIFT) && l1_rsp_valid_i;
  wire fin_store_req_fire = fin_store_req_valid && l1_req_ready_i;
  wire fin_store_rsp_fire = (control_q.state_q == FIN_STORE) && l1_rsp_valid_i;
  /* Walk profile groups with a registered base.  Recomputing
   * (group * beats_per_group + request) * 8 on every request put a variable
   * multiplier and six carry blocks directly in the L1 address path. */
  // 将地址、beat 和元数据写入字段打包后交给纯组合地址生成器。
  assign address_req = '{
    profile_addr:control_q.profile_addr_q, profile_group_addr:control_q.profile_group_addr_q,
    state_addr:state_addr, output_addr:output_addr,
    activation_addr:activation_addr, wide_addr:wide_addr,
    shift_addr:shift_addr, summary_addr:summary_addr,
    profile_req:control_q.profile_req_q, profile_header_req:control_q.profile_header_req_q,
    state_req:control_q.state_req_q, scratch_req:control_q.scratch_req_q,
    activation_req:control_q.activation_req_q, group:control_q.group_q,
    wide_req:control_q.wide_req_q, final_wide_req:control_q.final_wide_req_q,
    final_wide_rsp:control_q.final_wide_rsp_q,
    scale_read_column:scale_read_column,
    accum_meta_req:control_q.accum_meta_req_q, accum_meta_rsp:control_q.accum_meta_rsp_q,
    tile_index:tile_index, tile_base:desc_tile_base,
    tile_columns:desc_tile_cols,
    compact_wide:desc_compact_wide, double_scratch:double_scratch,
    state_is_wide:(control_q.state_q == WIDE_LO),
    state_is_final_wide:(control_q.state_q == FIN_WIDE0),
    shift_data0:shift_store_data0, shift_data1:shift_store_data1,
    shift_strobe0:shift_store_strobe0, shift_strobe1:shift_store_strobe1,
    tile_shift:control_q.tile_shift_q, tile_max:control_q.tile_max_q,
    reduce_count:control_q.reduce_count_q
  };
  npu_matrix_group_requant_address u_address_generator (
    .req_i(address_req), .rsp_o(address_rsp)
  );
  wire [20:0] profile_stream_addr = address_rsp.profile_stream_addr;
  wire [20:0] profile_header_stream_addr = address_rsp.profile_header_stream_addr;
  wire [20:0] state_stream_addr = address_rsp.state_stream_addr;
  wire [20:0] scratch_stream_addr = address_rsp.scratch_stream_addr;
  wire [20:0] activation_stream_addr = address_rsp.activation_stream_addr;
  wire [5:0] wide_beat_count = address_rsp.wide_beat_count;
  wire [20:0] wide_stream_addr = address_rsp.wide_stream_addr;
  wire [63:0] wide_stream_data = !desc_compact_wide && control_q.wide_req_q[0]
    ? {64{wide_read_data[63]}}
    : wide_read_data;
  // FINAL 只读取一次 <=16 列结果；ACCUM、tile 扫描和输出阶段共享同一份宽累加存储。
  wire [5:0] final_wide_beat_count = address_rsp.final_wide_beat_count;
  wire [3:0] final_wide_rsp_column = address_rsp.final_wide_rsp_column;
  wire [20:0] final_wide_stream_addr = address_rsp.final_wide_stream_addr;
  wire final_wide_high_invalid;
  npu_matrix_group_requant_high_word_check u_high_word_check(
    .clk_i(clk_i), .low_capture_i(final_wide_rsp_fire && !desc_compact_wide && !control_q.final_wide_rsp_q[0] && l1_rsp_status_i==0),
    .high_check_i(!desc_compact_wide && control_q.final_wide_rsp_q[0]), .response_i(l1_rsp_rdata_i), .invalid_o(final_wide_high_invalid));
  // The wide table is consumed by mutually exclusive ACCUM, tile/output
  // normalization, writeback and incoming-high-word validation phases.
  // Select its address once instead of creating four independent read muxes.
  wire [3:0] wide_read_column = (fin_active_q || fin_start) ? fin_select : address_rsp.wide_read_column;
  wire signed [63:0] wide_read_data = wide_q[wide_read_column];
  wire [3:0] accum_meta_beat_count = address_rsp.accum_meta_beat_count;
  wire [20:0] accum_meta_req_addr = address_rsp.accum_meta_req_addr;
  wire [20:0] accum_meta_rsp_addr = address_rsp.accum_meta_rsp_addr;
  wire [63:0] accum_meta_req_data = address_rsp.accum_meta_req_data;
  wire [7:0] accum_meta_req_strobe = address_rsp.accum_meta_req_strobe;
  wire [30:0] decoded_profile_multiplier0, decoded_profile_multiplier1;
  wire [7:0] decoded_profile_shift0, decoded_profile_shift1;
  wire [7:0] decoded_profile_zero0, decoded_profile_zero1;
  wire signed [31:0] activation_beat_sum =
    {{24{l1_rsp_rdata_i[7]}},l1_rsp_rdata_i[7:0]}+
    {{24{l1_rsp_rdata_i[15]}},l1_rsp_rdata_i[15:8]}+
    {{24{l1_rsp_rdata_i[23]}},l1_rsp_rdata_i[23:16]}+
    {{24{l1_rsp_rdata_i[31]}},l1_rsp_rdata_i[31:24]}+
    {{24{l1_rsp_rdata_i[39]}},l1_rsp_rdata_i[39:32]}+
    {{24{l1_rsp_rdata_i[47]}},l1_rsp_rdata_i[47:40]}+
    {{24{l1_rsp_rdata_i[55]}},l1_rsp_rdata_i[55:48]}+
    {{24{l1_rsp_rdata_i[63]}},l1_rsp_rdata_i[63:56]};
  /* The descriptor limits this product to 38 groups by 16 columns.  Capture
   * that narrow count before descriptor validation reaches the profile
   * header, then use shifts for the 4/8-byte formats.  Keeping the original
   * 64-bit expression here made Vivado build two DSP levels and a long carry
   * chain directly into the FSM state register. */
  wire [13:0] required_profile_bytes = control_q.profile_compact_q
    ? control_q.required_profile_bytes_compact_q
    : control_q.required_profile_bytes_legacy_q;
  wire profile_entry_invalid, profile_header_invalid, state_header_invalid;
  wire compact_has_entry1;
  npu_matrix_group_requant_profile_decode u_profile_decode (
    .compact_i(control_q.profile_compact_q),
    .header_index_i(control_q.profile_header_rsp_q), .entry_index_i(control_q.profile_rsp_q),
    .tile_columns_i(control_q.profile_tile_cols_q), .base_shift_i(control_q.profile_base_shift_q),
    .group_count_i(control_q.group_count_q), .output_columns_i(desc_n),
    .profile_bytes_i(control_q.profile_bytes_q),
    .required_profile_bytes_i(required_profile_bytes), .phase_i(desc_phase),
    .state_index_i(control_q.state_rsp_q), .total_tiles_i(desc_total_tiles),
    .response_data_i(l1_rsp_rdata_i),
    .has_second_entry_o(compact_has_entry1),
    .entry_invalid_o(profile_entry_invalid),
    .header_invalid_o(profile_header_invalid),
    .state_invalid_o(state_header_invalid),
    .multiplier0_o(decoded_profile_multiplier0),
    .multiplier1_o(decoded_profile_multiplier1),
    .shift0_o(decoded_profile_shift0), .shift1_o(decoded_profile_shift1),
    .zero0_o(decoded_profile_zero0), .zero1_o(decoded_profile_zero1)
  );
  /* Only the fields consumed by the executor are named here; descriptor
   * validation still covers the complete frozen ABI in the decoder. */
  /* verilator lint_off PINCONNECTEMPTY */
  npu_matrix_group_requant_desc_decode u_desc_decode (
    .desc_i(desc_i), .valid_o(desc_valid), .v2_o(),
    .compact_wide_o(), .phase_o(), .first_o(), .last_o(),
    .rows_o(), .n_o(), .k_o(), .tile_base_o(), .tile_cols_o(),
    .total_tiles_o(), .source_addr_o(),
    .weights_addr_o(), .profile_addr_o(), .output_addr_o(), .activation_addr_o(),
    .wide_addr_o(), .common_shift_addr_o(),
    .bias_addr_o(), .output_scale_addr_o(),
    .state_addr_o(), .summary_addr_o(),
    .source_bytes_o(), .weights_bytes_o(), .profile_bytes_o(),
    .output_bytes_o(), .activation_bytes_o(), .wide_bytes_o(),
    .state_bytes_o(), .summary_bytes_o(), .summary_stride_o()
  );
  assign weights_addr = weights_addr_base;
  assign profile_addr = profile_addr_base;
  assign output_addr = output_addr_base;
  assign activation_addr = activation_addr_base;
  assign wide_addr = wide_addr_base;
  assign shift_addr = shift_addr_base;
  assign output_scale_addr = output_scale_addr_base;
  assign state_addr = state_addr_base;
  assign summary_addr = summary_addr_base;
  // PROF_ENTRY 与 ACC_PIPE 预取命中后都会进入 CACHE_SUM；后者推进到下一组，需在跳入前读取 group_q+1。
  wire activation_sum_cache_read_from_prof =
      (control_q.state_q == PROF_ENTRY) && profile_rsp_fire &&
      (control_q.profile_rsp_q + 5'd1 >= control_q.profile_beat_count_q) &&
      !(DIRECT_RESULT_BYPASS && direct_activation_sum_capable_i) &&
      control_q.activation_sum_cache_hit_q && !control_q.profile_error_q &&
      (l1_rsp_status_i == 3'd0) && !profile_entry_invalid;
  wire activation_sum_cache_read_from_pipe =
      (control_q.state_q == ACC_PIPE) && acc_done &&
      !(acc_error || control_q.profile_error_q ||
        (profile_rsp_fire && ((l1_rsp_status_i != 3'd0) || profile_entry_invalid))) &&
      (control_q.group_q + 6'd1 < control_q.group_count_q) &&
      control_q.profile_prefetch_q &&
      (control_q.profile_complete_q ||
       (profile_rsp_fire &&
        (control_q.profile_rsp_q + 5'd1 >= control_q.profile_beat_count_q))) &&
      !(DIRECT_RESULT_BYPASS && direct_activation_sum_capable_i) &&
      control_q.activation_sum_cache_hit_q;
  npu_sync_sdp_ram #(.WIDTH(32), .DEPTH(64)) u_activation_sum_cache (
    .clk_i(clk_i),
    .write_valid_i((direct_activation_sum_valid_i && direct_done_valid_i && direct_done_ready_o) ||
      (activation_rsp_fire && control_q.activation_rsp_q==15 && l1_rsp_status_i==0 && !control_q.activation_error_q)),
    .write_addr_i(direct_activation_sum_valid_i ? direct_descriptor_group : control_q.group_q),
    .write_data_i(direct_activation_sum_valid_i ? direct_activation_sum_i : control_q.activation_sum_q+activation_beat_sum),
    .read_valid_i(activation_sum_cache_read_from_prof || activation_sum_cache_read_from_pipe),
    .read_addr_i(activation_sum_cache_read_from_pipe ? (control_q.group_q + 6'd1) : control_q.group_q),
    .read_data_o(activation_sum_cache_rdata)
  );
  /* verilator lint_on PINCONNECTEMPTY */
  generate
    for (genvar scale_lane=0; scale_lane<SCALE_LANES; scale_lane++) begin : g_scale_lane
      npu_matrix_group_requant_scale_mul #(.PIPELINED(1'b1)) u_scale_mul (
        .clk_i(clk_i), .reset_n(reset_n), .start_i(mul_start[scale_lane]),
        .narrow_i(mul_narrow),
        .value_i(mul_value[scale_lane]),
        .multiplier_i(mul_multiplier[scale_lane]),
        .ready_o(mul_ready[scale_lane]),
        .result_valid_o(mul_valid[scale_lane]),
        .result_o(mul_result[scale_lane]),
        .overflow_o(mul_overflow[scale_lane])
      );
      npu_matrix_group_requant_final_rne #(.PIPELINED(1'b1)) u_final_rne (
        .clk_i(clk_i), .reset_n(reset_n), .start_i(rne_start[scale_lane]),
        .raw_i(mul_result[scale_lane]), .output_shift_i(control_q.output_shift_q),
        .ready_o(rne_ready[scale_lane]),
        .result_valid_o(rne_valid[scale_lane]),
        .code_o(final_code[scale_lane]),
        .saturated_o(final_saturated[scale_lane]),
        .overflow_o(final_round_overflow[scale_lane])
      );
    end
  endgenerate

  // 无 ACC_PREP 状态：每次进入 ACC_PIPE（含连续换组）当拍拉起并行累加流水。
  wire acc_enter_pipe = (control_d.state_q == ACC_PIPE) &&
      ((control_q.state_q != ACC_PIPE) || acc_done);
  npu_matrix_group_requant_parallel_accum #(.LANES(ACCUM_LANES)) u_accum_pipeline (
    .clk_i(clk_i), .reset_n(reset_n), .start_i(acc_enter_pipe),
    .columns_i(desc_tile_cols), .first_group_i(control_q.group_q == 0),
    .partial_i(control_q.partial_q),
    .activation_sum_i(control_q.activation_sum_q),
    .weight_zero_i(weight_zero_q),
    .weight_multiplier_i(weight_multiplier_q),
    .weight_shift_i(weight_shift_q),
    .common_shift_i(control_q.common_shift_q),
    .wide_i(wide_q),
    .mul_start_o(acc_mul_start), .mul_ready_i(mul_ready[0]),
    .mul_valid_i(mul_valid[0]), .mul_overflow_i(mul_overflow[0]),
    .mul_value_o(acc_mul_value), .mul_multiplier_o(acc_mul_multiplier),
    .mul_result_i(mul_result[0]),
    .commit_valid_o(acc_commit_valid), .commit_column_o(acc_commit_column),
    .commit_value_o(acc_commit_value), .commit_shift_o(acc_commit_shift),
    .released_o(acc_released), .done_o(acc_done), .error_o(acc_error)
  );

  logic tile_scan_done,tile_scan_error;
  logic tile_scan_done_q,tile_scan_error_q;
  logic [63:0] tile_scan_maximum;
  wire tile_max_start_pulse = (control_q.state_q == TILE_MAX_SHIFT_PREP) ||
      ((control_q.state_q == ACC_PIPE) && (control_d.state_q == WIDE_LO));
  npu_matrix_group_requant_tile_max_pipeline u_tile_max_pipeline (
    .clk_i,.reset_n,.start_i(tile_max_start_pulse),
    .columns_i(desc_tile_cols),.tile_shift_i(control_q.tile_shift_q),
    .common_shift_i(control_q.common_shift_q),.wide_i(wide_q),
    .done_o(tile_scan_done),.error_o(tile_scan_error),.maximum_o(tile_scan_maximum)
  );
  // 锁存幅值扫描完成标志，支持与 WIDE_LO 写回并行重叠且兼容任意列宽完成顺序。
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      tile_scan_done_q <= 1'b0;
      tile_scan_error_q <= 1'b0;
    end else if (tile_max_start_pulse) begin
      tile_scan_done_q <= 1'b0;
      tile_scan_error_q <= 1'b0;
    end else if (tile_scan_done) begin
      tile_scan_done_q <= 1'b1;
      tile_scan_error_q <= tile_scan_error;
    end
  end

  npu_matrix_group_requant_final_pipeline u_final_pipeline(
    .clk_i,.reset_n,.start_i(fin_start),.columns_i(desc_tile_cols),
    .select_column_o(fin_select),.wide_i(wide_read_data),
    .common_shift_i(control_q.common_shift_q[fin_select]),.row_shift_i(control_q.row_shift_q),
    .align_value_o(fin_align_value),.align_amount_o(fin_align_amount),.aligned_i(scale_align_rsp.shifted),
    .mul_start_o(fin_mul_start),.mul_ready_i(mul_ready[0]),
    .mul_valid_i(mul_valid[0]),.mul_overflow_i(mul_overflow[0]),.mul_value_o(fin_mul_value),
    .rne_start_o(fin_rne_start),.rne_ready_i(rne_ready[0]),.rne_valid_i(rne_valid[0]),
    .rne_overflow_i(final_round_overflow[0]),.commit_valid_o(fin_commit),
    .commit_column_o(fin_commit_column),.done_o(fin_done),.error_o(fin_error));

  // 一拍宽移位通路由组合子模块实现；FSM 只提供当前阶段与其操作数。
  always_comb begin
    scale_align_req = '0;
    scale_align_req.acc_mode = acc_mode_q;
    scale_align_req.tile_max_prep = control_q.state_q == TILE_MAX_PREP;
    scale_align_req.red_alignment_pending = control_q.red_alignment_pending_q;
    scale_align_req.final_align = fin_active_q || control_q.state_q == FIN_ALIGN;
    // ACCUM 各路独立对齐，公共移位器只服务 REDUCE/FINAL。
    scale_align_req.tile_operand = control_q.tile_align_operand_q[0];
    scale_align_req.tile_amount = fin_active_q ? fin_align_amount : control_q.tile_align_amount_q[0];
    scale_align_req.tile_range_error = !fin_active_q && control_q.tile_align_range_error_q[0];
    scale_align_req.wide_data = fin_active_q ? fin_align_value : control_q.state_q==FIN_ALIGN ? control_q.final_aligned_q[0] : wide_read_data;
    scale_align_req.common_shift = control_q.common_shift_q[control_q.column_q[3:0]];
    scale_align_req.row_shift = control_q.row_shift_q;
    scale_align_req.output_shift = control_q.output_shift_q;
    scale_align_req.global_shift = control_q.global_shift_q;
    scale_align_req.activation_shift = control_q.activation_shift_q;
  end
  npu_matrix_group_requant_scale_align #(.PREPARED_FINAL(1'b1)) u_scale_align (
    .req_i(scale_align_req), .rsp_o(scale_align_rsp)
  );

  // 输出码和公共 shift 表按 L1 beat 打包；寄存器组仍由 controller 独占。
  always_comb begin
    store_pack_req = '0;
    store_pack_req.tile_columns = desc_tile_cols;
    store_pack_req.beat = (control_q.state_q == FIN_STORE) ? control_q.accum_meta_req_q : control_q.beat_q;
    for (integer lane = 0; lane < 16; lane++) begin
      store_pack_req.output_codes[lane*16 +: 16] = control_q.output_code_q[lane];
      store_pack_req.common_shifts[lane*8 +: 8] = control_q.common_shift_q[lane];
    end
  end
  npu_matrix_group_requant_store_pack u_store_pack (
    .req_i(store_pack_req), .rsp_o(store_pack_rsp)
  );
  assign store_data = store_pack_rsp.output_data;
  assign store_strobe = store_pack_rsp.output_strobe;
  assign shift_store_data0 = store_pack_rsp.shift_data0;
  assign shift_store_data1 = store_pack_rsp.shift_data1;
  assign shift_store_strobe0 = store_pack_rsp.shift_strobe0;
  assign shift_store_strobe1 = store_pack_rsp.shift_strobe1;

  assign task_supported_o = opcode_i == NPU_MATRIX_GROUP_REQUANT_GEMM;
  assign task_ready_o = control_q.state_q == IDLE;
  assign done_valid_o = control_q.state_q == DONE;
  assign done_status_o = control_q.status_q;

  // 数值诊断只观察退休/首次错误，不反馈任务握手或控制状态。
  npu_matrix_group_requant_numeric_events #(.LANES(SCALE_LANES)) u_numeric_events (
    .status_i(control_q.status_q), .next_status_i(control_d.status_q),
    .final_valid_i(fin_commit),
    .active_i(1'b1), .saturated_i(final_saturated),
    .profile_invalid_i(profile_rsp_fire && l1_rsp_status_i == 0 &&
      !control_q.profile_error_q && profile_entry_invalid),
    .dynamic_invalid_i(state_rsp_fire && l1_rsp_status_i == 0 &&
      !control_q.state_error_q && control_q.state_rsp_q == 2 &&
      desc_phase != 2'd1 && state_header_invalid),
    .reduce_check_i(control_q.state_q == RED_CHECK),
    .final_check_i(control_q.state_q == FIN_CHECK),
    .activation_shift_i(control_q.activation_shift_q), .row_shift_i(control_q.row_shift_q),
    .output_shift_i(control_q.output_shift_q), .output_scale_i(control_q.output_scale_bits_q),
    .event_o(numeric_event_o)
  );
  assign done_fault_addr_o = control_q.fault_q;
  assign done_progress_o = control_q.progress_q;
  /* Profile entries are an ordered 64-bit stream.  The ordinary L1 port can
   * retain multiple accepted requests, so keep requests flowing while the
   * preceding responses fill the 16-entry register file.  All other controller
   * traffic keeps the conservative single-outstanding MEM_REQ/MEM_WAIT path. */
  // RED_MAX1 7 拍状态与 output_scale 流式写回的地址/数据/掩码生成器。
  logic [20:0] red_wr_req_addr, red_wr_rsp_addr;
  logic [63:0] red_wr_req_data;
  logic [7:0]  red_wr_req_strobe;
  always_comb begin
    red_wr_req_addr = state_addr + 21'd32;
    red_wr_req_data = control_q.scaled_max_q[63:0];
    red_wr_req_strobe = 8'hff;
    case (control_q.accum_meta_req_q[2:0])
      3'd0: begin
        red_wr_req_addr = state_addr + 21'd32;
        red_wr_req_data = control_q.scaled_max_q[63:0];
      end
      3'd1: begin
        red_wr_req_addr = state_addr + 21'd40;
        red_wr_req_data = {{33{1'b0}}, control_q.scaled_max_q[94:64]};
      end
      3'd2: begin
        red_wr_req_addr = state_addr + 21'd24;
        red_wr_req_data = (control_q.control_beat_q & 64'hff00_00ff_ffff_ffff) |
                          ({56'd0, control_q.global_shift_q} << 40) |
                          ({56'd0, control_q.output_shift_q} << 48);
      end
      3'd3: begin
        red_wr_req_addr = state_addr + 21'd48;
        red_wr_req_data = {17'd0, desc_total_tiles, control_q.accum_count_q};
      end
      3'd4: begin
        red_wr_req_addr = state_addr + 21'd8;
        red_wr_req_data = {control_q.state_total_q, control_q.state_flags_q | M4TS_REDUCED};
      end
      3'd5: begin
        red_wr_req_addr = state_addr + 21'd56;
        red_wr_req_data = {control_q.output_scale_bits_q, control_q.final_count_q};
      end
      default: begin
        red_wr_req_addr = {output_scale_addr[20:3], 3'd0};
        red_wr_req_data = 64'(control_q.output_scale_bits_q) << (output_scale_addr[2:0] * 8);
        red_wr_req_strobe = 8'h0f << output_scale_addr[2:0];
      end
    endcase
    case (control_q.accum_meta_rsp_q[2:0])
      3'd0: red_wr_rsp_addr = state_addr + 21'd32;
      3'd1: red_wr_rsp_addr = state_addr + 21'd40;
      3'd2: red_wr_rsp_addr = state_addr + 21'd24;
      3'd3: red_wr_rsp_addr = state_addr + 21'd48;
      3'd4: red_wr_rsp_addr = state_addr + 21'd8;
      3'd5: red_wr_rsp_addr = state_addr + 21'd56;
      default: red_wr_rsp_addr = {output_scale_addr[20:3], 3'd0};
    endcase
  end

  // FIN_STORE 流式输出与 final_count 写回的地址/数据/掩码生成器。
  wire fin_store_is_data = control_q.accum_meta_req_q < fin_store_data_beats;
  wire [20:0] fin_store_req_addr = fin_store_is_data
      ? (output_addr + ({17'd0, control_q.accum_meta_req_q} << 3))
      : (state_addr + 21'd56);
  wire [63:0] fin_store_req_data = fin_store_is_data
      ? store_data
      : {control_q.output_scale_bits_q, tile_index + 32'd1};
  wire [7:0] fin_store_req_strobe = fin_store_is_data ? store_strobe : 8'hff;

  // SHIFT_WR、RED_MAX1 与 FIN_STORE 状态互斥，共享 u_l1_port 的 shift 写端口。
  wire [20:0] meta_wr_addr = (control_q.state_q == RED_MAX1) ? red_wr_req_addr
      : (control_q.state_q == FIN_STORE) ? fin_store_req_addr : accum_meta_req_addr;
  wire [63:0] meta_wr_data = (control_q.state_q == RED_MAX1) ? red_wr_req_data
      : (control_q.state_q == FIN_STORE) ? fin_store_req_data : accum_meta_req_data;
  wire [7:0] meta_wr_strobe = (control_q.state_q == RED_MAX1) ? red_wr_req_strobe
      : (control_q.state_q == FIN_STORE) ? fin_store_req_strobe : accum_meta_req_strobe;

  assign l1_req_valid_o = control_q.state_q == MEM_REQ || state_req_valid ||
      profile_header_req_valid || profile_req_valid || scratch_req_valid ||
      activation_req_valid || wide_req_valid || final_wide_req_valid || accum_meta_req_valid ||
      red_read_req_valid || red_wr_req_valid || fin_shift_req_valid || fin_store_req_valid;
`ifndef SYNTHESIS
  // 预取 profile 只在 ACC_PIPE 生效，不与 scratch/wide/final/reduce 等流争用端口。
  always_ff @(posedge clk_i) if (reset_n)
    assert ($onehot0({control_q.state_q == MEM_REQ, control_q.state_q == STATE0,
      control_q.state_q == PROF_HEAD, profile_active, control_q.state_q == SCRATCH,
      control_q.state_q == ACT_SUM, control_q.state_q == WIDE_LO,
      control_q.state_q == FIN_WIDE0, control_q.state_q == SHIFT_WR,
      control_q.state_q == RED0, control_q.state_q == RED_MAX1,
      control_q.state_q == FIN_SHIFT, control_q.state_q == FIN_STORE}))
      else $fatal(1,"GROUP_REQUANT L1 owners overlap");
`endif
  wire sel_state0 = control_q.state_q == STATE0;
  wire sel_prof_head = control_q.state_q == PROF_HEAD;
  wire sel_prof_entry = profile_active;
  wire sel_scratch = control_q.state_q == SCRATCH;
  wire sel_act_sum = control_q.state_q == ACT_SUM;
  wire sel_wide_lo = control_q.state_q == WIDE_LO;
  wire sel_final_wide = control_q.state_q == FIN_WIDE0;
  wire sel_shift_wr = (control_q.state_q == SHIFT_WR) ||
      (control_q.state_q == RED_MAX1) || (control_q.state_q == FIN_STORE);
  npu_matrix_group_requant_l1_port u_l1_port (
    .sel_state_i(sel_state0),
    .sel_profile_header_i(sel_prof_head),
    .sel_profile_entry_i(sel_prof_entry),
    .sel_scratch_i(sel_scratch),
    .sel_activation_sum_i(sel_act_sum),
    .sel_wide_i(sel_wide_lo),
    .sel_final_wide_i(sel_final_wide),
    .sel_shift_i(sel_shift_wr),
    .state_mem_write_i(control_q.mem_write_q), .state_mem_addr_i(control_q.mem_addr_q),
    .state_mem_wdata_i(control_q.mem_wdata_q), .state_mem_wstrb_i(control_q.mem_wstrb_q),
    .state_addr_i(state_stream_addr),
    .profile_header_addr_i(profile_header_stream_addr),
    .profile_entry_addr_i(profile_stream_addr),
    .scratch_addr_i(scratch_stream_addr),
    .activation_sum_addr_i(activation_stream_addr),
    .wide_addr_i(wide_stream_addr), .final_wide_addr_i(final_wide_stream_addr),
    .shift_addr_i(meta_wr_addr), .wide_wdata_i(wide_stream_data),
    .shift_wdata_i(meta_wr_data),
    .shift_wstrb_i(meta_wr_strobe),
    .state_rsp_ready_i(control_q.state_q == MEM_WAIT || control_q.state_q == STATE0 ||
        control_q.state_q == RED0 || control_q.state_q == FIN_SHIFT),
    .profile_header_rsp_ready_i(control_q.state_q == PROF_HEAD),
    .profile_entry_rsp_ready_i(profile_active),
    .scratch_rsp_ready_i(control_q.state_q == SCRATCH),
    .activation_sum_rsp_ready_i(control_q.state_q == ACT_SUM),
    .wide_rsp_ready_i(control_q.state_q == WIDE_LO),
    .final_wide_rsp_ready_i(control_q.state_q == FIN_WIDE0),
    .shift_rsp_ready_i(control_q.state_q == SHIFT_WR ||
        control_q.state_q == RED_MAX1 || control_q.state_q == FIN_STORE),
    .req_write_o(l1_req_write_o), .req_addr_o(l1_req_addr_o),
    .req_wdata_o(l1_req_wdata_o), .req_wstrb_o(l1_req_wstrb_o),
    .rsp_ready_o(l1_rsp_ready_o)
  );
  assign direct_task_valid_o = control_q.state_q == DIRECT_REQ ||
                               control_q.pipe_direct_pending_q;
  assign direct_done_ready_o = control_q.state_q == DIRECT_WAIT ||
                               control_q.pipe_direct_inflight_q;

  npu_matrix_group_requant_direct_desc u_direct_desc (
    .activation_addr_i(activation_addr),
    .weights_addr_i(weights_addr),
    .output_addr_i(output_addr),
    .group_i(direct_descriptor_group),
    .tile_columns_i(desc_tile_cols),
    .double_scratch_i(double_scratch),
    .descriptor_o(direct_desc_o)
  );

  // All columns reuse the same two decoded profile payloads.  Legacy
  // records broadcast their single payload; compact records select parity.
  wire profile_write_valid = profile_rsp_fire && !control_q.profile_error_q &&
      l1_rsp_status_i == 0 && !profile_entry_invalid;
  wire [30:0] profile_multiplier_data [0:1];
  wire [7:0] profile_shift_data [0:1];
  wire [7:0] profile_zero_data [0:1];
  assign profile_multiplier_data[0] = decoded_profile_multiplier0;
  assign profile_multiplier_data[1] = decoded_profile_multiplier1;
  assign profile_shift_data[0] = decoded_profile_shift0;
  assign profile_shift_data[1] = decoded_profile_shift1;
  assign profile_zero_data[0] = decoded_profile_zero0;
  assign profile_zero_data[1] = decoded_profile_zero1;
  logic profile_write_bank_q;
  logic [15:0] profile_capture_mask;
  logic [0:1][46:0] profile_capture_data;
  logic [0:15][46:0] profile_read_data;
  // 写 bank 在一组读事务发射前锁存，跨 ACC_PIPE→PROF_ENTRY/换组保持不变。
  // 不能组合使用 ~group_q[0]，否则换组时尚在途的响应会写入错误 bank。
  always_ff @(posedge clk_i or negedge reset_n)
    if(!reset_n)profile_write_bank_q<=0;
    else if(control_q.state_q==PROF_HEAD)profile_write_bank_q<=0;
    else if(acc_enter_pipe && control_d.group_q+6'd1<control_q.group_count_q)
      profile_write_bank_q<=~control_d.group_q[0];
  for(genvar entry=0;entry<2;entry++)begin:g_profile_payload
    assign profile_capture_data[entry]={profile_multiplier_data[entry],
        profile_shift_data[entry],profile_zero_data[entry]};
  end
  for (genvar profile_column = 0; profile_column < 16; profile_column++) begin : g_profile_column
    wire selected_column = control_q.profile_compact_q
        ? (control_q.profile_rsp_q[2:0] == 3'(profile_column/2) &&
           (profile_column%2 == 0 || compact_has_entry1))
        : control_q.profile_rsp_q[3:0] == 4'(profile_column);
    assign profile_capture_mask[profile_column]=profile_write_valid && selected_column;
    assign weight_multiplier_q[profile_column]=profile_read_data[profile_column][46:16];
    assign weight_shift_q[profile_column]=profile_read_data[profile_column][15:8];
    assign weight_zero_q[profile_column]=$signed(profile_read_data[profile_column][7:0]);
  end
  npu_matrix_group_profile_buffer u_profile_buffer(
    .clk_i,.reset_n,.read_bank_i(control_q.group_q[0]),.write_bank_i(profile_write_bank_q),
    .capture_mask_i(profile_capture_mask),.capture_data_i(profile_capture_data),
    .read_data_o(profile_read_data));
`ifndef SYNTHESIS
  always_ff @(posedge clk_i)if(reset_n && control_q.state_q==ACC_PIPE && profile_write_valid)
    assert(profile_write_bank_q!=control_q.group_q[0])
      else $fatal(1,"next group profile overwrote the active bank");
`endif

  group_requant_control_state_t control_q, control_base, control_d;
  group_requant_setup_step_req_t setup_req;
  group_requant_setup_step_rsp_t setup_rsp;
  assign setup_req.desc_k = desc_k;
  assign setup_req.desc_phase = desc_phase;
  assign setup_req.desc_tile_cols = desc_tile_cols;
  assign setup_req.desc_valid = desc_valid;
  assign setup_req.desc_valid_q = control_q.desc_valid_q;
  assign setup_req.group_count_q = control_q.group_count_q;
  assign setup_req.l1_req_ready_i = l1_req_ready_i;
  assign setup_req.l1_rsp_rdata_i = l1_rsp_rdata_i;
  assign setup_req.l1_rsp_status_i = l1_rsp_status_i;
  assign setup_req.l1_rsp_valid_i = l1_rsp_valid_i;
  assign setup_req.mem_addr_q = control_q.mem_addr_q;
  assign setup_req.mem_resume_q = control_q.mem_resume_q;
  assign setup_req.pipe_direct_inflight_q = control_q.pipe_direct_inflight_q;
  assign setup_req.pipe_direct_pending_q = control_q.pipe_direct_pending_q;
  assign setup_req.profile_addr = profile_addr;
  assign setup_req.profile_bytes = profile_bytes;
  assign setup_req.profile_entry_count_q = control_q.profile_entry_count_q;
  assign setup_req.profile_tile_cols_q = control_q.profile_tile_cols_q;
  assign setup_req.state_addr = state_addr;
  assign setup_req.state_error_q = control_q.state_error_q;
  assign setup_req.state_header_invalid = state_header_invalid;
  assign setup_req.state_q = control_q.state_q;
  assign setup_req.state_req_fire = state_req_fire;
  assign setup_req.state_req_q = control_q.state_req_q;
  assign setup_req.state_rsp_fire = state_rsp_fire;
  assign setup_req.state_rsp_q = control_q.state_rsp_q;
  assign setup_req.task_fire = task_fire;
  npu_matrix_group_requant_setup_step u_setup_step (.req_i(setup_req), .base_i(control_base), .rsp_o(setup_rsp));
  group_requant_accum_step_req_t accum_req;
  group_requant_accum_step_rsp_t accum_rsp;
  assign accum_req.tile_scan_done = tile_scan_done || tile_scan_done_q;
  assign accum_req.tile_scan_error = tile_scan_done ? tile_scan_error : tile_scan_error_q;
  assign accum_req.tile_scan_maximum = tile_scan_maximum;
  assign accum_req.acc_commit_column = acc_commit_column;
  assign accum_req.acc_commit_shift = acc_commit_shift;
  assign accum_req.acc_commit_valid = acc_commit_valid;
  assign accum_req.acc_done = acc_done;
  assign accum_req.acc_error = acc_error;
  assign accum_req.acc_released = acc_released;
  assign accum_req.accum_count_q = control_q.accum_count_q;
  assign accum_req.accum_meta_beat_count = accum_meta_beat_count;
  assign accum_req.accum_meta_error_q = control_q.accum_meta_error_q;
  assign accum_req.accum_meta_req_fire = accum_meta_req_fire;
  assign accum_req.accum_meta_req_q = control_q.accum_meta_req_q;
  assign accum_req.accum_meta_rsp_addr = accum_meta_rsp_addr;
  assign accum_req.accum_meta_rsp_fire = accum_meta_rsp_fire;
  assign accum_req.accum_meta_rsp_q = control_q.accum_meta_rsp_q;
  assign accum_req.activation_addr = activation_addr;
  assign accum_req.activation_beat_sum = activation_beat_sum;
  assign accum_req.activation_error_q = control_q.activation_error_q;
  assign accum_req.activation_req_fire = activation_req_fire;
  assign accum_req.activation_req_q = control_q.activation_req_q;
  assign accum_req.activation_rsp_fire = activation_rsp_fire;
  assign accum_req.activation_rsp_q = control_q.activation_rsp_q;
  assign accum_req.activation_sum_cache_hit_q = control_q.activation_sum_cache_hit_q;
  assign accum_req.activation_sum_cache_k_q = control_q.activation_sum_cache_k_q;
  assign accum_req.activation_sum_cache_rdata = activation_sum_cache_rdata;
  assign accum_req.activation_sum_cache_valid_q = control_q.activation_sum_cache_valid_q;
  assign accum_req.activation_sum_q = control_q.activation_sum_q;
  assign accum_req.align_overflow_q = control_q.align_overflow_q;
  for (genvar idx=0; idx<=0; idx++) begin : g_accum_aligned_magnitude_q
    assign accum_req.aligned_magnitude_q[idx] = control_q.aligned_magnitude_q[idx];
  end
  assign accum_req.batch_row_last = batch_row_last;
  assign accum_req.batch_row_q = control_q.batch_row_q;
  assign accum_req.column_q = control_q.column_q;
  for (genvar idx=0; idx<=15; idx++) begin : g_accum_common_shift_q
    assign accum_req.common_shift_q[idx] = control_q.common_shift_q[idx];
  end
  assign accum_req.context_before_scratch_q = control_q.context_before_scratch_q;
  assign accum_req.desc_first = desc_first;
  assign accum_req.desc_k = desc_k;
  assign accum_req.desc_last = desc_last;
  assign accum_req.desc_tile_cols = desc_tile_cols;
  assign accum_req.desc_total_tiles = desc_total_tiles;
  assign accum_req.direct_done_fault_addr_i = direct_done_fault_addr_i;
  assign accum_req.direct_done_status_i = direct_done_status_i;
  assign accum_req.direct_done_valid_i = direct_done_valid_i;
  assign accum_req.direct_group_q = control_q.direct_group_q;
  assign accum_req.direct_result_i = direct_result_i;
  assign accum_req.direct_activation_sum_capable_i = DIRECT_RESULT_BYPASS && direct_activation_sum_capable_i;
  assign accum_req.direct_activation_sum_valid_i = direct_activation_sum_valid_i;
  assign accum_req.direct_activation_sum_i = direct_activation_sum_i;
  assign accum_req.pipe_direct_activation_sum_q = control_q.pipe_direct_activation_sum_q;
  assign accum_req.direct_task_ready_i = direct_task_ready_i;
  assign accum_req.double_scratch = double_scratch;
  assign accum_req.group_count_q = control_q.group_count_q;
  assign accum_req.group_q = control_q.group_q;
  assign accum_req.l1_rsp_rdata_i = l1_rsp_rdata_i;
  assign accum_req.l1_rsp_status_i = l1_rsp_status_i;
  assign accum_req.output_addr = output_addr;
  assign accum_req.pipe_direct_done_q = control_q.pipe_direct_done_q;
  assign accum_req.pipe_direct_fault_q = control_q.pipe_direct_fault_q;
  assign accum_req.pipe_direct_inflight_q = control_q.pipe_direct_inflight_q;
  assign accum_req.pipe_direct_pending_q = control_q.pipe_direct_pending_q;
  assign accum_req.pipe_direct_result_q = control_q.pipe_direct_result_q;
  assign accum_req.pipe_direct_status_q = control_q.pipe_direct_status_q;
  assign accum_req.profile_addr_q = control_q.profile_addr_q;
  assign accum_req.profile_beat_count_q = control_q.profile_beat_count_q;
  assign accum_req.profile_compact_q = control_q.profile_compact_q;
  assign accum_req.profile_complete_q = control_q.profile_complete_q;
  assign accum_req.profile_entry_invalid = profile_entry_invalid;
  assign accum_req.profile_error_q = control_q.profile_error_q;
  assign accum_req.profile_group_addr_q = control_q.profile_group_addr_q;
  assign accum_req.profile_header_error_q = control_q.profile_header_error_q;
  assign accum_req.profile_header_invalid = profile_header_invalid;
  assign accum_req.profile_header_req_fire = profile_header_req_fire;
  assign accum_req.profile_header_req_q = control_q.profile_header_req_q;
  assign accum_req.profile_header_rsp_fire = profile_header_rsp_fire;
  assign accum_req.profile_header_rsp_q = control_q.profile_header_rsp_q;
  assign accum_req.profile_prefetch_q = control_q.profile_prefetch_q;
  assign accum_req.profile_req_fire = profile_req_fire;
  assign accum_req.profile_req_q = control_q.profile_req_q;
  assign accum_req.profile_rsp_fire = profile_rsp_fire;
  assign accum_req.profile_rsp_q = control_q.profile_rsp_q;
  assign accum_req.profile_tile_cols_q = control_q.profile_tile_cols_q;
  assign accum_req.progress_q = control_q.progress_q;
  assign accum_req.scale_align_rsp = scale_align_rsp;
  assign accum_req.scratch_error_q = control_q.scratch_error_q;
  assign accum_req.scratch_req_fire = scratch_req_fire;
  assign accum_req.scratch_req_q = control_q.scratch_req_q;
  assign accum_req.scratch_rsp_fire = scratch_rsp_fire;
  assign accum_req.scratch_rsp_q = control_q.scratch_rsp_q;
  assign accum_req.state_q = control_q.state_q;
  assign accum_req.tile_index = tile_index;
  assign accum_req.tile_max_q = control_q.tile_max_q;
  assign accum_req.tile_shift_q = control_q.tile_shift_q;
  assign accum_req.wide_addr = wide_addr;
  assign accum_req.wide_beat_count = wide_beat_count;
  assign accum_req.wide_error_q = control_q.wide_error_q;
  assign accum_req.wide_req_fire = wide_req_fire;
  assign accum_req.wide_req_q = control_q.wide_req_q;
  assign accum_req.wide_rsp_fire = wide_rsp_fire;
  assign accum_req.wide_rsp_q = control_q.wide_rsp_q;
  npu_matrix_group_requant_accum_step #(.DIRECT_RESULT_BYPASS(DIRECT_RESULT_BYPASS)) u_accum_step (.req_i(accum_req), .base_i(control_base), .rsp_o(accum_rsp));
  group_requant_reduce_step_req_t reduce_req;
  group_requant_reduce_step_rsp_t reduce_rsp;
  assign reduce_req.accum_count_q = control_q.accum_count_q;
  assign reduce_req.activation_shift_q = control_q.activation_shift_q;
  assign reduce_req.batch_row_last = batch_row_last;
  assign reduce_req.batch_row_q = control_q.batch_row_q;
  assign reduce_req.control_beat_q = control_q.control_beat_q;
  assign reduce_req.desc_first = desc_first;
  assign reduce_req.desc_last = desc_last;
  assign reduce_req.desc_total_tiles = desc_total_tiles;
  assign reduce_req.final_count_q = control_q.final_count_q;
  assign reduce_req.global_max_q = control_q.global_max_q;
  assign reduce_req.global_shift_q = control_q.global_shift_q;
  assign reduce_req.mem_rdata_q = control_q.mem_rdata_q;
  assign reduce_req.mul_issue_ready = mul_issue_ready;
  assign reduce_req.mul_overflow = mul_overflow;
  assign reduce_req.mul_response_valid = mul_response_valid;
  for (genvar idx=0; idx<=0; idx++) begin : g_reduce_mul_result
    assign reduce_req.mul_result[idx] = mul_result[idx];
  end
  assign reduce_req.output_scale_addr = output_scale_addr;
  assign reduce_req.output_scale_bits_q = control_q.output_scale_bits_q;
  assign reduce_req.output_shift_q = control_q.output_shift_q;
  assign reduce_req.progress_q = control_q.progress_q;
  assign reduce_req.red_existing_q = control_q.red_existing_q;
  assign reduce_req.red_incoming_q = control_q.red_incoming_q;
  assign reduce_req.red_overflow_q = control_q.red_overflow_q;
  assign reduce_req.reduce_tile_q = control_q.reduce_tile_q;
  assign reduce_req.row_shift_q = control_q.row_shift_q;
  assign reduce_req.scale_align_rsp = scale_align_rsp;
  assign reduce_req.scale_threshold_q = control_q.scale_threshold_q;
  assign reduce_req.scaled_max_q = control_q.scaled_max_q;
  assign reduce_req.state_addr = state_addr;
  assign reduce_req.state_flags_q = control_q.state_flags_q;
  assign reduce_req.state_q = control_q.state_q;
  assign reduce_req.state_total_q = control_q.state_total_q;
  assign reduce_req.summary_addr = summary_addr;
  assign reduce_req.summary_shift_q = control_q.summary_shift_q;
  assign reduce_req.summary_value_q = control_q.summary_value_q;
  assign reduce_req.accum_meta_error_q = control_q.accum_meta_error_q;
  assign reduce_req.accum_meta_req_q = control_q.accum_meta_req_q;
  assign reduce_req.accum_meta_rsp_q = control_q.accum_meta_rsp_q;
  assign reduce_req.beat_q = control_q.beat_q;
  assign reduce_req.l1_rsp_rdata_i = l1_rsp_rdata_i;
  assign reduce_req.l1_rsp_status_i = l1_rsp_status_i;
  assign reduce_req.red_read_req_fire = red_read_req_fire;
  assign reduce_req.red_read_rsp_fire = red_read_rsp_fire;
  assign reduce_req.red_req_beat_q = control_q.red_req_beat_q;
  assign reduce_req.red_req_tile_q = control_q.red_req_tile_q;
  assign reduce_req.red_wr_req_fire = red_wr_req_fire;
  assign reduce_req.red_wr_rsp_addr = red_wr_rsp_addr;
  assign reduce_req.red_wr_rsp_fire = red_wr_rsp_fire;
  assign reduce_req.state_error_q = control_q.state_error_q;
  npu_matrix_group_requant_reduce_step u_reduce_step (.req_i(reduce_req), .base_i(control_base), .rsp_o(reduce_rsp));
  group_requant_final_step_req_t final_req;
  group_requant_final_step_rsp_t final_rsp;
  assign final_req.activation_shift_q = control_q.activation_shift_q;
  assign final_req.batch_row_last = batch_row_last;
  assign final_req.batch_row_q = control_q.batch_row_q;
  assign final_req.beat_q = control_q.beat_q;
  assign final_req.column_q = control_q.column_q;
  assign final_req.desc_first = desc_first;
  assign final_req.desc_last = desc_last;
  assign final_req.desc_tile_cols = desc_tile_cols;
  assign final_req.desc_total_tiles = desc_total_tiles;
  assign final_req.done_ready_i = done_ready_i;
  assign final_req.final_align_overflow_q = control_q.final_align_overflow_q;
  for (genvar idx=0; idx<=0; idx++) begin : g_final_final_code
    assign final_req.final_code[idx] = final_code[idx];
  end
  assign final_req.final_count_q = control_q.final_count_q;
  assign final_req.final_round_overflow = final_round_overflow;
  assign final_req.final_wide_beat_count = final_wide_beat_count;
  assign final_req.final_wide_error_q = control_q.final_wide_error_q;
  assign final_req.final_wide_high_invalid = final_wide_high_invalid;
  assign final_req.final_wide_req_fire = final_wide_req_fire;
  assign final_req.final_wide_req_q = control_q.final_wide_req_q;
  assign final_req.final_wide_rsp_fire = final_wide_rsp_fire;
  assign final_req.final_wide_rsp_q = control_q.final_wide_rsp_q;
  assign final_req.l1_rsp_status_i = l1_rsp_status_i;
  assign final_req.mem_rdata_q = control_q.mem_rdata_q;
  assign final_req.mul_issue_ready = mul_issue_ready;
  assign final_req.mul_lane_active = mul_lane_active;
  assign final_req.mul_overflow = mul_overflow;
  assign final_req.mul_response_valid = mul_response_valid;
  assign final_req.output_addr = output_addr;
  assign final_req.output_scale_bits_q = control_q.output_scale_bits_q;
  assign final_req.output_shift_q = control_q.output_shift_q;
  assign final_req.progress_q = control_q.progress_q;
  assign final_req.reduce_count_q = control_q.reduce_count_q;
  assign final_req.rne_issue_ready = rne_issue_ready;
  assign final_req.rne_response_valid = rne_response_valid;
  assign final_req.row_shift_q = control_q.row_shift_q;
  assign final_req.scale_align_rsp = scale_align_rsp;
  assign final_req.shift_addr = shift_addr;
  assign final_req.shift_second_q = control_q.shift_second_q;
  assign final_req.state_addr = state_addr;
  assign final_req.state_flags_q = control_q.state_flags_q;
  assign final_req.state_q = control_q.state_q;
  assign final_req.store_data = store_data;
  assign final_req.store_strobe = store_strobe;
  assign final_req.tile_index = tile_index;
  assign final_req.wide_addr = wide_addr;
  assign final_req.accum_meta_error_q = control_q.accum_meta_error_q;
  assign final_req.accum_meta_req_q = control_q.accum_meta_req_q;
  assign final_req.accum_meta_rsp_q = control_q.accum_meta_rsp_q;
  assign final_req.fin_shift_req_fire = fin_shift_req_fire;
  assign final_req.fin_shift_rsp_fire = fin_shift_rsp_fire;
  assign final_req.fin_store_data_beats = fin_store_data_beats;
  assign final_req.fin_store_req_fire = fin_store_req_fire;
  assign final_req.fin_store_rsp_fire = fin_store_rsp_fire;
  assign final_req.fin_store_total_beats = fin_store_total_beats;
  assign final_req.l1_rsp_rdata_i = l1_rsp_rdata_i;
  npu_matrix_group_requant_final_step u_final_step (.req_i(final_req), .base_i(control_base), .rsp_o(final_rsp));

  // 并行响应捕获先计算 base；阶段状态机在同拍覆盖自身更新，保持原优先级。
  always_comb begin
    capture_base = control_q;
    // FINAL 的逐列准备由 u_final_pipeline 完成；ACCUM/RED 继续共用对齐器。
      /* RED2's shift inputs are captured into the existing TILE_MAX operand
       * registers. Alignment retires during the next memory request, cutting
       * the state/column-select -> shift -> overflow path without another
       * shifter or an added reduction cycle. */
      capture_base.red_alignment_pending_q = (control_q.state_q == RED2) ||
          (red_read_rsp_fire && !control_q.state_error_q &&
           (l1_rsp_status_i == 3'd0) && (control_q.beat_q[1:0] == 2'd2));
      if (control_q.red_alignment_pending_q) begin
        if (control_q.red_align_existing_q) capture_base.red_existing_q = scale_align_rsp.shifted[63:0];
        else capture_base.red_incoming_q = scale_align_rsp.shifted[63:0];
        capture_base.red_overflow_q = control_q.red_overflow_q || |scale_align_rsp.shifted[79:64];
      end
      /* After the current group's compact-C image has been captured, the
       * Direct array may produce the following group while the single scale
       * bank consumes the captured partials.  Keep the child transaction
       * state independent from the main FSM so task and completion
       * backpressure cannot lose either handshake. */
      if (control_q.pipe_direct_pending_q && direct_task_ready_i) begin
        capture_base.pipe_direct_pending_q = 1'b0;
        capture_base.pipe_direct_inflight_q = 1'b1;
      end
      if (control_q.pipe_direct_inflight_q && direct_done_valid_i) begin
        capture_base.pipe_direct_inflight_q = 1'b0;
        capture_base.pipe_direct_done_q = 1'b1;
        capture_base.pipe_direct_status_q = direct_done_status_i;
        capture_base.pipe_direct_fault_q = direct_done_fault_addr_i;
        capture_base.pipe_direct_result_q = direct_result_i;
        capture_base.pipe_direct_activation_sum_q = direct_activation_sum_i;
      end
  end
  npu_matrix_group_requant_profile_retire_step #(.DIRECT_RESULT_BYPASS(DIRECT_RESULT_BYPASS)) u_profile_retire(
    .state_i(control_q),.base_i(capture_base),.active_i(profile_active),
    .direct_sum_capable_i(DIRECT_RESULT_BYPASS && direct_activation_sum_capable_i),
    .request_fire_i(profile_req_fire),.response_fire_i(profile_rsp_fire),
    .entry_invalid_i(profile_entry_invalid),.response_status_i(l1_rsp_status_i),.result_o(control_base));

  always_comb begin
    control_d = control_base;
    // 单阶段拥有的字段由子模块自身状态解码；非所属状态已返回 control_base。
    // 直接接入可去掉重复的父级阶段 mux，仍保留并行响应捕获后的 base 值与原提交时点。
    control_d.accum_count_q = setup_rsp.accum_count_q;
    control_d.activation_multiplier_q = setup_rsp.activation_multiplier_q;
    control_d.activation_shift_q = setup_rsp.activation_shift_q;
    control_d.control_beat_q = setup_rsp.control_beat_q;
    control_d.desc_valid_q = setup_rsp.desc_valid_q;
    control_d.final_count_q = setup_rsp.final_count_q;
    control_d.group_count_q = setup_rsp.group_count_q;
    control_d.mem_rdata_q = setup_rsp.mem_rdata_q;
    control_d.pipe_direct_inflight_q = setup_rsp.pipe_direct_inflight_q;
    control_d.profile_addr_q = setup_rsp.profile_addr_q;
    control_d.profile_bytes_q = setup_rsp.profile_bytes_q;
    control_d.profile_entry_count_q = setup_rsp.profile_entry_count_q;
    control_d.profile_tile_cols_q = setup_rsp.profile_tile_cols_q;
    control_d.reduce_count_q = setup_rsp.reduce_count_q;
    control_d.required_profile_bytes_compact_q = setup_rsp.required_profile_bytes_compact_q;
    control_d.required_profile_bytes_legacy_q = setup_rsp.required_profile_bytes_legacy_q;
    control_d.state_flags_q = setup_rsp.state_flags_q;
    control_d.state_total_q = setup_rsp.state_total_q;
    control_d.accum_meta_error_q = accum_rsp.accum_meta_error_q;
    control_d.accum_meta_req_q = accum_rsp.accum_meta_req_q;
    control_d.accum_meta_rsp_q = accum_rsp.accum_meta_rsp_q;
    control_d.activation_error_q = accum_rsp.activation_error_q;
    control_d.activation_req_q = accum_rsp.activation_req_q;
    control_d.activation_rsp_q = accum_rsp.activation_rsp_q;
    control_d.activation_sum_cache_hit_q = accum_rsp.activation_sum_cache_hit_q;
    control_d.activation_sum_cache_k_q = accum_rsp.activation_sum_cache_k_q;
    control_d.activation_sum_q = accum_rsp.activation_sum_q;
    control_d.align_overflow_q = accum_rsp.align_overflow_q;
    control_d.aligned_magnitude_q = accum_rsp.aligned_magnitude_q;
    control_d.direct_group_q = accum_rsp.direct_group_q;
    control_d.group_q = accum_rsp.group_q;
    control_d.partial_q = accum_rsp.partial_q;
    control_d.profile_base_shift_q = accum_rsp.profile_base_shift_q;
    control_d.profile_beat_count_q = accum_rsp.profile_beat_count_q;
    control_d.profile_compact_q = accum_rsp.profile_compact_q;
    control_d.profile_error_q = accum_rsp.profile_error_q;
    control_d.profile_group_addr_q = accum_rsp.profile_group_addr_q;
    control_d.profile_header_error_q = accum_rsp.profile_header_error_q;
    control_d.profile_header_req_q = accum_rsp.profile_header_req_q;
    control_d.profile_header_rsp_q = accum_rsp.profile_header_rsp_q;
    control_d.profile_req_q = accum_rsp.profile_req_q;
    control_d.profile_rsp_q = accum_rsp.profile_rsp_q;
    control_d.scratch_error_q = accum_rsp.scratch_error_q;
    control_d.scratch_req_q = accum_rsp.scratch_req_q;
    control_d.scratch_rsp_q = accum_rsp.scratch_rsp_q;
    control_d.tile_align_range_error_q = accum_rsp.tile_align_range_error_q;
    control_d.tile_max_q = accum_rsp.tile_max_q;
    control_d.tile_shift_q = accum_rsp.tile_shift_q;
    control_d.wide_error_q = accum_rsp.wide_error_q;
    control_d.wide_req_q = accum_rsp.wide_req_q;
    control_d.wide_rsp_q = accum_rsp.wide_rsp_q;
    control_d.global_max_q = reduce_rsp.global_max_q;
    control_d.global_shift_q = reduce_rsp.global_shift_q;
    control_d.red_align_existing_q = reduce_rsp.red_align_existing_q;
    control_d.red_existing_q = reduce_rsp.red_existing_q;
    control_d.red_incoming_q = reduce_rsp.red_incoming_q;
    control_d.red_overflow_q = reduce_rsp.red_overflow_q;
    control_d.scale_threshold_q = reduce_rsp.scale_threshold_q;
    control_d.scaled_max_q = reduce_rsp.scaled_max_q;
    control_d.summary_shift_q = reduce_rsp.summary_shift_q;
    control_d.summary_value_q = reduce_rsp.summary_value_q;
    control_d.final_align_overflow_q = final_rsp.final_align_overflow_q;
    control_d.final_aligned_q = final_rsp.final_aligned_q;
    control_d.final_wide_error_q = final_rsp.final_wide_error_q;
    control_d.final_wide_req_q = final_rsp.final_wide_req_q;
    control_d.final_wide_rsp_q = final_rsp.final_wide_rsp_q;
    control_d.output_code_q = final_rsp.output_code_q;
    control_d.shift_second_q = final_rsp.shift_second_q;
    case (control_q.state_q)
      IDLE, CHECK, VALIDATE, MEM_REQ, MEM_WAIT, STATE0: begin
        control_d.batch_row_q = setup_rsp.batch_row_q;
        control_d.context_before_scratch_q = setup_rsp.context_before_scratch_q;
        control_d.fault_q = setup_rsp.fault_q;
        control_d.mem_write_q = setup_rsp.mem_write_q;
        control_d.output_scale_bits_q = setup_rsp.output_scale_bits_q;
        control_d.output_shift_q = setup_rsp.output_shift_q;
        control_d.pipe_direct_done_q = setup_rsp.pipe_direct_done_q;
        control_d.pipe_direct_pending_q = setup_rsp.pipe_direct_pending_q;
        control_d.profile_complete_q = setup_rsp.profile_complete_q;
        control_d.profile_prefetch_q = setup_rsp.profile_prefetch_q;
        control_d.progress_q = setup_rsp.progress_q;
        control_d.row_shift_q = setup_rsp.row_shift_q;
        control_d.state_error_q = setup_rsp.state_error_q;
        control_d.state_q = setup_rsp.state_q;
        control_d.state_req_q = setup_rsp.state_req_q;
        control_d.state_rsp_q = setup_rsp.state_rsp_q;
        control_d.status_q = setup_rsp.status_q;
      end
      ACC_CHECK, PROF_HEAD, PROF_ENTRY, ACT_SUM, CACHE_SUM, DIRECT_REQ, DIRECT_WAIT, SCRATCH, ACC_PREP, ACC_PIPE, PIPE_WAIT, PIPE_ABORT, TILE_MAX_SHIFT_PREP, TILE_MAX_PREP, TILE_MAX_COMMIT, WIDE_LO, SHIFT_WR, ACC_FINISH: begin
        control_d.activation_sum_cache_valid_q = accum_rsp.activation_sum_cache_valid_q;
        control_d.batch_row_q = accum_rsp.batch_row_q;
        control_d.beat_q = accum_rsp.beat_q;
        control_d.column_q = accum_rsp.column_q;
        control_d.common_shift_q = accum_rsp.common_shift_q;
        control_d.context_before_scratch_q = accum_rsp.context_before_scratch_q;
        control_d.fault_q = accum_rsp.fault_q;
        control_d.mem_write_q = accum_rsp.mem_write_q;
        control_d.pipe_direct_done_q = accum_rsp.pipe_direct_done_q;
        control_d.pipe_direct_pending_q = accum_rsp.pipe_direct_pending_q;
        control_d.profile_complete_q = accum_rsp.profile_complete_q;
        control_d.profile_prefetch_q = accum_rsp.profile_prefetch_q;
        control_d.progress_q = accum_rsp.progress_q;
        control_d.reduce_tile_q = accum_rsp.reduce_tile_q;
        control_d.state_error_q = accum_rsp.state_error_q;
        control_d.state_q = accum_rsp.state_q;
        control_d.state_req_q = accum_rsp.state_req_q;
        control_d.state_rsp_q = accum_rsp.state_rsp_q;
        control_d.status_q = accum_rsp.status_q;
        control_d.tile_align_amount_q = accum_rsp.tile_align_amount_q;
        control_d.tile_align_operand_q = accum_rsp.tile_align_operand_q;
      end
      RED_CHECK, RED0, RED1, RED2, RED3, RED_MUL_REQ, RED_MUL_WAIT, RED_MAX0, RED_MAX1, RED_CONTROL, RED_COUNTS, RED_FLAGS, RED_STATE_SCALE, RED_OUTPUT_SCALE, RED_FINISH: begin
        control_d.accum_meta_error_q = reduce_rsp.accum_meta_error_q;
        control_d.accum_meta_req_q = reduce_rsp.accum_meta_req_q;
        control_d.accum_meta_rsp_q = reduce_rsp.accum_meta_rsp_q;
        control_d.activation_sum_cache_valid_q = reduce_rsp.activation_sum_cache_valid_q;
        control_d.batch_row_q = reduce_rsp.batch_row_q;
        control_d.beat_q = reduce_rsp.beat_q;
        control_d.fault_q = reduce_rsp.fault_q;
        control_d.red_req_beat_q = reduce_rsp.red_req_beat_q;
        control_d.red_req_tile_q = reduce_rsp.red_req_tile_q;
        control_d.mem_addr_q = reduce_rsp.mem_addr_q;
        control_d.mem_resume_q = reduce_rsp.mem_resume_q;
        control_d.mem_wdata_q = reduce_rsp.mem_wdata_q;
        control_d.mem_write_q = reduce_rsp.mem_write_q;
        control_d.mem_wstrb_q = reduce_rsp.mem_wstrb_q;
        control_d.output_scale_bits_q = reduce_rsp.output_scale_bits_q;
        control_d.output_shift_q = reduce_rsp.output_shift_q;
        control_d.progress_q = reduce_rsp.progress_q;
        control_d.reduce_tile_q = reduce_rsp.reduce_tile_q;
        control_d.row_shift_q = reduce_rsp.row_shift_q;
        control_d.state_error_q = reduce_rsp.state_error_q;
        control_d.state_q = reduce_rsp.state_q;
        control_d.state_req_q = reduce_rsp.state_req_q;
        control_d.state_rsp_q = reduce_rsp.state_rsp_q;
        control_d.status_q = reduce_rsp.status_q;
        control_d.tile_align_amount_q = reduce_rsp.tile_align_amount_q;
        control_d.tile_align_operand_q = reduce_rsp.tile_align_operand_q;
      end
      FIN_ALIGN_PREP, FIN_CHECK, FIN_SHIFT, FIN_WIDE0, FIN_ALIGN, FIN_MUL_REQ, FIN_MUL_WAIT, FIN_RNE_REQ, FIN_RNE_WAIT, FIN_STORE_PREP, FIN_STORE, FIN_COUNT_WR, FIN_FINISH, DONE: begin
        control_d.accum_meta_error_q = final_rsp.accum_meta_error_q;
        control_d.accum_meta_req_q = final_rsp.accum_meta_req_q;
        control_d.accum_meta_rsp_q = final_rsp.accum_meta_rsp_q;
        control_d.activation_sum_cache_valid_q = final_rsp.activation_sum_cache_valid_q;
        control_d.batch_row_q = final_rsp.batch_row_q;
        control_d.beat_q = final_rsp.beat_q;
        control_d.column_q = final_rsp.column_q;
        control_d.common_shift_q = final_rsp.common_shift_q;
        control_d.fault_q = final_rsp.fault_q;
        control_d.mem_addr_q = final_rsp.mem_addr_q;
        control_d.mem_resume_q = final_rsp.mem_resume_q;
        control_d.mem_wdata_q = final_rsp.mem_wdata_q;
        control_d.mem_write_q = final_rsp.mem_write_q;
        control_d.mem_wstrb_q = final_rsp.mem_wstrb_q;
        control_d.progress_q = final_rsp.progress_q;
        control_d.state_error_q = final_rsp.state_error_q;
        control_d.state_q = final_rsp.state_q;
        control_d.state_req_q = final_rsp.state_req_q;
        control_d.state_rsp_q = final_rsp.state_rsp_q;
        control_d.status_q = final_rsp.status_q;
      end
      default: control_d.state_q = IDLE;
    endcase
    if(fin_commit)control_d.output_code_q[fin_commit_column]=final_code[0];
    if(control_q.state_q==FIN_ALIGN)begin
      control_d.state_q=FIN_ALIGN;
      if(fin_done)begin
        if(fin_error)begin control_d.status_q=NPU_STATUS_NUMERIC_EXCEPTION;control_d.state_q=DONE;end
        else begin
          control_d.beat_q = 4'd0;
          control_d.accum_meta_req_q = 4'd0;
          control_d.accum_meta_rsp_q = 4'd0;
          control_d.accum_meta_error_q = 1'b0;
          control_d.mem_write_q = 1'b1;
          control_d.state_q = FIN_STORE;
        end
      end
    end
  end
  npu_matrix_group_requant_control_registers u_control_registers (.clk_i, .reset_n, .next_i(control_d), .state_o(control_q));

  // Register shared arithmetic ownership independently of the large FSM.
  // It spans preparation through the last retired column, including errors.
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) acc_mode_q <= 1'b0;
    else if (acc_enter_pipe) acc_mode_q <= 1'b1;
    else if (acc_done) acc_mode_q <= 1'b0;
  end

  // FINAL 独占单路三拍 RNE；不同列连续进入，返回通过标签定位。
  always_comb begin
    rne_issue_ready=rne_ready[0];rne_response_valid=rne_valid[0];
    rne_start='0;rne_start[0]=fin_active_q && fin_rne_start;
  end

  always @* begin
    mul_narrow = acc_mode_q;
    mul_issue_ready = 1'b1;
    mul_response_valid = 1'b1;
    for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
      mul_lane_active[lane] = 1'b0;
      mul_start[lane] = 1'b0;
      mul_value[lane] = '0;
      mul_multiplier[lane] = '0;
      if ((control_q.state_q == FIN_MUL_REQ || control_q.state_q == FIN_MUL_WAIT ||
           control_q.state_q == FIN_RNE_REQ || control_q.state_q == FIN_RNE_WAIT) &&
          {27'd0,control_q.column_q} + 32'(lane) < desc_tile_cols)
        mul_lane_active[lane] = 1'b1;
      else if ((control_q.state_q == RED_MUL_REQ || control_q.state_q == RED_MUL_WAIT) && lane == 0)
        mul_lane_active[lane] = 1'b1;
      if (mul_lane_active[lane]) begin
        mul_issue_ready = mul_issue_ready && mul_ready[lane];
        mul_response_valid = mul_response_valid && mul_valid[lane];
      end
    end
    for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
      mul_start[lane] = mul_lane_active[lane] && mul_issue_ready &&
        (control_q.state_q == RED_MUL_REQ || control_q.state_q == FIN_MUL_REQ);
      if (acc_mode_q) begin
        mul_start[lane] = acc_mul_start;
        mul_value[lane] = acc_mul_value;
        mul_multiplier[lane] = acc_mul_multiplier;
      end else if(fin_active_q)begin
        mul_start[lane]=fin_mul_start;
        mul_value[lane]=fin_mul_value;
        mul_multiplier[lane]=control_q.activation_multiplier_q;
      end else if (control_q.state_q == RED_MUL_REQ || control_q.state_q == RED_MUL_WAIT) begin
        mul_value[lane] = $signed(control_q.global_max_q[63:0]);
        mul_multiplier[lane] = control_q.activation_multiplier_q;
      end else if (control_q.state_q == FIN_MUL_REQ || control_q.state_q == FIN_MUL_WAIT ||
                   control_q.state_q == FIN_RNE_REQ || control_q.state_q == FIN_RNE_WAIT) begin
        mul_value[lane] = control_q.final_aligned_q[lane][63:0];
        mul_multiplier[lane] = control_q.activation_multiplier_q;
      end
    end
  end

  // 列按 lane=column%ACCUM_LANES 固定归属，避免任意索引写回形成大交叉开关。
  wire wide_memory_write = control_q.state_q == FIN_WIDE0 && final_wide_rsp_fire &&
      !control_q.final_wide_error_q && l1_rsp_status_i == 0 &&
      !final_wide_high_invalid && (desc_compact_wide || !control_q.final_wide_rsp_q[0]);
  for (genvar column=0;column<16;column++) begin : g_wide_column_write
    localparam integer LANE = column % ACCUM_LANES;
    wire accum_write = control_q.state_q == ACC_PIPE && acc_commit_valid[LANE] &&
        acc_commit_column[LANE] == 4'(column);
    always_ff @(posedge clk_i) begin
      if (reset_n && accum_write) wide_q[column] <= acc_commit_value[LANE];
      else if (reset_n && wide_memory_write && final_wide_rsp_column == 4'(column))
        wide_q[column] <= l1_rsp_rdata_i;
    end
  end

endmodule
