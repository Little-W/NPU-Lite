/*
 * Control path for the direct 16x16 array.
 *
 * The array reads a complete operand panel through the L1 panel port.  An
 * W4A8 panel has 16 A words and 8 packed B words; an INT8 panel has 16 A words and
 * 8 B words; an INT16 panel has 16 A words and 4 B words.  Each word is
 * 64 bit.  The next panel is requested while the
 * current panel is consumed by the PE array. A missing next response returns
 * the controller to PANEL_WAIT; each accepted panel is computed exactly once.
 * With 1R1W banks, general tiles gather A and B in two read phases.  A
 * decode-row W4A8 tile first caches its compact A stream, then each
 * panel request uses one B-only phase.  Result pairs use the same panel port,
 * writing one 64-bit word for every output row in parallel.
 */
module npu_matrix_direct_array_controller #(
  parameter int unsigned OPERAND_FIFO_DEPTH=8,
  parameter bit W4A8_ONLY = 1'b0,
  parameter bit HALF_ROW_REQUANT = 1'b1,
  /* Physical epilogue width is independent of the sixteen logical outputs.
   * Two lanes retire one compact row in eight beats without adding DDR reads. */
  parameter int unsigned ROW_REQUANT_LANES = HALF_ROW_REQUANT ? 2 : 16,
  parameter bit MQR1_REQUANT_ENABLE = 1'b1
) (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,
  input  logic          result_only_i,
  output logic          task_supported_o,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [20:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i,

  output logic          panel_req_valid_o,
  input  logic          panel_req_ready_i,
  output logic          panel_req_write_o,
  output logic          panel_req_b_only_o,
  output logic          panel_req_compact_a_o,
  output logic [1:0]    panel_req_dtype_o,
  output logic [20:0]   panel_req_a_base_o,
  output logic [20:0]   panel_req_b_base_o,
  output logic [20:0]   panel_req_c_base_o,
  output logic [14:0]   panel_req_group_o,
  output logic [2:0]    panel_req_pair_o,
  output logic [16*64-1:0] panel_req_wdata_o,
  input  logic          panel_rsp_valid_i,
  output logic          panel_rsp_ready_o,
  input  logic [32*64-1:0] panel_rsp_rdata_i,
  input  logic [2:0]    panel_rsp_status_i,

  output logic          accum_clear_o,
  output logic          accum_restart_o,
  output logic          accum_load_valid_o,
  input  logic          accum_load_ready_i,
  output logic [2:0]    accum_load_pair_o,
  output logic [16*64-1:0] accum_load_data_o,
  output logic          compute_step_o,
  input  logic          compute_step_ready_i,
  output logic [3:0]    compute_context_o,
  output logic [3:0]    compute_a_group_o,
  output logic [1:0]    compute_b_group_o,
  output logic          compute_last_context_o,
  output logic          compute_capture_result_o,
  output logic          output_shift_o,
  output logic [2:0]    output_pair_select_o,
  output logic          output_compact_row_o,
  output logic          output_prepare_o,
  input  logic          output_prepare_done_i,
  output logic [1:0]    dtype_o,
  output logic          w4a8_o,
  output logic          w6a8_o,
  output logic [1:0]    topology_o,
  output logic [4:0]    logical_m_o,
  output logic [4:0]    logical_n_o,
  output logic          compact_a_o,
  output logic compact_c_o,
  output logic output_packet_consume_o,
  output logic          operand_load_valid_o,
  input  logic          operand_load_ready_i,
  output logic [32*64-1:0] operand_panel_data_o,
  output logic          a_cache_write_valid_o,
  output logic [8:0]    a_cache_write_index_o,
  output logic [63:0]   a_cache_write_data_o,
  output logic          a_cache_read_valid_o,
  output logic [8:0]    a_cache_read_index_o,
  /* A cached-A panel request reserves a synchronous-RAM response for the
   * array's A ingress one cycle later.  This credit is owned by the
   * datapath (two FIFO entries plus one response staging slot), not inferred
   * from B-panel request distance. */
  input  logic          a_cache_read_ready_i,
  output logic          use_a_cache_o,
  input  logic          compute_pipeline_pending_i,
  input  logic [16*32-1:0] output_low_i,
  input  logic [16*32-1:0] output_high_i
);

  import npu_engine_pkg::*;
  import npu_matrix_direct_array_pkg::*;

  direct_state_t state_q;
  logic result_only_q;
  logic incoming_base_valid_q;
  logic [7:0] status_q;
  logic [47:0] fault_addr_q;
  logic [63:0] progress_q;

  logic [1:0] dtype_q;
  logic w4a8_q;
  logic w6a8_q;
  logic [1:0] topology_q;
  logic [4:0] logical_m_q;
  logic [4:0] logical_n_q;
  logic accumulate_c_q;
  logic compact_a_q;
  logic compact_c_q;
  assign compact_c_o=compact_c_q;
  assign output_packet_consume_o = state_q==npu_matrix_direct_array_pkg::ST_OUT_STORE && !compact_c_q && panel_req_valid_o && panel_req_ready_i;
  logic q4_block_partials_q;
  logic q6_block_partials_q;
  logic awq_grouped_requant_q;
  logic compact_requant_q;
  logic ultra_compact_requant_q;
  logic [5:0] awq_group_index_q;
  logic [5:0] awq_group_count_q;
  logic awq_group_has_next_q;
  logic requant_enable_q;
  logic [20:0] requant_addr_q;
  logic [12:0] logical_k_q;
  logic [511:0] requant_header_q;
  logic [63:0] requant_entry_q [0:15];
  logic signed [31:0] activation_sum_q [0:15];
  logic signed [31:0] prior_result_q [0:15];
  logic [2:0] quant_issue_pair_q;
  localparam int unsigned ROW_REQUANT_BEATS = 16 / ROW_REQUANT_LANES;
  localparam logic [3:0] ROW_REQUANT_LAST_SLICE =
    4'(ROW_REQUANT_BEATS - 1);
  logic [3:0] quant_issue_slice_q;
  logic [3:0] quant_response_count_q;
  logic [2:0] quant_chunk_q;
  /* While the final vector of an AWQ group drains through the registered
   * epilogue, its profile entries have already been captured by the
   * pipeline.  Use that otherwise idle panel interval to fetch the next
   * static profile.  Two beats are required by MQR1, one by MQR2/MQR3. */
  logic [1:0] quant_profile_prefetch_request_count_q;
  logic [1:0] quant_profile_prefetch_response_count_q;
  logic quant_results_complete_q;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [16*64-1:0] quant_chunk_data_q;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [7:0] compact_a_group_bytes_q;
  logic [14:0] group_count_q;
  logic [14:0] request_group_q;
  logic [14:0] compute_group_q;
  logic [3:0] spatial_context_q;
  logic [3:0] spatial_a_group_q;
  logic [1:0] spatial_b_group_q;
  logic [3:0] last_a_group_q;
  logic [1:0] last_b_group_q;
  logic [20:0] a_tile_base_q;
  logic [20:0] a_panel_addr_q;
  logic [20:0] b_tile_base_q;
  logic [20:0] c_tile_base_q;
  logic [2:0] output_pair_q;
  logic [3:0] output_response_count_q;
  logic [3:0] accum_request_count_q;
  logic [3:0] accum_response_count_q;
  logic [9:0] a_cache_request_count_q;
  logic [9:0] a_cache_response_count_q;
  logic [6:0] partial_block_q;

  localparam logic [1:0] TOPOLOGY_1X16 = 2'd2;

  wire [4:0] incoming_m;
  wire [4:0] incoming_n;
  wire [12:0] incoming_k;
  wire [1:0] incoming_a_dtype;
  wire incoming_w4a8;
  wire incoming_w6a8;
  wire incoming_accumulate_c;
  wire incoming_compact_a;
  wire incoming_compact_c;
  wire incoming_q4_block_partials;
  wire incoming_q6_block_partials;
  wire incoming_awq_grouped_requant;
  wire incoming_compact_requant;
  wire incoming_ultra_compact_requant;
  wire incoming_requant_enable;
  wire [20:0] incoming_requant_addr;
  logic [14:0] incoming_group_count;
  logic [1:0] incoming_topology;
  logic [3:0] incoming_last_a_group;
  logic [1:0] incoming_last_b_group;
  logic incoming_direct_opcode;
  logic incoming_base_valid;

  /* 将 Direct 命令形状/量化模式校验隔离为纯组合子模块。 */
  npu_matrix_direct_command_geometry #(
    .MQR1_REQUANT_ENABLE(MQR1_REQUANT_ENABLE)
  ) u_command_geometry (
    .opcode_i(opcode_i),
    .matrix_m_i(desc_i[16'h40 * 8 +: 32]), .matrix_n_i(desc_i[16'h44 * 8 +: 32]),
    .matrix_k_i(desc_i[16'h48 * 8 +: 32]),
    .dtype_a_i(desc_i[448 +: 2]), .dtype_b_i(desc_i[450 +: 2]),
    .accumulate_c_i(desc_i[16'h5c * 8 + 6]), .compact_a_i(desc_i[16'h5c * 8 + 8]),
    .compact_c_i(desc_i[16'h5c * 8 + 9]), .q4_block_partials_i(desc_i[16'h5c * 8 + 10]),
    .q6_block_partials_i(desc_i[16'h5c * 8 + 11]), .awq_grouped_requant_i(desc_i[16'h5c * 8 + 12]),
    .compact_requant_i(desc_i[16'h5c * 8 + 13]), .ultra_compact_requant_i(desc_i[16'h5c * 8 + 14]),
    .requant_enable_i(desc_i[16'h5c * 8 + 5]), .requant_addr_i(desc_i[384 +: 21]),
    .matrix_m_o(incoming_m), .matrix_n_o(incoming_n),
    .matrix_k_o(incoming_k), .dtype_a_o(incoming_a_dtype),
    .w4a8_o(incoming_w4a8),
    .w6a8_o(incoming_w6a8), .accumulate_c_o(incoming_accumulate_c),
    .compact_a_o(incoming_compact_a), .compact_c_o(incoming_compact_c),
    .q4_block_partials_o(incoming_q4_block_partials),
    .q6_block_partials_o(incoming_q6_block_partials),
    .awq_grouped_requant_o(incoming_awq_grouped_requant),
    .compact_requant_o(incoming_compact_requant),
    .ultra_compact_requant_o(incoming_ultra_compact_requant),
    .requant_enable_o(incoming_requant_enable),
    .requant_addr_o(incoming_requant_addr),
    .direct_opcode_o(incoming_direct_opcode), .base_valid_o(incoming_base_valid),
    .group_count_o(incoming_group_count), .topology_o(incoming_topology),
    .last_a_group_o(incoming_last_a_group),
    .last_b_group_o(incoming_last_b_group)
  );

  /* 将已校验命令锁存，与事务状态机的数据寄存/使能逻辑分离。 */
  npu_matrix_direct_command_config u_command_config (
    .clk_i(clk_i), .reset_n(reset_n),
    .capture_i(state_q == npu_matrix_direct_array_pkg::ST_IDLE && task_valid_i),
    .c_tile_base_i(desc_i[256 +: 21]),
    .base_valid_i(incoming_base_valid),
    .matrix_m_i(incoming_m), .matrix_n_i(incoming_n),
    .matrix_k_i(incoming_k), .dtype_a_i(incoming_a_dtype),
    .w4a8_i(incoming_w4a8), .w6a8_i(incoming_w6a8),
    .topology_i(incoming_topology),
    .last_a_group_i(incoming_last_a_group),
    .last_b_group_i(incoming_last_b_group),
    .compact_a_i(incoming_compact_a), .compact_c_i(incoming_compact_c),
    .q4_block_partials_i(incoming_q4_block_partials),
    .q6_block_partials_i(incoming_q6_block_partials),
    .awq_grouped_requant_i(incoming_awq_grouped_requant),
    .compact_requant_i(incoming_compact_requant),
    .ultra_compact_requant_i(incoming_ultra_compact_requant),
    .requant_enable_i(incoming_requant_enable),
    .group_count_i(incoming_group_count), .result_only_i(result_only_i),
    .base_valid_o(incoming_base_valid_q), .dtype_o(dtype_q),
    .w4a8_o(w4a8_q), .w6a8_o(w6a8_q), .topology_o(topology_q),
    .logical_m_o(logical_m_q), .logical_n_o(logical_n_q),
    .compact_a_o(compact_a_q),
    .compact_c_o(compact_c_q),
    .q4_block_partials_o(q4_block_partials_q),
    .q6_block_partials_o(q6_block_partials_q),
    .awq_grouped_requant_o(awq_grouped_requant_q),
    .compact_requant_o(compact_requant_q),
    .ultra_compact_requant_o(ultra_compact_requant_q),
    .awq_group_count_o(awq_group_count_q),
    .requant_enable_o(requant_enable_q),
    .logical_k_o(logical_k_q),
    .compact_a_group_bytes_o(compact_a_group_bytes_q),
    .group_count_o(group_count_q), .last_a_group_o(last_a_group_q),
    .last_b_group_o(last_b_group_q), .result_only_o(result_only_q),
    .c_tile_base_o(c_tile_base_q)
  );

  /* The AWQ profile range check is deliberately performed from registered
   * fields in its own validation cycle.  The three legal strides are powers
   * of two or their sum, so no general multiplier belongs in this control
   * path. */
  wire [19:0] awq_group_offset = ultra_compact_requant_q
    ? ({14'd0, awq_group_count_q - 1'b1} << 6)
    : compact_requant_q
      ? ({14'd0, awq_group_count_q - 1'b1} << 7)
      : (({14'd0, awq_group_count_q - 1'b1} << 7) +
         ({14'd0, awq_group_count_q - 1'b1} << 6));
  wire [21:0] awq_profile_end =
    {1'b0, requant_addr_q} + {1'b0, awq_group_offset};
  wire [21:0] awq_profile_limit = ultra_compact_requant_q
    ? 22'h1f_ffc0 : compact_requant_q ? 22'h1f_ff80 : 22'h1f_ff40;
  wire awq_profile_range_valid = awq_profile_end <= awq_profile_limit;

  wire request_more_panel = request_group_q < group_count_q;
  /* M=1 exposes one complete sixteen-column row.  The existing 32-lane
   * epilogue can consume that row in one issue instead of spending eight
   * issues on the otherwise idle row lanes. */
  wire compact_row_requant = requant_enable_q &&
    topology_q == TOPOLOGY_1X16;
  // This predicate changes only at command admission and group advance.
  // Register it there instead of adding index arithmetic to L1 ready paths.
  wire awq_group_intermediate = awq_group_has_next_q;
  wire [19:0] awq_profile_record_bytes = ultra_compact_requant_q ? 20'd64 :
    compact_requant_q ? 20'd128 : 20'd192;
  wire [1:0] quant_profile_prefetch_beats = compact_requant_q ? 2'd1 :
    2'd2;
  wire quant_profile_prefetch_active = awq_group_intermediate &&
    state_q == npu_matrix_direct_array_pkg::ST_QUANT_DRAIN;
  wire quant_profile_prefetch_complete =
    quant_profile_prefetch_request_count_q >= quant_profile_prefetch_beats &&
    quant_profile_prefetch_response_count_q >= quant_profile_prefetch_beats;
  wire panel_response_error = panel_rsp_status_i != 3'd0;
  logic [1:0] requant_output_dtype;
  logic requant_params_valid;
  logic quant_output_valid;
  // 与重量化生产端、打包消费端使用相同的固定 lane 总宽。
  logic signed [ROW_REQUANT_LANES*32-1:0] quant_result;
  logic [2:0] quant_pairs_per_chunk_minus1;
  logic [2:0] quant_chunk_count_minus1;
  logic [2:0] quant_output_pair;
  logic [1023:0] quant_chunk_data_packed;

  // requant_header_q / requant_entry_q 的唯一写入者是 profile_store；
  // 请求计数与状态机只负责决定何时接收配置响应，不再直接清零或装载缓存。
  npu_matrix_direct_profile_store u_profile_store (
    .clk_i(clk_i), .reset_n(reset_n),
    .clear_i(state_q == npu_matrix_direct_array_pkg::ST_IDLE && task_valid_i),
    .param0_valid_i(state_q == npu_matrix_direct_array_pkg::ST_PARAM_WAIT0 && panel_rsp_valid_i &&
      panel_rsp_ready_o && !panel_response_error),
    .param1_valid_i(state_q == npu_matrix_direct_array_pkg::ST_PARAM_WAIT1 && panel_rsp_valid_i &&
      panel_rsp_ready_o && !panel_response_error),
    .prefetch_valid_i(quant_profile_prefetch_active && panel_rsp_valid_i &&
      panel_rsp_ready_o && !panel_response_error),
    .compact_i(compact_requant_q),
    .ultra_compact_i(ultra_compact_requant_q),
    .prefetch_response_count_i(quant_profile_prefetch_response_count_q),
    .panel_data_i(panel_rsp_rdata_i),
    .header_o(requant_header_q), .entry_o(requant_entry_q)
  );

  npu_matrix_direct_requant_issue #(
    .ROW_REQUANT_LANES(ROW_REQUANT_LANES),
    .W4A8_ONLY(W4A8_ONLY),
    .MQR1_REQUANT_ENABLE(MQR1_REQUANT_ENABLE)
  ) u_requant_issue (
    .clk_i(clk_i), .reset_n(reset_n),
    .issue_i(state_q == npu_matrix_direct_array_pkg::ST_QUANT_ISSUE),
    .flush_i(state_q == npu_matrix_direct_array_pkg::ST_IDLE),
    .compact_row_i(compact_row_requant),
    .compact_requant_i(compact_requant_q),
    .ultra_compact_requant_i(ultra_compact_requant_q),
    .awq_group_intermediate_i(awq_group_intermediate),
    .requant_header_i(requant_header_q),
    .requant_entry_i(requant_entry_q),
    .logical_k_i(logical_k_q),
    .activation_sum_i(activation_sum_q),
    .prior_result_i(prior_result_q),
    .output_low_i(output_low_i), .output_high_i(output_high_i),
    .issue_slice_i(quant_issue_slice_q),
    .issue_pair_i(quant_issue_pair_q),
    .response_count_i(quant_response_count_q[2:0]),
    .chunk_i(quant_chunk_q),
    .output_dtype_o(requant_output_dtype),
    .params_valid_o(requant_params_valid),
    .output_valid_o(quant_output_valid), .result_o(quant_result),
    .pairs_per_chunk_minus1_o(quant_pairs_per_chunk_minus1),
    .chunk_count_minus1_o(quant_chunk_count_minus1),
    .output_pair_o(quant_output_pair)
  );
  npu_matrix_direct_quant_output_pack #(
    .ROW_REQUANT_LANES(ROW_REQUANT_LANES)
  ) u_quant_output_pack (
    .chunk_data_i(quant_chunk_data_q), .quant_result_i(quant_result),
    .compact_row_i(compact_row_requant),
    .output_dtype_i(requant_output_dtype),
    .output_pair_i(quant_output_pair), .logical_n_i(logical_n_q),
    .response_count_i(quant_response_count_q),
    .chunk_data_o(quant_chunk_data_packed)
  );
  wire use_a_cache = topology_q == TOPOLOGY_1X16 &&
                     (w4a8_q || w6a8_q);
  wire a_cache_quant_prefetch_active = quant_profile_prefetch_active &&
    use_a_cache;
  wire a_cache_quant_prefetch_complete = !a_cache_quant_prefetch_active ||
    {5'd0, a_cache_response_count_q} >= group_count_q;
  /* Limit B-panel distance for latency hiding.  It is deliberately not the
   * A-cache safety proof: actual B-only admission below also reserves the
   * datapath-owned cached-A ingress credit. */
  wire a_cache_panel_credit = request_group_q < compute_group_q + 15'(OPERAND_FIFO_DEPTH+1) ||
      (state_q == npu_matrix_direct_array_pkg::ST_COMPUTE && compute_step_ready_i &&
       compute_last_context_o &&
       request_group_q == compute_group_q + 15'(OPERAND_FIFO_DEPTH+1));

  npu_matrix_direct_array_status u_status_outputs (
    .state_i(state_q), .direct_opcode_i(incoming_direct_opcode),
    .status_i(status_q), .fault_addr_i(fault_addr_q), .progress_i(progress_q),
    .dtype_i(dtype_q), .w4a8_i(w4a8_q), .w6a8_i(w6a8_q),
    .topology_i(topology_q), .logical_m_i(logical_m_q),
    .logical_n_i(logical_n_q), .compact_a_i(compact_a_q),
    .use_a_cache_i(use_a_cache), .requant_enable_i(requant_enable_q),
    .compact_c_i(compact_c_q),
    .accum_response_count_i(accum_response_count_q[2:0]),
    .panel_rsp_data_i(panel_rsp_rdata_i),
    .panel_rsp_valid_i(panel_rsp_valid_i),
    .panel_rsp_status_i(panel_rsp_status_i),
    .panel_rsp_ready_i(panel_rsp_ready_o),
    .l1_rsp_valid_i(l1_rsp_valid_i), .l1_rsp_status_i(l1_rsp_status_i),
    .l1_rsp_ready_i(l1_rsp_ready_o), .l1_rsp_data_i(l1_rsp_rdata_i),
    .spatial_context_i(spatial_context_q),
    .spatial_a_group_i(spatial_a_group_q),
    .spatial_b_group_i(spatial_b_group_q),
    .last_a_group_i(last_a_group_q), .last_b_group_i(last_b_group_q),
    .compute_group_i(compute_group_q), .group_count_i(group_count_q),
    .q4_block_partials_i(q4_block_partials_q),
    .q6_block_partials_i(q6_block_partials_q),
    .quant_issue_pair_i(quant_issue_pair_q), .output_pair_i(output_pair_q),
    .compact_row_requant_i(compact_row_requant),
    .task_supported_o(task_supported_o), .task_ready_o(task_ready_o),
    .done_valid_o(done_valid_o), .done_status_o(done_status_o),
    .done_fault_addr_o(done_fault_addr_o), .done_progress_o(done_progress_o),
    .dtype_o(dtype_o), .w4a8_o(w4a8_o), .w6a8_o(w6a8_o),
    .topology_o(topology_o), .logical_m_o(logical_m_o),
    .logical_n_o(logical_n_o), .compact_a_o(compact_a_o),
    .use_a_cache_o(use_a_cache_o), .accum_clear_o(accum_clear_o),
    .accum_restart_o(accum_restart_o),
    .accum_load_valid_o(accum_load_valid_o),
    .accum_load_pair_o(accum_load_pair_o),
    .accum_load_data_o(accum_load_data_o), .compute_step_o(compute_step_o),
    .compute_context_o(compute_context_o),
    .compute_a_group_o(compute_a_group_o),
    .compute_b_group_o(compute_b_group_o),
    .compute_last_context_o(compute_last_context_o),
    .compute_capture_result_o(compute_capture_result_o),
    .output_shift_o(output_shift_o), .output_prepare_o(output_prepare_o),
    .output_pair_select_o(output_pair_select_o),
    .output_compact_row_o(output_compact_row_o),
    .operand_panel_data_o(operand_panel_data_o)
  );

  logic a_cache_profile_prefetch;
  logic a_cache_load_active;
  logic [20:0] a_cache_load_base;

  npu_matrix_direct_l1_interface u_l1_interface (
    .state_i(state_q),
    .compact_a_i(compact_a_q), .compact_c_i(compact_c_q),
    .accumulate_c_i(accumulate_c_q), .requant_enable_i(requant_enable_q),
    .awq_grouped_requant_i(awq_grouped_requant_q),
    .awq_group_intermediate_i(awq_group_intermediate),
    .use_a_cache_i(use_a_cache), .request_more_panel_i(request_more_panel),
    .a_cache_panel_credit_i(a_cache_panel_credit),
    .quant_profile_prefetch_active_i(quant_profile_prefetch_active),
    .a_cache_quant_prefetch_active_i(a_cache_quant_prefetch_active),
    .dtype_i(dtype_q), .a_panel_addr_i(a_panel_addr_q),
    .a_tile_base_i(a_tile_base_q), .b_tile_base_i(b_tile_base_q),
    .c_tile_base_i(c_tile_base_q), .requant_addr_i(requant_addr_q),
    .awq_profile_record_bytes_i(awq_profile_record_bytes),
    .group_count_i(group_count_q), .request_group_i(request_group_q),
    .output_pair_i(output_pair_q), .accum_request_count_i(accum_request_count_q),
    .a_cache_request_count_i(a_cache_request_count_q),
    .a_cache_response_count_i(a_cache_response_count_q[8:0]),
    .quant_profile_prefetch_request_count_i(quant_profile_prefetch_request_count_q),
    .quant_profile_prefetch_beats_i(quant_profile_prefetch_beats),
    .quant_chunk_i(quant_chunk_q), .partial_block_i(partial_block_q),
    .q4_block_partials_i(q4_block_partials_q),
    .q6_block_partials_i(q6_block_partials_q),
    .quant_chunk_data_i(quant_chunk_data_q[63:0]),
    .output_data_ready_i(output_prepare_done_i),
    .output_low_i(output_low_i), .output_high_i(output_high_i),
    .panel_req_ready_i(panel_req_ready_i),
    .a_cache_read_ready_i(a_cache_read_ready_i),
    .panel_rsp_valid_i(panel_rsp_valid_i), .panel_rsp_status_i(panel_rsp_status_i),
    .operand_load_ready_i(operand_load_ready_i),
    .accum_load_ready_i(accum_load_ready_i),
    .l1_rsp_valid_i(l1_rsp_valid_i), .l1_rsp_status_i(l1_rsp_status_i),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .output_word_i({output_high_i[31:0], output_low_i[31:0]}),
    .panel_req_valid_o(panel_req_valid_o), .panel_req_write_o(panel_req_write_o),
    .panel_req_b_only_o(panel_req_b_only_o),
    .panel_req_compact_a_o(panel_req_compact_a_o),
    .panel_req_dtype_o(panel_req_dtype_o),
    .panel_req_a_base_o(panel_req_a_base_o), .panel_req_b_base_o(panel_req_b_base_o),
    .panel_req_c_base_o(panel_req_c_base_o), .panel_req_group_o(panel_req_group_o),
    .panel_req_pair_o(panel_req_pair_o), .panel_req_wdata_o(panel_req_wdata_o),
    .panel_rsp_ready_o(panel_rsp_ready_o),
    .operand_load_valid_o(operand_load_valid_o),
    .l1_req_valid_o(l1_req_valid_o), .l1_req_write_o(l1_req_write_o),
    .l1_req_addr_o(l1_req_addr_o), .l1_req_wdata_o(l1_req_wdata_o),
    .l1_req_wstrb_o(l1_req_wstrb_o), .l1_rsp_ready_o(l1_rsp_ready_o),
    .a_cache_write_valid_o(a_cache_write_valid_o),
    .a_cache_write_index_o(a_cache_write_index_o),
    .a_cache_write_data_o(a_cache_write_data_o),
    .a_cache_read_valid_o(a_cache_read_valid_o),
    .a_cache_read_index_o(a_cache_read_index_o),
    .a_cache_profile_prefetch_o(a_cache_profile_prefetch),
    .a_cache_load_active_o(a_cache_load_active),
    .a_cache_load_base_o(a_cache_load_base)
  );

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      state_q <= npu_matrix_direct_array_pkg::ST_IDLE;
      status_q <= NPU_STATUS_SUCCESS;
      fault_addr_q <= 48'd0;
      progress_q <= 64'd0;
      accumulate_c_q <= 1'b0;
      awq_group_index_q <= 6'd0;
      awq_group_has_next_q <= 1'b0;
      requant_addr_q <= 21'd0;
      a_tile_base_q <= 21'd0;
      a_panel_addr_q <= 21'd0;
      b_tile_base_q <= 21'd0;
      quant_issue_pair_q <= 3'd0;
      quant_issue_slice_q <= 4'd0;
      quant_response_count_q <= 4'd0;
      quant_chunk_q <= 3'd0;
      quant_profile_prefetch_request_count_q <= 2'd0;
      quant_profile_prefetch_response_count_q <= 2'd0;
      quant_results_complete_q <= 1'b0;
      quant_chunk_data_q <= '0;
      request_group_q <= 15'd0;
      compute_group_q <= 15'd0;
      spatial_context_q <= 4'd0;
      spatial_a_group_q <= 4'd0;
      spatial_b_group_q <= 2'd0;
      output_pair_q <= 3'd0;
      output_response_count_q <= 4'd0;
      accum_request_count_q <= 4'd0;
      accum_response_count_q <= 4'd0;
      a_cache_request_count_q <= 10'd0;
      a_cache_response_count_q <= 10'd0;
      partial_block_q <= 7'd0;
      for (integer entry_index = 0; entry_index < 16; entry_index++) begin
        activation_sum_q[entry_index] <= 32'sd0;
        prior_result_q[entry_index] <= 32'sd0;
      end
    end else begin
      case (state_q)
        npu_matrix_direct_array_pkg::ST_IDLE: begin
          status_q <= NPU_STATUS_SUCCESS;
          fault_addr_q <= 48'd0;
          progress_q <= 64'd0;
          if (task_valid_i) begin
              /* Capture first, validate on the following cycle.  This keeps
               * descriptor arithmetic out of every state/data register CE
               * cone while preserving fail-closed standalone behavior. */
              accumulate_c_q <= incoming_accumulate_c;
              awq_group_index_q <= 6'd0;
              awq_group_has_next_q <= incoming_awq_grouped_requant &&
                incoming_k[12:7] > 6'd1;
              requant_addr_q <= incoming_requant_addr;
              a_tile_base_q <= desc_i[64 +: 21];
              a_panel_addr_q <= desc_i[64 +: 21];
              b_tile_base_q <= desc_i[128 +: 21];
              quant_chunk_data_q <= '0;
              for (integer entry_index = 0; entry_index < 16;
                   entry_index++) begin
                activation_sum_q[entry_index] <= 32'sd0;
                prior_result_q[entry_index] <= 32'sd0;
              end
              request_group_q <= 15'd0;
              compute_group_q <= 15'd0;
              spatial_context_q <= 4'd0;
              spatial_a_group_q <= 4'd0;
              spatial_b_group_q <= 2'd0;
              accum_request_count_q <= 4'd0;
              accum_response_count_q <= 4'd0;
              a_cache_request_count_q <= 10'd0;
              a_cache_response_count_q <= 10'd0;
              partial_block_q <= 7'd0;
              state_q <= npu_matrix_direct_array_pkg::ST_VALIDATE;
          end
        end
        npu_matrix_direct_array_pkg::ST_VALIDATE: begin
          if (!incoming_base_valid_q) begin
            status_q <= NPU_STATUS_BAD_DESC;
            state_q <= npu_matrix_direct_array_pkg::ST_DONE;
          end else if (awq_grouped_requant_q)
            state_q <= npu_matrix_direct_array_pkg::ST_VALIDATE_AWQ;
          else if (requant_enable_q)
            state_q <= npu_matrix_direct_array_pkg::ST_PARAM_REQ0;
          else
            state_q <= npu_matrix_direct_array_pkg::ST_TILE_SETUP;
        end
        npu_matrix_direct_array_pkg::ST_VALIDATE_AWQ: begin
          if (!awq_profile_range_valid) begin
            status_q <= NPU_STATUS_BAD_DESC;
            state_q <= npu_matrix_direct_array_pkg::ST_DONE;
          end else if (requant_enable_q)
            state_q <= npu_matrix_direct_array_pkg::ST_PARAM_REQ0;
          else
            state_q <= npu_matrix_direct_array_pkg::ST_TILE_SETUP;
        end
        npu_matrix_direct_array_pkg::ST_PARAM_REQ0: begin
          if (panel_req_valid_o && panel_req_ready_i)
            state_q <= npu_matrix_direct_array_pkg::ST_PARAM_WAIT0;
        end
        npu_matrix_direct_array_pkg::ST_PARAM_WAIT0: begin
          if (panel_rsp_valid_i && panel_rsp_ready_o) begin
            if (panel_response_error) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {27'd0, requant_addr_q};
              state_q <= npu_matrix_direct_array_pkg::ST_DONE;
            end else begin
              if (compact_requant_q) begin
                state_q <= npu_matrix_direct_array_pkg::ST_PARAM_CHECK;
              end else begin
                state_q <= npu_matrix_direct_array_pkg::ST_PARAM_REQ1;
              end
            end
          end
        end
        npu_matrix_direct_array_pkg::ST_PARAM_REQ1: begin
          if (panel_req_valid_o && panel_req_ready_i)
            state_q <= npu_matrix_direct_array_pkg::ST_PARAM_WAIT1;
        end
        npu_matrix_direct_array_pkg::ST_PARAM_WAIT1: begin
          if (panel_rsp_valid_i && panel_rsp_ready_o) begin
            if (panel_response_error) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {26'd0, ({1'b0, requant_addr_q} + 21'd128)};
              state_q <= npu_matrix_direct_array_pkg::ST_DONE;
            end else begin
              state_q <= npu_matrix_direct_array_pkg::ST_PARAM_CHECK;
            end
          end
        end
        npu_matrix_direct_array_pkg::ST_PARAM_CHECK: begin
          if (!requant_params_valid ||
              (awq_group_intermediate &&
               requant_output_dtype != NPU_DTYPE_INT32)) begin
            status_q <= NPU_STATUS_BAD_DESC;
            fault_addr_q <= {27'd0, requant_addr_q};
            state_q <= npu_matrix_direct_array_pkg::ST_DONE;
          end else begin
            state_q <= npu_matrix_direct_array_pkg::ST_TILE_SETUP;
          end
        end
        npu_matrix_direct_array_pkg::ST_TILE_SETUP: begin
          compute_group_q <= 15'd0;
          spatial_context_q <= 4'd0;
          spatial_a_group_q <= 4'd0;
          spatial_b_group_q <= 2'd0;
          accum_request_count_q <= 4'd0;
          accum_response_count_q <= 4'd0;
          /* A continuing K block seeds the PE accumulators from the
           * existing C tile.  A first block instead requests its first A/B
           * panel while the accumulator clear is active. */
          if (accumulate_c_q) begin
            if (compact_c_q ? l1_req_ready_i : panel_req_ready_i) begin
              accum_request_count_q <= 4'd1;
              state_q <= npu_matrix_direct_array_pkg::ST_ACCUM_LOAD;
            end
          end else if (use_a_cache) begin
            if (awq_grouped_requant_q &&
                {5'd0, a_cache_response_count_q} >= group_count_q) begin
              request_group_q <= 15'd0;
              state_q <= npu_matrix_direct_array_pkg::ST_PANEL_PRIME;
            end else begin
              /* Non-grouped Direct commands retain their original serialized
               * cache fill.  Grouped GROUP_REQUANT preserves any profile-overlapped
               * requests and only enters this state to drain late responses. */
              if (!awq_grouped_requant_q) begin
                a_cache_request_count_q <= 10'd0;
                a_cache_response_count_q <= 10'd0;
              end
              state_q <= npu_matrix_direct_array_pkg::ST_A_CACHE_REQ;
            end
          end else if (panel_req_ready_i) begin
            request_group_q <= 15'd1;
            state_q <= npu_matrix_direct_array_pkg::ST_PANEL_WAIT;
          end
        end
        npu_matrix_direct_array_pkg::ST_ACCUM_LOAD: begin
          if ((compact_c_q && l1_req_valid_o && l1_req_ready_i) ||
              (!compact_c_q && panel_req_valid_o && panel_req_ready_i))
            accum_request_count_q <= accum_request_count_q + 1'b1;
          if ((compact_c_q && l1_rsp_valid_i && l1_rsp_ready_o) ||
              (!compact_c_q && panel_rsp_valid_i && panel_rsp_ready_o)) begin
            if (compact_c_q ? l1_rsp_status_i != 3'd0
                            : panel_response_error) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {27'd0, c_tile_base_q[20:0]};
              state_q <= npu_matrix_direct_array_pkg::ST_DONE;
            end else if (accum_response_count_q == 4'd7) begin
              accum_response_count_q <= 4'd8;
              request_group_q <= 15'd0;
              if (use_a_cache) begin
                a_cache_request_count_q <= 10'd0;
                a_cache_response_count_q <= 10'd0;
                state_q <= npu_matrix_direct_array_pkg::ST_A_CACHE_REQ;
              end else begin
                state_q <= npu_matrix_direct_array_pkg::ST_PANEL_PRIME;
              end
            end else begin
              accum_response_count_q <= accum_response_count_q + 1'b1;
            end
          end
        end
        npu_matrix_direct_array_pkg::ST_A_CACHE_REQ: begin
          if (l1_req_valid_o && l1_req_ready_i)
            a_cache_request_count_q <= a_cache_request_count_q + 1'b1;
          if (l1_rsp_valid_i && l1_rsp_ready_o) begin
            if (l1_rsp_status_i != 3'd0) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {26'd0,
                ({1'b0, a_tile_base_q} +
                 (compact_a_q
                   ? {9'd0, a_cache_response_count_q, 3'd0}
                   : {5'd0, a_cache_response_count_q, 7'd0}))};
              state_q <= npu_matrix_direct_array_pkg::ST_DONE;
            end else if ({5'd0, a_cache_response_count_q} + 1'b1 >=
                         group_count_q) begin
              a_cache_request_count_q <= 10'd0;
              a_cache_response_count_q <= 10'd0;
              request_group_q <= 15'd0;
              state_q <= npu_matrix_direct_array_pkg::ST_PANEL_PRIME;
            end else begin
              a_cache_response_count_q <= a_cache_response_count_q + 1'b1;
            end
          end
        end
        npu_matrix_direct_array_pkg::ST_PANEL_PRIME: begin
          if (panel_req_valid_o && panel_req_ready_i) begin
            request_group_q <= 15'd1;
            state_q <= npu_matrix_direct_array_pkg::ST_PANEL_WAIT;
          end
        end
        npu_matrix_direct_array_pkg::ST_PANEL_WAIT: begin
          if (panel_req_valid_o && panel_req_ready_i)
            request_group_q <= request_group_q + 1'b1;
          if (panel_rsp_valid_i && panel_rsp_ready_o) begin
            if (panel_response_error) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {27'd0, a_tile_base_q[20:0]};
              state_q <= npu_matrix_direct_array_pkg::ST_DONE;
            end else begin
              spatial_context_q <= 4'd0;
              spatial_a_group_q <= 4'd0;
              spatial_b_group_q <= 2'd0;
              state_q <= npu_matrix_direct_array_pkg::ST_COMPUTE;
            end
          end
        end
        npu_matrix_direct_array_pkg::ST_COMPUTE: begin
          if (panel_req_valid_o && panel_req_ready_i)
            request_group_q <= request_group_q + 1'b1;
          if (panel_rsp_valid_i && panel_rsp_ready_o && panel_response_error) begin
            status_q <= NPU_STATUS_BUS_SLVERR;
            fault_addr_q <= {27'd0, a_tile_base_q[20:0]};
            state_q <= npu_matrix_direct_array_pkg::ST_DONE;
          end else if (compute_step_ready_i) begin
            if (compute_last_context_o) begin
              spatial_context_q <= 4'd0;
              spatial_a_group_q <= 4'd0;
              spatial_b_group_q <= 2'd0;
              compute_group_q <= compute_group_q + 1'b1;
              if (compute_group_q + 1'b1 >= group_count_q ||
                  ((q4_block_partials_q || q6_block_partials_q) &&
                   compute_group_q[1:0] == 2'd3))
                state_q <= npu_matrix_direct_array_pkg::ST_COMPUTE_DRAIN;
            end else begin
              spatial_context_q <= spatial_context_q + 1'b1;
              if (spatial_b_group_q == last_b_group_q) begin
                spatial_b_group_q <= 2'd0;
                spatial_a_group_q <= spatial_a_group_q + 1'b1;
              end else begin
                spatial_b_group_q <= spatial_b_group_q + 1'b1;
              end
            end
          end
        end
        npu_matrix_direct_array_pkg::ST_COMPUTE_DRAIN: begin
          if (panel_rsp_valid_i && panel_rsp_ready_o &&
              panel_response_error) begin
            status_q <= NPU_STATUS_BUS_SLVERR;
            fault_addr_q <= {27'd0, a_tile_base_q[20:0]};
            state_q <= npu_matrix_direct_array_pkg::ST_DONE;
          end else if (!compute_pipeline_pending_i) begin
            output_pair_q <= 3'd0;
            state_q <= npu_matrix_direct_array_pkg::ST_OUT_PREP;
          end
        end
        npu_matrix_direct_array_pkg::ST_OUT_PREP: begin
          if (output_prepare_done_i) begin
            output_response_count_q <= 4'd0;
            output_pair_q <= 3'd0;
              quant_issue_pair_q <= 3'd0;
              quant_issue_slice_q <= 4'd0;
              quant_response_count_q <= 4'd0;
              quant_chunk_q <= 3'd0;
              quant_profile_prefetch_request_count_q <= 2'd0;
              quant_profile_prefetch_response_count_q <= 2'd0;
              quant_results_complete_q <= 1'b0;
            quant_chunk_data_q <= '0;
            if (result_only_q && topology_q == TOPOLOGY_1X16 &&
                !requant_enable_q && !q4_block_partials_q &&
                !q6_block_partials_q) begin
              // The parent captures the registered raw result at DONE.
              // All operand/capture responses have drained before this point.
              progress_q <= logical_m_q * logical_n_q;
              state_q <= npu_matrix_direct_array_pkg::ST_DONE;
            end else if (requant_enable_q)
              state_q <= npu_matrix_direct_array_pkg::ST_QUANT_ISSUE;
            else
              state_q <= npu_matrix_direct_array_pkg::ST_OUT_STORE;
          end
        end
        npu_matrix_direct_array_pkg::ST_OUT_STORE: begin
          if (((compact_c_q && l1_rsp_valid_i && l1_rsp_ready_o) &&
               l1_rsp_status_i != 3'd0) ||
              ((!compact_c_q && panel_rsp_valid_i && panel_rsp_ready_o) &&
               panel_response_error)) begin
            status_q <= NPU_STATUS_BUS_SLVERR;
            fault_addr_q <= {27'd0, c_tile_base_q[20:0]};
            state_q <= npu_matrix_direct_array_pkg::ST_DONE;
          end else begin
            if ((compact_c_q && l1_rsp_valid_i && l1_rsp_ready_o) ||
                (!compact_c_q && panel_rsp_valid_i && panel_rsp_ready_o))
              output_response_count_q <= output_response_count_q + 1'b1;
            if ((compact_c_q && l1_req_valid_o && l1_req_ready_i) ||
                (!compact_c_q && panel_req_valid_o && panel_req_ready_i)) begin
              if (output_pair_q == 3'd7)
                state_q <= npu_matrix_direct_array_pkg::ST_OUT_WAIT;
              else
                output_pair_q <= output_pair_q + 1'b1;
            end
          end
        end
        npu_matrix_direct_array_pkg::ST_OUT_WAIT: begin
          if ((compact_c_q && l1_rsp_valid_i && l1_rsp_ready_o) ||
              (!compact_c_q && panel_rsp_valid_i && panel_rsp_ready_o)) begin
            if (compact_c_q ? l1_rsp_status_i != 3'd0
                            : panel_response_error) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {27'd0, c_tile_base_q[20:0]};
              state_q <= npu_matrix_direct_array_pkg::ST_DONE;
            end else if (output_response_count_q == 4'd7) begin
              if (q4_block_partials_q || q6_block_partials_q) begin
                progress_q <= progress_q + {59'd0, logical_n_q};
                if (compute_group_q < group_count_q) begin
                  partial_block_q <= partial_block_q + 1'b1;
                  state_q <= npu_matrix_direct_array_pkg::ST_BLOCK_CLEAR;
                end else begin
                  state_q <= npu_matrix_direct_array_pkg::ST_DONE;
                end
              end else begin
                progress_q <= logical_m_q * logical_n_q;
                state_q <= npu_matrix_direct_array_pkg::ST_DONE;
              end
            end else begin
              output_response_count_q <= output_response_count_q + 1'b1;
            end
          end
        end
        npu_matrix_direct_array_pkg::ST_QUANT_ISSUE: begin
          if (compact_row_requant &&
              quant_issue_slice_q < ROW_REQUANT_LAST_SLICE) begin
            /* Feed the next disjoint column slice; every profile field is
             * registered by the epilogue before speculative profile refill. */
            quant_issue_slice_q <= quant_issue_slice_q + 1'b1;
          end else if (compact_row_requant || quant_issue_pair_q ==
              quant_chunk_q * (quant_pairs_per_chunk_minus1 + 1'b1) +
              quant_pairs_per_chunk_minus1) begin
            quant_issue_slice_q <= 4'd0;
            /* The final input has captured all current profile fields.  The
             * drain state may therefore overwrite them with the next group
             * profile without changing any in-flight result. */
            quant_profile_prefetch_request_count_q <= 2'd0;
            quant_profile_prefetch_response_count_q <= 2'd0;
            quant_results_complete_q <= 1'b0;
            if (awq_group_intermediate && use_a_cache) begin
              a_cache_request_count_q <= 10'd0;
              a_cache_response_count_q <= 10'd0;
              for (integer entry_index = 0; entry_index < 16;
                   entry_index++)
                activation_sum_q[entry_index] <= 32'sd0;
            end
            state_q <= npu_matrix_direct_array_pkg::ST_QUANT_DRAIN;
          end else
            quant_issue_pair_q <= quant_issue_pair_q + 1'b1;
        end
        npu_matrix_direct_array_pkg::ST_QUANT_DRAIN: begin
          /* A speculative profile response can legitimately arrive later
           * than the six-stage quant pipeline.  Keep the drain state alive
           * after the final result until every requested beat is accepted;
           * this prevents a late response being mistaken for a normal
           * npu_matrix_direct_array_pkg::ST_PARAM_WAIT response. */
          if (quant_results_complete_q &&
              (!awq_group_intermediate ||
               (quant_profile_prefetch_complete &&
                a_cache_quant_prefetch_complete)))
            state_q <= npu_matrix_direct_array_pkg::ST_QUANT_STORE;
        end
        npu_matrix_direct_array_pkg::ST_QUANT_STORE: begin
          if (awq_group_intermediate) begin
            if (quant_chunk_q == quant_chunk_count_minus1) begin
              progress_q <= progress_q + {54'd0, {5'd0, logical_m_q} * {5'd0, logical_n_q}};
              awq_group_index_q <= awq_group_index_q + 1'b1;
              awq_group_has_next_q <=
                  {1'b0,awq_group_index_q} + 7'd2 < {1'b0,awq_group_count_q};
              requant_addr_q <= requant_addr_q +
                (ultra_compact_requant_q ? 21'd64 :
                 compact_requant_q ? 21'd128 : 21'd192);
              a_tile_base_q <= a_tile_base_q + 21'd128;
              a_panel_addr_q <= a_tile_base_q + 21'd128;
              b_tile_base_q <= b_tile_base_q + 21'd1024;
              accumulate_c_q <= 1'b0;
              request_group_q <= 15'd0;
              compute_group_q <= 15'd0;
              /* The tail prefetch has already filled the next group's
               * roots and sums.  Retain those credits; otherwise retain the
               * original reset-before-profile behavior. */
              if (!a_cache_quant_prefetch_complete) begin
                a_cache_request_count_q <= 10'd0;
                a_cache_response_count_q <= 10'd0;
                for (integer entry_index = 0; entry_index < 16;
                     entry_index++)
                  activation_sum_q[entry_index] <= 32'sd0;
              end
              if (quant_profile_prefetch_complete) begin
                /* npu_matrix_direct_array_pkg::ST_PARAM_CHECK validates the profile captured while the
                 * old epilogue drained.  Keep its entries intact. */
                state_q <= npu_matrix_direct_array_pkg::ST_PARAM_CHECK;
              end else begin
                state_q <= npu_matrix_direct_array_pkg::ST_PARAM_REQ0;
              end
            end else begin
              quant_chunk_q <= quant_chunk_q + 1'b1;
              quant_response_count_q <= 4'd0;
              quant_chunk_data_q <= '0;
              unique case (requant_output_dtype)
                NPU_DTYPE_INT4:
                  quant_issue_pair_q <= 3'd0;
                NPU_DTYPE_INT8:
                  quant_issue_pair_q <= {quant_chunk_q[0] + 1'b1, 2'b00};
                NPU_DTYPE_INT16:
                  quant_issue_pair_q <= {quant_chunk_q[1:0] + 1'b1, 1'b0};
                default:
                  quant_issue_pair_q <= quant_chunk_q + 1'b1;
              endcase
              state_q <= npu_matrix_direct_array_pkg::ST_QUANT_ISSUE;
            end
          end else if (l1_req_valid_o && l1_req_ready_i)
            state_q <= npu_matrix_direct_array_pkg::ST_QUANT_WAIT;
        end
        npu_matrix_direct_array_pkg::ST_QUANT_WAIT: begin
          if (l1_rsp_valid_i && l1_rsp_ready_o) begin
            if (l1_rsp_status_i != 3'd0) begin
              status_q <= NPU_STATUS_BUS_SLVERR;
              fault_addr_q <= {26'd0,
                ({1'b0, c_tile_base_q} +
                 {15'd0, quant_chunk_q, 3'd0})};
              state_q <= npu_matrix_direct_array_pkg::ST_DONE;
            end else if (quant_chunk_q == quant_chunk_count_minus1) begin
              progress_q <= progress_q + {54'd0, {5'd0, logical_m_q} * {5'd0, logical_n_q}};
              state_q <= npu_matrix_direct_array_pkg::ST_DONE;
            end else begin
              quant_chunk_q <= quant_chunk_q + 1'b1;
              if (compact_row_requant) begin
                quant_chunk_data_q <= quant_chunk_data_q >> 64;
                state_q <= npu_matrix_direct_array_pkg::ST_QUANT_STORE;
              end else begin
                quant_response_count_q <= 4'd0;
                quant_chunk_data_q <= '0;
                unique case (requant_output_dtype)
                  NPU_DTYPE_INT4:
                    quant_issue_pair_q <= 3'd0;
                  NPU_DTYPE_INT8:
                    quant_issue_pair_q <= {quant_chunk_q[0] + 1'b1, 2'b00};
                  NPU_DTYPE_INT16:
                    quant_issue_pair_q <= {quant_chunk_q[1:0] + 1'b1, 1'b0};
                  default:
                    quant_issue_pair_q <= quant_chunk_q + 1'b1;
                endcase
                state_q <= npu_matrix_direct_array_pkg::ST_QUANT_ISSUE;
              end
            end
          end
        end
        npu_matrix_direct_array_pkg::ST_BLOCK_CLEAR: begin
          state_q <= npu_matrix_direct_array_pkg::ST_COMPUTE;
        end
        npu_matrix_direct_array_pkg::ST_DONE: begin
          if (done_ready_i)
            state_q <= npu_matrix_direct_array_pkg::ST_IDLE;
        end
        default: state_q <= npu_matrix_direct_array_pkg::ST_IDLE;
      endcase
      if (a_cache_profile_prefetch && l1_req_valid_o && l1_req_ready_i)
        a_cache_request_count_q <= a_cache_request_count_q + 1'b1;
      if (a_cache_profile_prefetch && l1_rsp_valid_i && l1_rsp_ready_o) begin
        if (l1_rsp_status_i != 3'd0) begin
          status_q <= NPU_STATUS_BUS_SLVERR;
          fault_addr_q <= {26'd0,
            ({1'b0, a_cache_load_base} +
             (compact_a_q
               ? {9'd0, a_cache_response_count_q, 3'd0}
               : {5'd0, a_cache_response_count_q, 7'd0}))};
          state_q <= npu_matrix_direct_array_pkg::ST_DONE;
        end else begin
          a_cache_response_count_q <= a_cache_response_count_q + 1'b1;
        end
      end

      if (quant_profile_prefetch_active && panel_req_valid_o &&
          panel_req_ready_i)
        quant_profile_prefetch_request_count_q <=
          quant_profile_prefetch_request_count_q + 1'b1;
      if (quant_profile_prefetch_active && panel_rsp_valid_i &&
          panel_rsp_ready_o) begin
        if (panel_response_error) begin
          status_q <= NPU_STATUS_BUS_SLVERR;
          fault_addr_q <= {25'd0,
            ({2'b0, requant_addr_q} +
             {2'b0, awq_profile_record_bytes} +
             (quant_profile_prefetch_response_count_q[0]
               ? 23'd128 : 23'd0))};
          state_q <= npu_matrix_direct_array_pkg::ST_DONE;
        end else begin
          quant_profile_prefetch_response_count_q <=
            quant_profile_prefetch_response_count_q + 1'b1;
        end
      end

      if (compact_a_q && panel_req_valid_o && panel_req_ready_i &&
          !panel_req_write_o && !panel_req_b_only_o &&
          panel_req_dtype_o != NPU_DTYPE_INT32)
        a_panel_addr_q <= a_panel_addr_q +
                          {12'd0, compact_a_group_bytes_q};

      if (requant_enable_q && a_cache_load_active &&
          l1_rsp_valid_i && l1_rsp_ready_o && l1_rsp_status_i == 3'd0)
        activation_sum_q[0] <= activation_sum_q[0] +
          sum_int8_word(l1_rsp_rdata_i);
      if (requant_enable_q && state_q == npu_matrix_direct_array_pkg::ST_ACCUM_LOAD &&
          l1_rsp_valid_i && l1_rsp_ready_o && l1_rsp_status_i == 3'd0) begin
        prior_result_q[accum_response_count_q*2] <= l1_rsp_rdata_i[31:0];
        prior_result_q[accum_response_count_q*2+1] <= l1_rsp_rdata_i[63:32];
      end
      if (quant_output_valid &&
        !(quant_profile_prefetch_active && panel_rsp_valid_i &&
            panel_rsp_ready_o && panel_response_error)) begin
        if (awq_group_intermediate && compact_row_requant) begin
          for (integer column = 0; column < 16; column++) begin
            if (quant_response_count_q == 4'(column / ROW_REQUANT_LANES))
              prior_result_q[column] <=
                quant_result[(column % ROW_REQUANT_LANES)*32 +: 32];
          end
        end else if (awq_group_intermediate) begin
          prior_result_q[quant_output_pair*2] <= quant_result[31:0];
          prior_result_q[quant_output_pair*2+1] <= quant_result[63:32];
        end
        quant_chunk_data_q <= quant_chunk_data_packed;
        if ((compact_row_requant &&
             quant_response_count_q == ROW_REQUANT_LAST_SLICE) ||
            (!compact_row_requant &&
             quant_response_count_q == {1'b0, quant_pairs_per_chunk_minus1})) begin
          quant_results_complete_q <= 1'b1;
          if (!awq_group_intermediate)
            state_q <= npu_matrix_direct_array_pkg::ST_QUANT_STORE;
        end else
          quant_response_count_q <= quant_response_count_q + 1'b1;
      end
    end
  end

`ifndef SYNTHESIS
  initial begin
    if (!(ROW_REQUANT_LANES == 2 || ROW_REQUANT_LANES == 4 ||
          ROW_REQUANT_LANES == 8 || ROW_REQUANT_LANES == 16))
      $fatal(1, "ROW_REQUANT_LANES must divide a sixteen-column row");
  end
  /* Compact M=1 C is served by the scalar L1 port.  A continuation must
   * consume all eight packed C words before its first operand panel enters
   * the panel path; otherwise a response would be stranded while this state
   * has no panel response consumer. */
  always @(posedge clk_i) begin
    if (compact_c_q && accumulate_c_q &&
        (state_q == npu_matrix_direct_array_pkg::ST_TILE_SETUP || state_q == npu_matrix_direct_array_pkg::ST_ACCUM_LOAD) &&
        panel_req_valid_o)
      $fatal(1, "Direct compact-C continuation issued an operand panel before C load completed");
    if (compact_c_q && accumulate_c_q && state_q == npu_matrix_direct_array_pkg::ST_PANEL_PRIME &&
        accum_response_count_q != 4'd8)
      $fatal(1, "Direct compact-C continuation primed operands before all C words arrived");
    if (a_cache_profile_prefetch &&
        {5'd0, a_cache_request_count_q} > group_count_q)
      $fatal(1, "GROUP_REQUANT A-cache profile prefetch exceeded its group window");
  end
`endif

  // The common engine interface retains the full descriptor. Direct Array
  // uses the panel path for A/B and legacy C, and the scalar L1 path for the
  // compact M=1 C row.
  wire unused_common_interface = ^{command_id_i, desc_i};
endmodule
