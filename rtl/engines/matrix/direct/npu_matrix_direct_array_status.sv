/* Direct Array 的命令状态、累加器和阵列控制输出适配。 */
module npu_matrix_direct_array_status (
  input  npu_matrix_direct_array_pkg::direct_state_t state_i,
  input  logic direct_opcode_i,
  input  logic [7:0] status_i,
  input  logic [47:0] fault_addr_i,
  input  logic [63:0] progress_i,
  input  logic [1:0] dtype_i,
  input  logic w4a8_i,
  input  logic w6a8_i,
  input  logic [1:0] topology_i,
  input  logic [4:0] logical_m_i,
  input  logic [4:0] logical_n_i,
  input  logic compact_a_i,
  input  logic use_a_cache_i,
  input  logic requant_enable_i,
  input  logic compact_c_i,
  input  logic [2:0] accum_response_count_i,
  input  logic [2047:0] panel_rsp_data_i,
  input  logic panel_rsp_valid_i,
  input  logic [2:0] panel_rsp_status_i,
  input  logic panel_rsp_ready_i,
  input  logic l1_rsp_valid_i,
  input  logic [2:0] l1_rsp_status_i,
  input  logic l1_rsp_ready_i,
  input  logic [63:0] l1_rsp_data_i,
  input  logic [3:0] spatial_context_i,
  input  logic [3:0] spatial_a_group_i,
  input  logic [1:0] spatial_b_group_i,
  input  logic [3:0] last_a_group_i,
  input  logic [1:0] last_b_group_i,
  input  logic [14:0] compute_group_i,
  input  logic [14:0] group_count_i,
  input  logic q4_block_partials_i,
  input  logic q6_block_partials_i,
  input  logic [2:0] quant_issue_pair_i,
  input  logic [2:0] output_pair_i,
  input  logic compact_row_requant_i,
  output logic task_supported_o,
  output logic task_ready_o,
  output logic done_valid_o,
  output logic [7:0] done_status_o,
  output logic [47:0] done_fault_addr_o,
  output logic [63:0] done_progress_o,
  output logic [1:0] dtype_o,
  output logic w4a8_o,
  output logic w6a8_o,
  output logic [1:0] topology_o,
  output logic [4:0] logical_m_o,
  output logic [4:0] logical_n_o,
  output logic compact_a_o,
  output logic use_a_cache_o,
  output logic accum_clear_o,
  output logic accum_restart_o,
  output logic accum_load_valid_o,
  output logic [2:0] accum_load_pair_o,
  output logic [1023:0] accum_load_data_o,
  output logic compute_step_o,
  output logic [3:0] compute_context_o,
  output logic [3:0] compute_a_group_o,
  output logic [1:0] compute_b_group_o,
  output logic compute_last_context_o,
  output logic compute_capture_result_o,
  output logic output_shift_o,
  output logic output_prepare_o,
  output logic [2:0] output_pair_select_o,
  output logic output_compact_row_o,
  output logic [2047:0] operand_panel_data_o
);
  import npu_matrix_direct_array_pkg::*;

  wire panel_response_error = panel_rsp_status_i != 3'd0;
  assign task_supported_o = direct_opcode_i;
  assign task_ready_o = state_i == ST_IDLE;
  assign done_valid_o = state_i == ST_DONE;
  assign done_status_o = status_i;
  assign done_fault_addr_o = fault_addr_i;
  assign done_progress_o = progress_i;
  assign dtype_o = dtype_i;
  assign w4a8_o = w4a8_i;
  assign w6a8_o = w6a8_i;
  assign topology_o = topology_i;
  assign logical_m_o = logical_m_i;
  assign logical_n_o = logical_n_i;
  assign compact_a_o = compact_a_i;
  assign use_a_cache_o = use_a_cache_i;
  assign accum_clear_o = state_i == ST_TILE_SETUP;
  assign accum_restart_o = state_i == ST_BLOCK_CLEAR;
  assign accum_load_valid_o = !requant_enable_i &&
    state_i == ST_ACCUM_LOAD &&
    (compact_c_i
      ? (l1_rsp_valid_i && l1_rsp_ready_i && l1_rsp_status_i == 3'd0)
      : (panel_rsp_valid_i && panel_rsp_ready_i && !panel_response_error));
  assign accum_load_pair_o = accum_response_count_i;
  always_comb begin
    accum_load_data_o = panel_rsp_data_i[1023:0];
    if (compact_c_i) begin
      accum_load_data_o = '0;
      accum_load_data_o[63:0] = l1_rsp_data_i;
    end
  end
  assign compute_step_o = state_i == ST_COMPUTE;
  assign compute_context_o = spatial_context_i;
  assign compute_a_group_o = spatial_a_group_i;
  assign compute_b_group_o = spatial_b_group_i;
  assign compute_last_context_o = spatial_a_group_i == last_a_group_i &&
    spatial_b_group_i == last_b_group_i;
  assign compute_capture_result_o = state_i == ST_COMPUTE &&
    (compute_group_i + 1'b1 >= group_count_i ||
     ((q4_block_partials_i || q6_block_partials_i) &&
      compute_group_i[1:0] == 2'd3));
  assign output_shift_o = 1'b0;
  assign output_prepare_o = state_i == ST_OUT_PREP || state_i == ST_OUT_STORE;
  assign output_pair_select_o = state_i == ST_QUANT_ISSUE
    ? quant_issue_pair_i : output_pair_i;
  assign output_compact_row_o = compact_row_requant_i &&
    (state_i == ST_QUANT_ISSUE || state_i == ST_QUANT_DRAIN);
  assign operand_panel_data_o = panel_rsp_data_i;
endmodule
