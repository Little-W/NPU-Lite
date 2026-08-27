/*
 * Integration shell for the multi-dtype outer-product Matrix path.
 * Task sequencing remains in the controller and operand, partial-sum, and
 * arithmetic work is supplied by the data path.
 */
module npu_matrix_multi_dtype_outer_engine #(
  parameter bit LOCAL_PSUM_ENABLE = 1'b1,
  parameter bit DIRECT_ARRAY_ONLY = 1'b0,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64,
  localparam int unsigned GROUP_INDEX_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT),
  localparam int unsigned ROW_COUNT_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT + 1),
  localparam int unsigned COL_COUNT = GROUP_COUNT * 4,
  localparam int unsigned COL_INDEX_W =
    (COL_COUNT <= 1) ? 1 : $clog2(COL_COUNT),
  localparam int unsigned COL_COUNT_W =
    (COL_COUNT <= 1) ? 1 : $clog2(COL_COUNT + 1),
  localparam int unsigned OUTER_PE_COUNT =
    BASE_MUL_ROWS * BASE_MUL_COLS,
  localparam int unsigned OUTER_PE_COUNT_W =
    (OUTER_PE_COUNT <= 1) ? 1 : $clog2(OUTER_PE_COUNT + 1)
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,
  output logic          task_supported_o,
  output logic          direct_array_candidate_o,
  output logic          local_psum_valid_o,

  output logic          pe_req_valid_o,
  input  logic          pe_req_ready_i,
  output logic [10:0]   pe_req_local_tag_o,
  output logic          pe_req_elementwise_o,
  output logic [1:0]    pe_req_dtype_a_o,
  output logic [1:0]    pe_req_dtype_b_o,
  output logic [GROUP_COUNT-1:0] pe_req_group_enable_o,
  output logic [GROUP_OPERAND_W-1:0] pe_req_operand_a_o,
  output logic [GROUP_OPERAND_W-1:0] pe_req_operand_b_o,
  input  logic          pe_rsp_valid_i,
  input  logic [10:0]   pe_rsp_local_tag_i,
  input  logic          pe_rsp_elementwise_i,
  input  logic [1:0]    pe_rsp_dtype_a_i,
  input  logic [1:0]    pe_rsp_dtype_b_i,
  input  logic [GROUP_COUNT-1:0] pe_rsp_group_enable_i,
  input  logic          pe_rsp_pair_valid_i,
  input  logic          pe_rsp_error_i,
  input  logic [GROUP_OPERAND_W-1:0]
                       pe_rsp_dot_contributions_i,
  input  logic [4:0]    pe_rsp_element_count_i,
  input  logic [511:0]  pe_rsp_elements_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [19:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i
);

  localparam logic [4:0] ST_C_RSP = 5'd13;
  localparam logic [4:0] ST_C_FORMAT_WAIT = 5'd14;
  localparam logic [4:0] ST_PSUM_STORE = 5'd19;

  logic [4:0] ctrl_state;
  logic [7:0] ctrl_opcode;
  logic [1:0] ctrl_dtype;
  logic [1:0] ctrl_c_dtype;
  logic [7:0] ctrl_requant_shift;
  logic [31:0] ctrl_matrix_m;
  logic [31:0] ctrl_matrix_n;
  logic [31:0] ctrl_matrix_k;
  logic [31:0] ctrl_lda_bytes;
  logic [31:0] ctrl_ldc_bytes;
  logic [31:0] ctrl_b_n_tiles;
  logic [63:0] ctrl_a_base;
  logic [63:0] ctrl_b_base;
  logic [63:0] ctrl_c_base;
  logic [31:0] ctrl_row_base;
  logic [31:0] ctrl_col_base;
  logic [31:0] ctrl_k_block_base;
  logic [4:0] ctrl_k_step;
  logic [2:0] ctrl_lanes_per_group;
  logic [ROW_COUNT_W-1:0] ctrl_row_parallel;
  logic [ROW_COUNT_W-1:0] ctrl_col_bundle_count;
  logic [COL_COUNT_W-1:0] ctrl_col_span;
  logic [ROW_COUNT_W-1:0] ctrl_valid_rows;
  logic [COL_COUNT_W-1:0] ctrl_valid_cols;
  logic [2:0] ctrl_valid_k;
  logic [GROUP_INDEX_W-1:0] ctrl_a_load_row;
  logic [2:0] ctrl_a_load_k;
  logic [2:0] ctrl_b_load_k;
  logic [COL_INDEX_W-1:0] ctrl_b_load_col;
  logic [GROUP_INDEX_W-1:0] ctrl_output_row;
  logic [COL_INDEX_W-1:0] ctrl_output_col;
  logic [GROUP_INDEX_W-1:0] ctrl_output_issue_row;
  logic [COL_INDEX_W-1:0] ctrl_output_issue_col;
  logic ctrl_output_issue_active;
  logic [7:0] ctrl_pe_request_sequence;
  logic ctrl_array_outer_active;

  logic [63:0] dp_a_beat_addr;
  logic [63:0] dp_b_beat_addr;
  logic [63:0] dp_c_beat_addr;
  logic dp_a_cache_hit;
  logic dp_b_cache_hit;
  logic dp_pe_request_accept;
  logic dp_psum_request_slot_ready;
  logic dp_psum_response_update;
  logic dp_psum_response_error;
  logic dp_psum_block_done;
  logic dp_psum_request_outstanding;
  logic dp_output_accum_add_ready;
  logic dp_output_accum_add_busy;
  logic dp_output_accum_add_last_cycle;
  logic dp_output_pipe_input_ready;
  logic dp_output_pipe_input_accept;
  logic dp_output_pipe_output_valid;
  logic dp_output_pipe_local_accept;
  logic [12:0] dp_output_pipe_tag;
  logic [63:0] dp_c_write_data;
  logic [7:0] dp_c_write_strobe;
  logic [OUTER_PE_COUNT_W-1:0] dp_array_active_pe_count;
  logic [63:0] dp_array_compute_window_cycles;
  logic [63:0] dp_array_active_step_cycles;
  logic [63:0] dp_array_active_pe_slots;
  logic [63:0] dp_array_available_pe_slots;

  npu_matrix_multi_dtype_outer_controller #(
    .LOCAL_PSUM_ENABLE(LOCAL_PSUM_ENABLE),
    .DIRECT_ARRAY_ONLY(DIRECT_ARRAY_ONLY),
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_controller (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(task_valid_i),
    .task_ready_o(task_ready_o),
    .opcode_i(opcode_i),
    .command_id_i(command_id_i),
    .desc_i(desc_i),
    .task_supported_o(task_supported_o),
    .direct_array_candidate_o(direct_array_candidate_o),
    .local_psum_valid_o(local_psum_valid_o),
    .done_valid_o(done_valid_o),
    .done_ready_i(done_ready_i),
    .done_status_o(done_status_o),
    .done_fault_addr_o(done_fault_addr_o),
    .done_progress_o(done_progress_o),
    .l1_req_valid_o(l1_req_valid_o),
    .l1_req_ready_i(l1_req_ready_i),
    .l1_req_write_o(l1_req_write_o),
    .l1_req_addr_o(l1_req_addr_o),
    .l1_req_wdata_o(l1_req_wdata_o),
    .l1_req_wstrb_o(l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i),
    .l1_rsp_ready_o(l1_rsp_ready_o),
    .l1_rsp_status_i(l1_rsp_status_i),
    .state_o(ctrl_state),
    .dp_opcode_o(ctrl_opcode),
    .dp_dtype_o(ctrl_dtype),
    .dp_c_dtype_o(ctrl_c_dtype),
    .dp_requant_shift_o(ctrl_requant_shift),
    .dp_matrix_m_o(ctrl_matrix_m),
    .dp_matrix_n_o(ctrl_matrix_n),
    .dp_matrix_k_o(ctrl_matrix_k),
    .dp_lda_bytes_o(ctrl_lda_bytes),
    .dp_ldc_bytes_o(ctrl_ldc_bytes),
    .dp_b_n_tiles_o(ctrl_b_n_tiles),
    .dp_a_base_o(ctrl_a_base),
    .dp_b_base_o(ctrl_b_base),
    .dp_c_base_o(ctrl_c_base),
    .dp_row_base_o(ctrl_row_base),
    .dp_col_base_o(ctrl_col_base),
    .dp_k_block_base_o(ctrl_k_block_base),
    .dp_k_step_o(ctrl_k_step),
    .dp_lanes_per_group_o(ctrl_lanes_per_group),
    .dp_row_parallel_o(ctrl_row_parallel),
    .dp_col_bundle_count_o(ctrl_col_bundle_count),
    .dp_col_span_o(ctrl_col_span),
    .dp_valid_rows_o(ctrl_valid_rows),
    .dp_valid_cols_o(ctrl_valid_cols),
    .dp_valid_k_o(ctrl_valid_k),
    .dp_a_load_row_o(ctrl_a_load_row),
    .dp_a_load_k_o(ctrl_a_load_k),
    .dp_b_load_k_o(ctrl_b_load_k),
    .dp_b_load_col_o(ctrl_b_load_col),
    .dp_output_row_o(ctrl_output_row),
    .dp_output_col_o(ctrl_output_col),
    .dp_output_issue_row_o(ctrl_output_issue_row),
    .dp_output_issue_col_o(ctrl_output_issue_col),
    .dp_output_issue_active_o(ctrl_output_issue_active),
    .dp_pe_request_sequence_o(ctrl_pe_request_sequence),
    .dp_array_outer_active_o(ctrl_array_outer_active),
    .dp_a_beat_addr_i(dp_a_beat_addr),
    .dp_b_beat_addr_i(dp_b_beat_addr),
    .dp_c_beat_addr_i(dp_c_beat_addr),
    .dp_a_cache_hit_i(dp_a_cache_hit),
    .dp_b_cache_hit_i(dp_b_cache_hit),
    .dp_pe_request_accept_i(dp_pe_request_accept),
    .dp_psum_request_slot_ready_i(dp_psum_request_slot_ready),
    .dp_psum_response_update_i(dp_psum_response_update),
    .dp_psum_response_error_i(dp_psum_response_error),
    .dp_psum_block_done_i(dp_psum_block_done),
    .dp_psum_request_outstanding_i(dp_psum_request_outstanding),
    .dp_output_accum_add_ready_i(dp_output_accum_add_ready),
    .dp_output_accum_add_busy_i(dp_output_accum_add_busy),
    .dp_output_accum_add_last_cycle_i(dp_output_accum_add_last_cycle),
    .dp_output_pipe_input_accept_i(dp_output_pipe_input_accept),
    .dp_output_pipe_output_valid_i(dp_output_pipe_output_valid),
    .dp_output_pipe_local_accept_i(dp_output_pipe_local_accept),
    .dp_output_pipe_tag_i(dp_output_pipe_tag),
    .dp_c_write_data_i(dp_c_write_data),
    .dp_c_write_strobe_i(dp_c_write_strobe),
    .dp_array_active_pe_count_i(dp_array_active_pe_count),
    .dp_array_compute_window_cycles_i(dp_array_compute_window_cycles),
    .dp_array_active_step_cycles_i(dp_array_active_step_cycles),
    .dp_array_active_pe_slots_i(dp_array_active_pe_slots),
    .dp_array_available_pe_slots_i(dp_array_available_pe_slots)
  );

  npu_matrix_multi_dtype_outer_datapath #(
    .LOCAL_PSUM_ENABLE(LOCAL_PSUM_ENABLE),
    .DIRECT_ARRAY_ONLY(DIRECT_ARRAY_ONLY),
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_datapath (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .state_i(ctrl_state),
    .opcode_i(ctrl_opcode),
    .dtype_i(ctrl_dtype),
    .c_dtype_i(ctrl_c_dtype),
    .requant_shift_i(ctrl_requant_shift),
    .matrix_m_i(ctrl_matrix_m),
    .matrix_n_i(ctrl_matrix_n),
    .matrix_k_i(ctrl_matrix_k),
    .lda_bytes_i(ctrl_lda_bytes),
    .ldc_bytes_i(ctrl_ldc_bytes),
    .b_n_tiles_i(ctrl_b_n_tiles),
    .a_base_i(ctrl_a_base),
    .b_base_i(ctrl_b_base),
    .c_base_i(ctrl_c_base),
    .row_base_i(ctrl_row_base),
    .col_base_i(ctrl_col_base),
    .k_block_base_i(ctrl_k_block_base),
    .k_step_i(ctrl_k_step),
    .lanes_per_group_i(ctrl_lanes_per_group),
    .row_parallel_i(ctrl_row_parallel),
    .col_bundle_count_i(ctrl_col_bundle_count),
    .col_span_i(ctrl_col_span),
    .valid_rows_i(ctrl_valid_rows),
    .valid_cols_i(ctrl_valid_cols),
    .valid_k_i(ctrl_valid_k),
    .a_load_row_i(ctrl_a_load_row),
    .a_load_k_i(ctrl_a_load_k),
    .b_load_k_i(ctrl_b_load_k),
    .b_load_col_i(ctrl_b_load_col),
    .output_row_i(ctrl_output_row),
    .output_col_i(ctrl_output_col),
    .output_issue_row_i(ctrl_output_issue_row),
    .output_issue_col_i(ctrl_output_issue_col),
    .output_issue_active_i(ctrl_output_issue_active),
    .pe_request_sequence_i(ctrl_pe_request_sequence),
    .array_outer_active_i(ctrl_array_outer_active),
    .pe_req_ready_i(pe_req_ready_i),
    .pe_rsp_valid_i(pe_rsp_valid_i),
    .pe_rsp_local_tag_i(pe_rsp_local_tag_i),
    .pe_rsp_elementwise_i(pe_rsp_elementwise_i),
    .pe_rsp_dtype_a_i(pe_rsp_dtype_a_i),
    .pe_rsp_dtype_b_i(pe_rsp_dtype_b_i),
    .pe_rsp_group_enable_i(pe_rsp_group_enable_i),
    .pe_rsp_pair_valid_i(pe_rsp_pair_valid_i),
    .pe_rsp_error_i(pe_rsp_error_i),
    .pe_rsp_dot_contributions_i(pe_rsp_dot_contributions_i),
    .pe_rsp_element_count_i(pe_rsp_element_count_i),
    .pe_rsp_elements_i(pe_rsp_elements_i),
    .l1_rsp_valid_i(l1_rsp_valid_i),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .a_beat_addr_o(dp_a_beat_addr),
    .b_beat_addr_o(dp_b_beat_addr),
    .c_beat_addr_o(dp_c_beat_addr),
    .a_cache_hit_o(dp_a_cache_hit),
    .b_cache_hit_o(dp_b_cache_hit),
    .pe_req_valid_o(pe_req_valid_o),
    .pe_req_local_tag_o(pe_req_local_tag_o),
    .pe_req_elementwise_o(pe_req_elementwise_o),
    .pe_req_dtype_a_o(pe_req_dtype_a_o),
    .pe_req_dtype_b_o(pe_req_dtype_b_o),
    .pe_req_group_enable_o(pe_req_group_enable_o),
    .pe_req_operand_a_o(pe_req_operand_a_o),
    .pe_req_operand_b_o(pe_req_operand_b_o),
    .pe_request_accept_o(dp_pe_request_accept),
    .psum_request_slot_ready_o(dp_psum_request_slot_ready),
    .psum_response_update_o(dp_psum_response_update),
    .psum_response_error_o(dp_psum_response_error),
    .psum_block_done_o(dp_psum_block_done),
    .psum_request_outstanding_o(dp_psum_request_outstanding),
    .output_accum_add_ready_o(dp_output_accum_add_ready),
    .output_accum_add_busy_o(dp_output_accum_add_busy),
    .output_accum_add_last_cycle_o(dp_output_accum_add_last_cycle),
    .output_pipe_input_ready_o(dp_output_pipe_input_ready),
    .output_pipe_input_accept_o(dp_output_pipe_input_accept),
    .output_pipe_output_valid_o(dp_output_pipe_output_valid),
    .output_pipe_local_accept_o(dp_output_pipe_local_accept),
    .output_pipe_tag_o(dp_output_pipe_tag),
    .c_write_data_o(dp_c_write_data),
    .c_write_strobe_o(dp_c_write_strobe),
    .array_active_pe_count_o(dp_array_active_pe_count),
    .array_compute_window_cycles_o(dp_array_compute_window_cycles),
    .array_active_step_cycles_o(dp_array_active_step_cycles),
    .array_active_pe_slots_o(dp_array_active_pe_slots),
    .array_available_pe_slots_o(dp_array_available_pe_slots)
  );

  /*
   * Existing tests sample these top-level names while the implementation is
   * divided into controller and data-path modules.
   */
  wire [4:0] state_q = ctrl_state;
  wire array_outer_active_q = ctrl_array_outer_active;
  wire psum_request_outstanding = dp_psum_request_outstanding;
  wire [OUTER_PE_COUNT_W-1:0] array_active_pe_count =
    dp_array_active_pe_count;
  wire [63:0] array_compute_window_cycles =
    dp_array_compute_window_cycles;
  wire [63:0] array_active_step_cycles = dp_array_active_step_cycles;
  wire [63:0] array_active_pe_slots = dp_array_active_pe_slots;
  wire [63:0] array_available_pe_slots =
    dp_array_available_pe_slots;
  wire output_pipe_input_valid = ctrl_output_issue_active;
  wire output_pipe_input_ready = dp_output_pipe_input_ready;
  wire output_pipe_output_valid = dp_output_pipe_output_valid;
  wire output_pipe_output_ready =
    ctrl_state == ST_PSUM_STORE || ctrl_state == ST_C_FORMAT_WAIT ||
    (ctrl_state == ST_C_RSP && l1_rsp_valid_i);
  wire [12:0] output_pipe_tag = dp_output_pipe_tag;
  wire psum_ram_write_en = dp_output_pipe_local_accept;
  wire [11:0] psum_ram_addr = dp_output_pipe_tag[11:0];

  wire incoming_desc_valid = u_controller.incoming_desc_valid;
  wire incoming_accum_valid = u_controller.incoming_accum_valid;
  wire incoming_gemm_int32_valid =
    u_controller.incoming_gemm_int32_valid;
  wire incoming_gemm_narrow_valid =
    u_controller.incoming_gemm_narrow_valid;
  wire incoming_array_outer_desc_valid =
    u_controller.incoming_array_outer_desc_valid;
  wire [63:0] compute_cycle_count = u_controller.compute_cycle_count;
  wire [63:0] base_multiplier_slot_count =
    u_controller.base_multiplier_slot_count;
  wire [63:0] useful_product_count = u_controller.useful_product_count;
  wire [63:0] response_load_overlap_count_q =
    u_controller.response_load_overlap_count_q;
  wire unused_observation_aliases = ^{
    state_q,
    array_outer_active_q,
    psum_request_outstanding,
    array_active_pe_count,
    array_compute_window_cycles,
    array_active_step_cycles,
    array_active_pe_slots,
    array_available_pe_slots,
    output_pipe_input_valid,
    output_pipe_input_ready,
    output_pipe_output_valid,
    output_pipe_output_ready,
    output_pipe_tag,
    psum_ram_write_en,
    psum_ram_addr,
    incoming_desc_valid,
    incoming_accum_valid,
    incoming_gemm_int32_valid,
    incoming_gemm_narrow_valid,
    incoming_array_outer_desc_valid,
    compute_cycle_count,
    base_multiplier_slot_count,
    useful_product_count,
    response_load_overlap_count_q
  };

endmodule
