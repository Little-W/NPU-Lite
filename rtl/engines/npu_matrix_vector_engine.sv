module npu_matrix_vector_engine #(
  parameter int unsigned RESPONSE_TAG_DEPTH = 8,
  parameter int unsigned BYPASS_ENTRIES = 8,
  parameter int unsigned PE_ISSUE_INTERVAL = 1,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64,
  localparam int unsigned TAG_COUNT_W =
    (RESPONSE_TAG_DEPTH <= 1) ? 1 :
    $clog2(RESPONSE_TAG_DEPTH + 1),
  localparam int unsigned BYPASS_COUNT_W =
    (BYPASS_ENTRIES <= 1) ? 1 : $clog2(BYPASS_ENTRIES + 1)
) (
  input  logic                       clk_i,
  input  logic                       reset_n,

  input  logic                       matrix_task_valid_i,
  output logic                       matrix_task_ready_o,
  input  logic [7:0]                 matrix_opcode_i,
  input  logic [11:0]                matrix_command_id_i,
  input  logic [2047:0]              matrix_desc_i,
  output logic                       matrix_done_valid_o,
  input  logic                       matrix_done_ready_i,
  output logic [11:0]                matrix_done_command_id_o,
  output logic [7:0]                 matrix_done_status_o,
  output logic [47:0]                matrix_done_fault_addr_o,
  output logic [63:0]                matrix_done_progress_o,

  input  logic                       vector_task_valid_i,
  output logic                       vector_task_ready_o,
  input  logic [7:0]                 vector_opcode_i,
  input  logic [11:0]                vector_command_id_i,
  input  logic [2047:0]              vector_desc_i,
  output logic                       vector_done_valid_o,
  input  logic                       vector_done_ready_i,
  output logic [7:0]                 vector_done_status_o,
  output logic [47:0]                vector_done_fault_addr_o,
  output logic [63:0]                vector_done_progress_o,

  output logic                       l1_req_valid_o,
  input  logic                       l1_req_ready_i,
  output logic                       l1_req_write_o,
  output logic [19:0]                l1_req_addr_o,
  output logic [63:0]                l1_req_wdata_o,
  output logic [7:0]                 l1_req_wstrb_o,
  input  logic                       l1_rsp_valid_i,
  output logic                       l1_rsp_ready_o,
  input  logic [63:0]                l1_rsp_rdata_i,
  input  logic [2:0]                 l1_rsp_status_i,

  input  logic                       protocol_error_clear_i,
  input  logic                       bypass_clear_i,
  input  logic                       external_write_valid_i,
  input  logic [19:0]                external_write_addr_i,
  input  logic [7:0]                 external_write_byte_mask_i,
  input  logic                       external_write_hazard_valid_i,
  input  logic [19:0]                external_write_hazard_addr_i,

  output logic [31:0]                bypass_hit_count_o,
  output logic [31:0]                vector_l1_count_o,
  output logic [TAG_COUNT_W-1:0]     l1_outstanding_o,
  output logic [BYPASS_COUNT_W-1:0]  bypass_occupancy_o,
  output logic                       protocol_error_o,

  output logic [31:0]                matrix_pe_grant_count_o,
  output logic [31:0]                vector_pe_grant_count_o,
  output logic [31:0]                matrix_pe_wait_cycle_count_o,
  output logic [31:0]                vector_pe_wait_cycle_count_o,
  output logic [31:0]                pe_conflict_cycle_count_o,
  output logic [31:0]                pe_idle_cycle_count_o
);

  logic matrix_l1_req_valid;
  logic matrix_l1_req_ready;
  logic matrix_l1_req_write;
  logic [19:0] matrix_l1_req_addr;
  logic [63:0] matrix_l1_req_wdata;
  logic [7:0] matrix_l1_req_wstrb;
  logic matrix_l1_rsp_valid;
  logic matrix_l1_rsp_ready;
  logic [63:0] matrix_l1_rsp_rdata;
  logic [2:0] matrix_l1_rsp_status;

  logic vector_l1_req_valid;
  logic vector_l1_req_ready;
  logic vector_l1_req_write;
  logic [19:0] vector_l1_req_addr;
  logic [63:0] vector_l1_req_wdata;
  logic [7:0] vector_l1_req_wstrb;
  logic vector_l1_rsp_valid;
  logic vector_l1_rsp_ready;
  logic [63:0] vector_l1_rsp_rdata;
  logic [2:0] vector_l1_rsp_status;

  logic matrix_pe_req_valid;
  logic matrix_pe_req_ready;
  logic [10:0] matrix_pe_req_tag;
  logic matrix_pe_req_elementwise;
  logic [1:0] matrix_pe_req_dtype_a;
  logic [1:0] matrix_pe_req_dtype_b;
  logic [GROUP_COUNT-1:0] matrix_pe_req_group_enable;
  logic [GROUP_OPERAND_W-1:0] matrix_pe_req_operand_a;
  logic [GROUP_OPERAND_W-1:0] matrix_pe_req_operand_b;
  logic matrix_pe_rsp_valid;
  logic [10:0] matrix_pe_rsp_tag;
  logic matrix_pe_rsp_elementwise;
  logic [1:0] matrix_pe_rsp_dtype_a;
  logic [1:0] matrix_pe_rsp_dtype_b;
  logic [GROUP_COUNT-1:0] matrix_pe_rsp_group_enable;
  logic matrix_pe_rsp_pair_valid;
  logic matrix_pe_rsp_error;
  logic [GROUP_OPERAND_W-1:0] matrix_pe_rsp_dot_contributions;
  logic [4:0] matrix_pe_rsp_element_count;
  logic [511:0] matrix_pe_rsp_elements;

  logic matrix_context_protocol_error;
  logic matrix_memory_protocol_error;
  logic matrix_task_accept_valid;
  logic matrix_task_accept_context;
  logic [1:0] matrix_context_active;
  logic [11:0] matrix_context0_command_id;
  logic [11:0] matrix_context1_command_id;
  logic [1:0] matrix_context_pe_req_valid;
  logic [1:0] matrix_context_pe_accept;
  logic [1:0] matrix_context_l1_read_valid;
  logic [1:0] matrix_context_l1_write_valid;
  logic [1:0] matrix_context_l1_accept;
  logic [3:0] matrix_context_pe_outstanding;
  logic [3:0] matrix_context_l1_outstanding;
  logic matrix_pending_write_hazard;
  wire unused_matrix_context_observability = ^{
    matrix_task_accept_valid,
    matrix_task_accept_context,
    matrix_context_active,
    matrix_context0_command_id,
    matrix_context1_command_id,
    matrix_context_pe_req_valid,
    matrix_context_pe_accept,
    matrix_context_l1_read_valid,
    matrix_context_l1_write_valid,
    matrix_context_l1_accept,
    matrix_context_pe_outstanding,
    matrix_context_l1_outstanding
  };

  logic vector_pe_req_valid;
  logic vector_pe_req_ready;
  logic [10:0] vector_pe_req_tag;
  logic vector_pe_req_elementwise;
  logic [1:0] vector_pe_req_dtype_a;
  logic [1:0] vector_pe_req_dtype_b;
  logic [3:0] vector_pe_req_group_enable;
  logic [255:0] vector_pe_req_operand_a;
  logic [255:0] vector_pe_req_operand_b;
  logic [GROUP_COUNT-1:0] vector_pe_req_group_enable_wide;
  logic [GROUP_OPERAND_W-1:0] vector_pe_req_operand_a_wide;
  logic [GROUP_OPERAND_W-1:0] vector_pe_req_operand_b_wide;
  logic vector_pe_rsp_valid;
  logic [10:0] vector_pe_rsp_tag;
  logic vector_pe_rsp_elementwise;
  logic [1:0] vector_pe_rsp_dtype_a;
  logic [1:0] vector_pe_rsp_dtype_b;
  logic [3:0] vector_pe_rsp_group_enable;
  logic [GROUP_COUNT-1:0] vector_pe_rsp_group_enable_wide;
  logic vector_pe_rsp_pair_valid;
  logic vector_pe_rsp_error;
  logic [255:0] vector_pe_rsp_dot_contributions;
  logic [4:0] vector_pe_rsp_element_count;
  logic [511:0] vector_pe_rsp_elements;

  logic mv_l1_req_valid;
  logic mv_l1_req_ready;
  logic mv_l1_req_write;
  logic [19:0] mv_l1_req_addr;
  logic [63:0] mv_l1_req_wdata;
  logic [7:0] mv_l1_req_wstrb;
  logic output_fifo_pending_write_hazard;

  initial begin : check_shared_mac_parameters
    if (BASE_MUL_ROWS == 0)
      $fatal(1, "BASE_MUL_ROWS must be positive");
    if (BASE_MUL_COLS == 0)
      $fatal(1, "BASE_MUL_COLS must be positive");
    if ((BASE_MUL_ROWS % 4) != 0)
      $fatal(1, "BASE_MUL_ROWS must be a multiple of 4");
    if ((BASE_MUL_COLS % 4) != 0)
      $fatal(1, "BASE_MUL_COLS must be a multiple of 4");
    if (GROUP_COUNT < 4)
      $fatal(1, "Vector adapter requires at least 4 groups");
  end

  /*
   * The Vector controller issues four groups.  It uses groups 0 through 3
   * of a larger array; all remaining request groups stay disabled.  Vector
   * responses return the same low four groups to the controller.
   */
  always_comb begin
    vector_pe_req_group_enable_wide = '0;
    vector_pe_req_operand_a_wide = '0;
    vector_pe_req_operand_b_wide = '0;

    vector_pe_req_group_enable_wide[3:0] =
      vector_pe_req_group_enable;
    vector_pe_req_operand_a_wide[255:0] =
      vector_pe_req_operand_a;
    vector_pe_req_operand_b_wide[255:0] =
      vector_pe_req_operand_b;
  end

  assign vector_pe_rsp_group_enable =
    vector_pe_rsp_group_enable_wide[3:0];

  npu_matrix_dual_context #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_matrix_dual_context (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .protocol_error_clear_i(protocol_error_clear_i),
    .task_valid_i(matrix_task_valid_i),
    .task_ready_o(matrix_task_ready_o),
    .opcode_i(matrix_opcode_i),
    .command_id_i(matrix_command_id_i),
    .desc_i(matrix_desc_i),
    .pe_req_valid_o(matrix_pe_req_valid),
    .pe_req_ready_i(matrix_pe_req_ready),
    .pe_req_tag_o(matrix_pe_req_tag),
    .pe_req_elementwise_o(matrix_pe_req_elementwise),
    .pe_req_dtype_a_o(matrix_pe_req_dtype_a),
    .pe_req_dtype_b_o(matrix_pe_req_dtype_b),
    .pe_req_group_enable_o(matrix_pe_req_group_enable),
    .pe_req_operand_a_o(matrix_pe_req_operand_a),
    .pe_req_operand_b_o(matrix_pe_req_operand_b),
    .pe_rsp_valid_i(matrix_pe_rsp_valid),
    .pe_rsp_tag_i(matrix_pe_rsp_tag),
    .pe_rsp_elementwise_i(matrix_pe_rsp_elementwise),
    .pe_rsp_dtype_a_i(matrix_pe_rsp_dtype_a),
    .pe_rsp_dtype_b_i(matrix_pe_rsp_dtype_b),
    .pe_rsp_group_enable_i(matrix_pe_rsp_group_enable),
    .pe_rsp_pair_valid_i(matrix_pe_rsp_pair_valid),
    .pe_rsp_error_i(matrix_pe_rsp_error),
    .pe_rsp_dot_contributions_i(
      matrix_pe_rsp_dot_contributions
    ),
    .pe_rsp_element_count_i(matrix_pe_rsp_element_count),
    .pe_rsp_elements_i(matrix_pe_rsp_elements),
    .done_valid_o(matrix_done_valid_o),
    .done_ready_i(matrix_done_ready_i),
    .done_command_id_o(matrix_done_command_id_o),
    .done_status_o(matrix_done_status_o),
    .done_fault_addr_o(matrix_done_fault_addr_o),
    .done_progress_o(matrix_done_progress_o),
    .l1_req_valid_o(matrix_l1_req_valid),
    .l1_req_ready_i(matrix_l1_req_ready),
    .l1_req_write_o(matrix_l1_req_write),
    .l1_req_addr_o(matrix_l1_req_addr),
    .l1_req_wdata_o(matrix_l1_req_wdata),
    .l1_req_wstrb_o(matrix_l1_req_wstrb),
    .l1_rsp_valid_i(matrix_l1_rsp_valid),
    .l1_rsp_ready_o(matrix_l1_rsp_ready),
    .l1_rsp_rdata_i(matrix_l1_rsp_rdata),
    .l1_rsp_status_i(matrix_l1_rsp_status),
    .pending_write_query_valid_i(
      vector_l1_req_valid
    ),
    .pending_write_query_addr_i(vector_l1_req_addr),
    .pending_write_hazard_o(matrix_pending_write_hazard),
    .task_accept_valid_o(matrix_task_accept_valid),
    .task_accept_context_o(matrix_task_accept_context),
    .context_active_o(matrix_context_active),
    .context0_command_id_o(matrix_context0_command_id),
    .context1_command_id_o(matrix_context1_command_id),
    .context_pe_req_valid_o(matrix_context_pe_req_valid),
    .context_pe_accept_o(matrix_context_pe_accept),
    .context_l1_read_valid_o(matrix_context_l1_read_valid),
    .context_l1_write_valid_o(matrix_context_l1_write_valid),
    .context_l1_accept_o(matrix_context_l1_accept),
    .pe_outstanding_o(matrix_context_pe_outstanding),
    .l1_outstanding_o(matrix_context_l1_outstanding),
    .protocol_error_o(matrix_context_protocol_error)
  );

  npu_vector_engine u_vector_controller (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(vector_task_valid_i),
    .task_ready_o(vector_task_ready_o),
    .opcode_i(vector_opcode_i),
    .command_id_i(vector_command_id_i),
    .desc_i(vector_desc_i),
    .done_valid_o(vector_done_valid_o),
    .done_ready_i(vector_done_ready_i),
    .done_status_o(vector_done_status_o),
    .done_fault_addr_o(vector_done_fault_addr_o),
    .done_progress_o(vector_done_progress_o),
    .l1_req_valid_o(vector_l1_req_valid),
    .l1_req_ready_i(vector_l1_req_ready),
    .l1_req_write_o(vector_l1_req_write),
    .l1_req_addr_o(vector_l1_req_addr),
    .l1_req_wdata_o(vector_l1_req_wdata),
    .l1_req_wstrb_o(vector_l1_req_wstrb),
    .l1_rsp_valid_i(vector_l1_rsp_valid),
    .l1_rsp_ready_o(vector_l1_rsp_ready),
    .l1_rsp_rdata_i(vector_l1_rsp_rdata),
    .l1_rsp_status_i(vector_l1_rsp_status),
    .pe_req_valid_o(vector_pe_req_valid),
    .pe_req_ready_i(vector_pe_req_ready),
    .pe_req_local_tag_o(vector_pe_req_tag),
    .pe_req_elementwise_o(vector_pe_req_elementwise),
    .pe_req_dtype_a_o(vector_pe_req_dtype_a),
    .pe_req_dtype_b_o(vector_pe_req_dtype_b),
    .pe_req_group_enable_o(vector_pe_req_group_enable),
    .pe_req_operand_a_o(vector_pe_req_operand_a),
    .pe_req_operand_b_o(vector_pe_req_operand_b),
    .pe_rsp_valid_i(vector_pe_rsp_valid),
    .pe_rsp_local_tag_i(vector_pe_rsp_tag),
    .pe_rsp_elementwise_i(vector_pe_rsp_elementwise),
    .pe_rsp_dtype_a_i(vector_pe_rsp_dtype_a),
    .pe_rsp_dtype_b_i(vector_pe_rsp_dtype_b),
    .pe_rsp_group_enable_i(vector_pe_rsp_group_enable),
    .pe_rsp_pair_valid_i(vector_pe_rsp_pair_valid),
    .pe_rsp_error_i(vector_pe_rsp_error),
    .pe_rsp_dot_contributions_i(
      vector_pe_rsp_dot_contributions
    ),
    .pe_rsp_element_count_i(vector_pe_rsp_element_count),
    .pe_rsp_elements_i(vector_pe_rsp_elements)
  );

  npu_mv_shared_mac #(
    .ISSUE_INTERVAL(PE_ISSUE_INTERVAL),
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_shared_mac (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .matrix_req_valid_i(matrix_pe_req_valid),
    .matrix_req_ready_o(matrix_pe_req_ready),
    .matrix_req_tag_i(matrix_pe_req_tag),
    .matrix_req_elementwise_i(matrix_pe_req_elementwise),
    .matrix_req_dtype_a_i(matrix_pe_req_dtype_a),
    .matrix_req_dtype_b_i(matrix_pe_req_dtype_b),
    .matrix_req_group_enable_i(matrix_pe_req_group_enable),
    .matrix_req_operand_a_i(matrix_pe_req_operand_a),
    .matrix_req_operand_b_i(matrix_pe_req_operand_b),
    .matrix_rsp_valid_o(matrix_pe_rsp_valid),
    .matrix_rsp_tag_o(matrix_pe_rsp_tag),
    .matrix_rsp_elementwise_o(matrix_pe_rsp_elementwise),
    .matrix_rsp_dtype_a_o(matrix_pe_rsp_dtype_a),
    .matrix_rsp_dtype_b_o(matrix_pe_rsp_dtype_b),
    .matrix_rsp_group_enable_o(matrix_pe_rsp_group_enable),
    .matrix_rsp_pair_valid_o(matrix_pe_rsp_pair_valid),
    .matrix_rsp_error_o(matrix_pe_rsp_error),
    .matrix_rsp_dot_contributions_o(
      matrix_pe_rsp_dot_contributions
    ),
    .matrix_rsp_element_count_o(matrix_pe_rsp_element_count),
    .matrix_rsp_elements_o(matrix_pe_rsp_elements),
    .vector_req_valid_i(vector_pe_req_valid),
    .vector_req_ready_o(vector_pe_req_ready),
    .vector_req_tag_i(vector_pe_req_tag),
    .vector_req_elementwise_i(vector_pe_req_elementwise),
    .vector_req_dtype_a_i(vector_pe_req_dtype_a),
    .vector_req_dtype_b_i(vector_pe_req_dtype_b),
    .vector_req_group_enable_i(
      vector_pe_req_group_enable_wide
    ),
    .vector_req_operand_a_i(vector_pe_req_operand_a_wide),
    .vector_req_operand_b_i(vector_pe_req_operand_b_wide),
    .vector_rsp_valid_o(vector_pe_rsp_valid),
    .vector_rsp_tag_o(vector_pe_rsp_tag),
    .vector_rsp_elementwise_o(vector_pe_rsp_elementwise),
    .vector_rsp_dtype_a_o(vector_pe_rsp_dtype_a),
    .vector_rsp_dtype_b_o(vector_pe_rsp_dtype_b),
    .vector_rsp_group_enable_o(
      vector_pe_rsp_group_enable_wide
    ),
    .vector_rsp_pair_valid_o(vector_pe_rsp_pair_valid),
    .vector_rsp_error_o(vector_pe_rsp_error),
    .vector_rsp_dot_contributions_o(
      vector_pe_rsp_dot_contributions
    ),
    .vector_rsp_element_count_o(vector_pe_rsp_element_count),
    .vector_rsp_elements_o(vector_pe_rsp_elements),
    .matrix_grant_count_o(matrix_pe_grant_count_o),
    .vector_grant_count_o(vector_pe_grant_count_o),
    .matrix_wait_cycle_count_o(
      matrix_pe_wait_cycle_count_o
    ),
    .vector_wait_cycle_count_o(
      vector_pe_wait_cycle_count_o
    ),
    .request_conflict_cycle_count_o(
      pe_conflict_cycle_count_o
    ),
    .pe_idle_cycle_count_o(pe_idle_cycle_count_o)
  );

  npu_mv_memory_path #(
    .RESPONSE_TAG_DEPTH(RESPONSE_TAG_DEPTH),
    .BYPASS_ENTRIES(BYPASS_ENTRIES)
  ) u_memory_path (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .protocol_error_clear_i(protocol_error_clear_i),
    .matrix_req_valid_i(matrix_l1_req_valid),
    .matrix_req_ready_o(matrix_l1_req_ready),
    .matrix_req_write_i(matrix_l1_req_write),
    .matrix_req_addr_i(matrix_l1_req_addr),
    .matrix_req_wdata_i(matrix_l1_req_wdata),
    .matrix_req_wstrb_i(matrix_l1_req_wstrb),
    .matrix_pending_write_hazard_i(
      matrix_pending_write_hazard
    ),
    .matrix_rsp_valid_o(matrix_l1_rsp_valid),
    .matrix_rsp_ready_i(matrix_l1_rsp_ready),
    .matrix_rsp_rdata_o(matrix_l1_rsp_rdata),
    .matrix_rsp_status_o(matrix_l1_rsp_status),
    .vector_req_valid_i(vector_l1_req_valid),
    .vector_req_ready_o(vector_l1_req_ready),
    .vector_req_write_i(vector_l1_req_write),
    .vector_req_addr_i(vector_l1_req_addr),
    .vector_req_wdata_i(vector_l1_req_wdata),
    .vector_req_wstrb_i(vector_l1_req_wstrb),
    .vector_rsp_valid_o(vector_l1_rsp_valid),
    .vector_rsp_ready_i(vector_l1_rsp_ready),
    .vector_rsp_rdata_o(vector_l1_rsp_rdata),
    .vector_rsp_status_o(vector_l1_rsp_status),
    .l1_req_valid_o(mv_l1_req_valid),
    .l1_req_ready_i(mv_l1_req_ready),
    .l1_req_write_o(mv_l1_req_write),
    .l1_req_addr_o(mv_l1_req_addr),
    .l1_req_wdata_o(mv_l1_req_wdata),
    .l1_req_wstrb_o(mv_l1_req_wstrb),
    .l1_rsp_valid_i(l1_rsp_valid_i),
    .l1_rsp_ready_o(l1_rsp_ready_o),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .bypass_clear_i(bypass_clear_i),
    .external_write_valid_i(external_write_valid_i),
    .external_write_addr_i(external_write_addr_i),
    .external_write_byte_mask_i(external_write_byte_mask_i),
    .external_write_hazard_valid_i(
      external_write_hazard_valid_i
    ),
    .external_write_hazard_addr_i(
      external_write_hazard_addr_i
    ),
    .bypass_hit_count_o(bypass_hit_count_o),
    .vector_l1_count_o(vector_l1_count_o),
    .outstanding_o(l1_outstanding_o),
    .bypass_occupancy_o(bypass_occupancy_o),
    .protocol_error_o(matrix_memory_protocol_error)
  );

  npu_mv_l1_request_fifo #(
    .DEPTH(2)
  ) u_l1_request_fifo (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .s_valid_i(mv_l1_req_valid),
    .s_ready_o(mv_l1_req_ready),
    .s_write_i(mv_l1_req_write),
    .s_addr_i(mv_l1_req_addr),
    .s_wdata_i(mv_l1_req_wdata),
    .s_wstrb_i(mv_l1_req_wstrb),
    .m_valid_o(l1_req_valid_o),
    .m_ready_i(l1_req_ready_i),
    .m_write_o(l1_req_write_o),
    .m_addr_o(l1_req_addr_o),
    .m_wdata_o(l1_req_wdata_o),
    .m_wstrb_o(l1_req_wstrb_o),
    .pending_write_query_valid_i(1'b0),
    .pending_write_query_addr_i(20'd0),
    .pending_write_hazard_o(output_fifo_pending_write_hazard)
  );

  assign protocol_error_o =
    matrix_context_protocol_error || matrix_memory_protocol_error;

  wire unused_output_fifo_pending_write_hazard =
    output_fifo_pending_write_hazard;

  generate
    if (GROUP_COUNT > 4) begin : g_unused_upper_shared_mac_response
      wire unused_upper_shared_mac_response = ^{
        vector_pe_rsp_group_enable_wide[GROUP_COUNT-1:4]
      };
    end
  endgenerate

endmodule
