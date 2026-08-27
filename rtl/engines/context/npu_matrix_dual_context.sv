module npu_matrix_dual_context #(
  parameter int unsigned PE_OWNER_DEPTH = 8,
  parameter int unsigned L1_OWNER_DEPTH = 8,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64,
  localparam int unsigned PE_COUNT_W =
    (PE_OWNER_DEPTH <= 1) ? 1 : $clog2(PE_OWNER_DEPTH + 1),
  localparam int unsigned L1_COUNT_W =
    (L1_OWNER_DEPTH <= 1) ? 1 : $clog2(L1_OWNER_DEPTH + 1)
) (
  input  logic                       clk_i,
  input  logic                       reset_n,
  input  logic                       protocol_error_clear_i,

  input  logic                       task_valid_i,
  output logic                       task_ready_o,
  input  logic [7:0]                 opcode_i,
  input  logic [11:0]                command_id_i,
  input  logic [2047:0]              desc_i,

  output logic                       done_valid_o,
  input  logic                       done_ready_i,
  output logic [11:0]                done_command_id_o,
  output logic [7:0]                 done_status_o,
  output logic [47:0]                done_fault_addr_o,
  output logic [63:0]                done_progress_o,

  output logic                       pe_req_valid_o,
  input  logic                       pe_req_ready_i,
  output logic [10:0]                pe_req_tag_o,
  output logic                       pe_req_elementwise_o,
  output logic [1:0]                 pe_req_dtype_a_o,
  output logic [1:0]                 pe_req_dtype_b_o,
  output logic [GROUP_COUNT-1:0]     pe_req_group_enable_o,
  output logic [GROUP_OPERAND_W-1:0] pe_req_operand_a_o,
  output logic [GROUP_OPERAND_W-1:0] pe_req_operand_b_o,
  input  logic                       pe_rsp_valid_i,
  input  logic [10:0]                pe_rsp_tag_i,
  input  logic                       pe_rsp_elementwise_i,
  input  logic [1:0]                 pe_rsp_dtype_a_i,
  input  logic [1:0]                 pe_rsp_dtype_b_i,
  input  logic [GROUP_COUNT-1:0]     pe_rsp_group_enable_i,
  input  logic                       pe_rsp_pair_valid_i,
  input  logic                       pe_rsp_error_i,
  input  logic [GROUP_OPERAND_W-1:0]
                                        pe_rsp_dot_contributions_i,
  input  logic [4:0]                 pe_rsp_element_count_i,
  input  logic [511:0]               pe_rsp_elements_i,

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

  input  logic                       pending_write_query_valid_i,
  input  logic [19:0]                pending_write_query_addr_i,
  output logic                       pending_write_hazard_o,

  output logic                       task_accept_valid_o,
  output logic                       task_accept_context_o,
  output logic [1:0]                 context_active_o,
  output logic [11:0]                context0_command_id_o,
  output logic [11:0]                context1_command_id_o,
  output logic [1:0]                 context_pe_req_valid_o,
  output logic [1:0]                 context_pe_accept_o,
  output logic [1:0]                 context_l1_read_valid_o,
  output logic [1:0]                 context_l1_write_valid_o,
  output logic [1:0]                 context_l1_accept_o,
  output logic [PE_COUNT_W-1:0]      pe_outstanding_o,
  output logic [L1_COUNT_W-1:0]      l1_outstanding_o,
  output logic                       protocol_error_o
);

  logic context_task_valid [0:1];
  logic context_task_ready [0:1];
  logic context_local_psum_valid [0:1];
  logic outer_task_supported;
  logic outer_direct_array_candidate;

  logic context_done_valid [0:1];
  logic context_done_ready [0:1];
  logic [7:0] context_done_status [0:1];
  logic [47:0] context_done_fault_addr [0:1];
  logic [63:0] context_done_progress [0:1];

  logic context_pe_req_valid [0:1];
  logic context_pe_req_ready [0:1];
  logic [10:0] context_pe_req_tag [0:1];
  logic context_pe_req_elementwise [0:1];
  logic [1:0] context_pe_req_dtype_a [0:1];
  logic [1:0] context_pe_req_dtype_b [0:1];
  logic [GROUP_COUNT-1:0]
    context_pe_req_group_enable [0:1];
  logic [GROUP_OPERAND_W-1:0]
    context_pe_req_operand_a [0:1];
  logic [GROUP_OPERAND_W-1:0]
    context_pe_req_operand_b [0:1];

  logic context_pe_rsp_valid [0:1];
  logic [10:0] context_pe_rsp_tag [0:1];
  logic context_pe_rsp_elementwise [0:1];
  logic [1:0] context_pe_rsp_dtype_a [0:1];
  logic [1:0] context_pe_rsp_dtype_b [0:1];
  logic [GROUP_COUNT-1:0]
    context_pe_rsp_group_enable [0:1];
  logic context_pe_rsp_pair_valid [0:1];
  logic context_pe_rsp_error [0:1];
  logic [GROUP_OPERAND_W-1:0]
    context_pe_rsp_dot_contributions [0:1];
  logic [4:0] context_pe_rsp_element_count [0:1];
  logic [511:0] context_pe_rsp_elements [0:1];

  logic context_l1_req_valid [0:1];
  logic context_l1_req_ready [0:1];
  logic context_l1_req_write [0:1];
  logic [19:0] context_l1_req_addr [0:1];
  logic [63:0] context_l1_req_wdata [0:1];
  logic [7:0] context_l1_req_wstrb [0:1];
  logic context_l1_rsp_valid [0:1];
  logic context_l1_rsp_ready [0:1];
  logic [63:0] context_l1_rsp_rdata [0:1];
  logic [2:0] context_l1_rsp_status [0:1];
  logic context_l1_issue_valid [0:1];
  logic context_l1_issue_write [0:1];
  logic context_l1_issue_accept [0:1];

  logic dispatch_protocol_error;
  logic pe_protocol_error;
  logic l1_protocol_error;

  initial begin : check_dual_context_parameters
    if (GROUP_COUNT < 4 || GROUP_COUNT > 16)
      $fatal(1, "Matrix dual context supports 4 to 16 groups");
  end

  npu_matrix_context_dispatch u_dispatch (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .protocol_error_clear_i(protocol_error_clear_i),
    .task_valid_i(task_valid_i),
    .task_ready_o(task_ready_o),
    .task_opcode_i(opcode_i),
    .task_command_id_i(command_id_i),
    .context0_task_valid_o(context_task_valid[0]),
    .context0_task_ready_i(context_task_ready[0]),
    .context1_task_valid_o(context_task_valid[1]),
    .context1_task_ready_i(context_task_ready[1]),
    .outer_task_supported_i(outer_task_supported),
    .outer_local_psum_valid_i(
      context_local_psum_valid[0]
    ),
    .context0_done_valid_i(context_done_valid[0]),
    .context0_done_ready_o(context_done_ready[0]),
    .context0_done_status_i(context_done_status[0]),
    .context0_done_fault_addr_i(
      context_done_fault_addr[0]
    ),
    .context0_done_progress_i(context_done_progress[0]),
    .context1_done_valid_i(context_done_valid[1]),
    .context1_done_ready_o(context_done_ready[1]),
    .context1_done_status_i(context_done_status[1]),
    .context1_done_fault_addr_i(
      context_done_fault_addr[1]
    ),
    .context1_done_progress_i(context_done_progress[1]),
    .done_valid_o(done_valid_o),
    .done_ready_i(done_ready_i),
    .done_command_id_o(done_command_id_o),
    .done_status_o(done_status_o),
    .done_fault_addr_o(done_fault_addr_o),
    .done_progress_o(done_progress_o),
    .task_accept_valid_o(task_accept_valid_o),
    .task_accept_context_o(task_accept_context_o),
    .context_active_o(context_active_o),
    .context0_command_id_o(context0_command_id_o),
    .context1_command_id_o(context1_command_id_o),
    .protocol_error_o(dispatch_protocol_error)
  );


  npu_matrix_multi_dtype_outer_engine #(
    .LOCAL_PSUM_ENABLE(1'b1),
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_outer_context (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(context_task_valid[0]),
    .task_ready_o(context_task_ready[0]),
    .opcode_i(opcode_i),
    .command_id_i(command_id_i),
    .desc_i(desc_i),
    .task_supported_o(outer_task_supported),
    .direct_array_candidate_o(outer_direct_array_candidate),
    .local_psum_valid_o(context_local_psum_valid[0]),
    .pe_req_valid_o(context_pe_req_valid[0]),
    .pe_req_ready_i(context_pe_req_ready[0]),
    .pe_req_local_tag_o(context_pe_req_tag[0]),
    .pe_req_elementwise_o(context_pe_req_elementwise[0]),
    .pe_req_dtype_a_o(context_pe_req_dtype_a[0]),
    .pe_req_dtype_b_o(context_pe_req_dtype_b[0]),
    .pe_req_group_enable_o(context_pe_req_group_enable[0]),
    .pe_req_operand_a_o(context_pe_req_operand_a[0]),
    .pe_req_operand_b_o(context_pe_req_operand_b[0]),
    .pe_rsp_valid_i(context_pe_rsp_valid[0]),
    .pe_rsp_local_tag_i(context_pe_rsp_tag[0]),
    .pe_rsp_elementwise_i(context_pe_rsp_elementwise[0]),
    .pe_rsp_dtype_a_i(context_pe_rsp_dtype_a[0]),
    .pe_rsp_dtype_b_i(context_pe_rsp_dtype_b[0]),
    .pe_rsp_group_enable_i(context_pe_rsp_group_enable[0]),
    .pe_rsp_pair_valid_i(context_pe_rsp_pair_valid[0]),
    .pe_rsp_error_i(context_pe_rsp_error[0]),
    .pe_rsp_dot_contributions_i(
      context_pe_rsp_dot_contributions[0]
    ),
    .pe_rsp_element_count_i(context_pe_rsp_element_count[0]),
    .pe_rsp_elements_i(context_pe_rsp_elements[0]),
    .done_valid_o(context_done_valid[0]),
    .done_ready_i(context_done_ready[0]),
    .done_status_o(context_done_status[0]),
    .done_fault_addr_o(context_done_fault_addr[0]),
    .done_progress_o(context_done_progress[0]),
    .l1_req_valid_o(context_l1_req_valid[0]),
    .l1_req_ready_i(context_l1_req_ready[0]),
    .l1_req_write_o(context_l1_req_write[0]),
    .l1_req_addr_o(context_l1_req_addr[0]),
    .l1_req_wdata_o(context_l1_req_wdata[0]),
    .l1_req_wstrb_o(context_l1_req_wstrb[0]),
    .l1_rsp_valid_i(context_l1_rsp_valid[0]),
    .l1_rsp_ready_o(context_l1_rsp_ready[0]),
    .l1_rsp_rdata_i(context_l1_rsp_rdata[0]),
    .l1_rsp_status_i(context_l1_rsp_status[0])
  );

  wire unused_outer_direct_array_candidate =
    outer_direct_array_candidate;

  npu_matrix_scalar_engine u_scalar_context (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(context_task_valid[1]),
    .task_ready_o(context_task_ready[1]),
    .opcode_i(opcode_i),
    .command_id_i(command_id_i),
    .desc_i(desc_i),
    .local_psum_valid_o(context_local_psum_valid[1]),
    .pe_req_valid_o(context_pe_req_valid[1]),
    .pe_req_ready_i(context_pe_req_ready[1]),
    .pe_req_local_tag_o(context_pe_req_tag[1]),
    .pe_req_elementwise_o(context_pe_req_elementwise[1]),
    .pe_req_dtype_a_o(context_pe_req_dtype_a[1]),
    .pe_req_dtype_b_o(context_pe_req_dtype_b[1]),
    .pe_req_group_enable_o(
      context_pe_req_group_enable[1][3:0]
    ),
    .pe_req_operand_a_o(context_pe_req_operand_a[1][255:0]),
    .pe_req_operand_b_o(context_pe_req_operand_b[1][255:0]),
    .pe_rsp_valid_i(context_pe_rsp_valid[1]),
    .pe_rsp_local_tag_i(context_pe_rsp_tag[1]),
    .pe_rsp_elementwise_i(context_pe_rsp_elementwise[1]),
    .pe_rsp_dtype_a_i(context_pe_rsp_dtype_a[1]),
    .pe_rsp_dtype_b_i(context_pe_rsp_dtype_b[1]),
    .pe_rsp_group_enable_i(
      context_pe_rsp_group_enable[1][3:0]
    ),
    .pe_rsp_pair_valid_i(context_pe_rsp_pair_valid[1]),
    .pe_rsp_error_i(context_pe_rsp_error[1]),
    .pe_rsp_dot_contributions_i(
      context_pe_rsp_dot_contributions[1][255:0]
    ),
    .pe_rsp_element_count_i(context_pe_rsp_element_count[1]),
    .pe_rsp_elements_i(context_pe_rsp_elements[1]),
    .done_valid_o(context_done_valid[1]),
    .done_ready_i(context_done_ready[1]),
    .done_status_o(context_done_status[1]),
    .done_fault_addr_o(context_done_fault_addr[1]),
    .done_progress_o(context_done_progress[1]),
    .l1_req_valid_o(context_l1_req_valid[1]),
    .l1_req_ready_i(context_l1_req_ready[1]),
    .l1_req_write_o(context_l1_req_write[1]),
    .l1_req_addr_o(context_l1_req_addr[1]),
    .l1_req_wdata_o(context_l1_req_wdata[1]),
    .l1_req_wstrb_o(context_l1_req_wstrb[1]),
    .l1_rsp_valid_i(context_l1_rsp_valid[1]),
    .l1_rsp_ready_o(context_l1_rsp_ready[1]),
    .l1_rsp_rdata_i(context_l1_rsp_rdata[1]),
    .l1_rsp_status_i(context_l1_rsp_status[1])
  );

  generate
    if (GROUP_COUNT > 4) begin : g_scalar_request_upper_zero
      always_comb begin
        context_pe_req_group_enable[1][GROUP_COUNT-1:4] = '0;
        context_pe_req_operand_a[1][GROUP_OPERAND_W-1:256] = '0;
        context_pe_req_operand_b[1][GROUP_OPERAND_W-1:256] = '0;
      end
    end
  endgenerate

  npu_matrix_context_pe_router #(
    .OWNER_DEPTH(PE_OWNER_DEPTH),
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_pe_router (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .protocol_error_clear_i(protocol_error_clear_i),
    .context0_req_valid_i(context_pe_req_valid[0]),
    .context0_req_ready_o(context_pe_req_ready[0]),
    .context0_req_tag_i(context_pe_req_tag[0]),
    .context0_req_elementwise_i(
      context_pe_req_elementwise[0]
    ),
    .context0_req_dtype_a_i(context_pe_req_dtype_a[0]),
    .context0_req_dtype_b_i(context_pe_req_dtype_b[0]),
    .context0_req_group_enable_i(
      context_pe_req_group_enable[0]
    ),
    .context0_req_operand_a_i(context_pe_req_operand_a[0]),
    .context0_req_operand_b_i(context_pe_req_operand_b[0]),
    .context0_rsp_valid_o(context_pe_rsp_valid[0]),
    .context0_rsp_tag_o(context_pe_rsp_tag[0]),
    .context0_rsp_elementwise_o(
      context_pe_rsp_elementwise[0]
    ),
    .context0_rsp_dtype_a_o(context_pe_rsp_dtype_a[0]),
    .context0_rsp_dtype_b_o(context_pe_rsp_dtype_b[0]),
    .context0_rsp_group_enable_o(
      context_pe_rsp_group_enable[0]
    ),
    .context0_rsp_pair_valid_o(
      context_pe_rsp_pair_valid[0]
    ),
    .context0_rsp_error_o(context_pe_rsp_error[0]),
    .context0_rsp_dot_contributions_o(
      context_pe_rsp_dot_contributions[0]
    ),
    .context0_rsp_element_count_o(
      context_pe_rsp_element_count[0]
    ),
    .context0_rsp_elements_o(context_pe_rsp_elements[0]),
    .context1_req_valid_i(context_pe_req_valid[1]),
    .context1_req_ready_o(context_pe_req_ready[1]),
    .context1_req_tag_i(context_pe_req_tag[1]),
    .context1_req_elementwise_i(
      context_pe_req_elementwise[1]
    ),
    .context1_req_dtype_a_i(context_pe_req_dtype_a[1]),
    .context1_req_dtype_b_i(context_pe_req_dtype_b[1]),
    .context1_req_group_enable_i(
      context_pe_req_group_enable[1]
    ),
    .context1_req_operand_a_i(context_pe_req_operand_a[1]),
    .context1_req_operand_b_i(context_pe_req_operand_b[1]),
    .context1_rsp_valid_o(context_pe_rsp_valid[1]),
    .context1_rsp_tag_o(context_pe_rsp_tag[1]),
    .context1_rsp_elementwise_o(
      context_pe_rsp_elementwise[1]
    ),
    .context1_rsp_dtype_a_o(context_pe_rsp_dtype_a[1]),
    .context1_rsp_dtype_b_o(context_pe_rsp_dtype_b[1]),
    .context1_rsp_group_enable_o(
      context_pe_rsp_group_enable[1]
    ),
    .context1_rsp_pair_valid_o(
      context_pe_rsp_pair_valid[1]
    ),
    .context1_rsp_error_o(context_pe_rsp_error[1]),
    .context1_rsp_dot_contributions_o(
      context_pe_rsp_dot_contributions[1]
    ),
    .context1_rsp_element_count_o(
      context_pe_rsp_element_count[1]
    ),
    .context1_rsp_elements_o(context_pe_rsp_elements[1]),
    .pe_req_valid_o(pe_req_valid_o),
    .pe_req_ready_i(pe_req_ready_i),
    .pe_req_tag_o(pe_req_tag_o),
    .pe_req_elementwise_o(pe_req_elementwise_o),
    .pe_req_dtype_a_o(pe_req_dtype_a_o),
    .pe_req_dtype_b_o(pe_req_dtype_b_o),
    .pe_req_group_enable_o(pe_req_group_enable_o),
    .pe_req_operand_a_o(pe_req_operand_a_o),
    .pe_req_operand_b_o(pe_req_operand_b_o),
    .pe_rsp_valid_i(pe_rsp_valid_i),
    .pe_rsp_tag_i(pe_rsp_tag_i),
    .pe_rsp_elementwise_i(pe_rsp_elementwise_i),
    .pe_rsp_dtype_a_i(pe_rsp_dtype_a_i),
    .pe_rsp_dtype_b_i(pe_rsp_dtype_b_i),
    .pe_rsp_group_enable_i(pe_rsp_group_enable_i),
    .pe_rsp_pair_valid_i(pe_rsp_pair_valid_i),
    .pe_rsp_error_i(pe_rsp_error_i),
    .pe_rsp_dot_contributions_i(
      pe_rsp_dot_contributions_i
    ),
    .pe_rsp_element_count_i(pe_rsp_element_count_i),
    .pe_rsp_elements_i(pe_rsp_elements_i),
    .outstanding_o(pe_outstanding_o),
    .protocol_error_o(pe_protocol_error)
  );

  npu_matrix_context_l1_request_stage #(
    .REQUEST_DEPTH(2),
    .OWNER_DEPTH(L1_OWNER_DEPTH)
  ) u_l1_request_stage (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .protocol_error_clear_i(protocol_error_clear_i),
    .context0_req_valid_i(context_l1_req_valid[0]),
    .context0_req_ready_o(context_l1_req_ready[0]),
    .context0_req_write_i(context_l1_req_write[0]),
    .context0_req_addr_i(context_l1_req_addr[0]),
    .context0_req_wdata_i(context_l1_req_wdata[0]),
    .context0_req_wstrb_i(context_l1_req_wstrb[0]),
    .context0_rsp_valid_o(context_l1_rsp_valid[0]),
    .context0_rsp_ready_i(context_l1_rsp_ready[0]),
    .context0_rsp_rdata_o(context_l1_rsp_rdata[0]),
    .context0_rsp_status_o(context_l1_rsp_status[0]),
    .context1_req_valid_i(context_l1_req_valid[1]),
    .context1_req_ready_o(context_l1_req_ready[1]),
    .context1_req_write_i(context_l1_req_write[1]),
    .context1_req_addr_i(context_l1_req_addr[1]),
    .context1_req_wdata_i(context_l1_req_wdata[1]),
    .context1_req_wstrb_i(context_l1_req_wstrb[1]),
    .context1_rsp_valid_o(context_l1_rsp_valid[1]),
    .context1_rsp_ready_i(context_l1_rsp_ready[1]),
    .context1_rsp_rdata_o(context_l1_rsp_rdata[1]),
    .context1_rsp_status_o(context_l1_rsp_status[1]),
    .context0_issue_valid_o(context_l1_issue_valid[0]),
    .context0_issue_write_o(context_l1_issue_write[0]),
    .context0_issue_accept_o(context_l1_issue_accept[0]),
    .context1_issue_valid_o(context_l1_issue_valid[1]),
    .context1_issue_write_o(context_l1_issue_write[1]),
    .context1_issue_accept_o(context_l1_issue_accept[1]),
    .pending_write_query_valid_i(pending_write_query_valid_i),
    .pending_write_query_addr_i(pending_write_query_addr_i),
    .pending_write_hazard_o(pending_write_hazard_o),
    .l1_req_valid_o(l1_req_valid_o),
    .l1_req_ready_i(l1_req_ready_i),
    .l1_req_write_o(l1_req_write_o),
    .l1_req_addr_o(l1_req_addr_o),
    .l1_req_wdata_o(l1_req_wdata_o),
    .l1_req_wstrb_o(l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i),
    .l1_rsp_ready_o(l1_rsp_ready_o),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .outstanding_o(l1_outstanding_o),
    .protocol_error_o(l1_protocol_error)
  );

  assign context_pe_req_valid_o = {
    context_pe_req_valid[1],
    context_pe_req_valid[0]
  };
  assign context_pe_accept_o = {
    context_pe_req_valid[1] && context_pe_req_ready[1],
    context_pe_req_valid[0] && context_pe_req_ready[0]
  };
  assign context_l1_read_valid_o = {
    context_l1_issue_valid[1] && !context_l1_issue_write[1],
    context_l1_issue_valid[0] && !context_l1_issue_write[0]
  };
  assign context_l1_write_valid_o = {
    context_l1_issue_valid[1] && context_l1_issue_write[1],
    context_l1_issue_valid[0] && context_l1_issue_write[0]
  };
  assign context_l1_accept_o = {
    context_l1_issue_accept[1],
    context_l1_issue_accept[0]
  };
  assign protocol_error_o =
    dispatch_protocol_error ||
    pe_protocol_error ||
    l1_protocol_error;

endmodule
