module npu_matrix_vector_engine #(
  parameter int unsigned PHYSICAL_PE_COUNT = 16,
  parameter int unsigned FAST_L1_DATA_W = 256,
  parameter int unsigned RESPONSE_TAG_DEPTH = 2,
  parameter int unsigned L1_PORTS = 2,
  parameter int unsigned BYPASS_ENTRIES = 8,
  parameter int unsigned PE_ISSUE_INTERVAL = 1,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  parameter bit SCALAR_ENABLE = 1'b1,
  parameter bit VECTOR_ENABLE = 1'b1,
  parameter bit MATRIX_W4A8_ONLY = 1'b0,
  parameter bit MATRIX_MQR1_REQUANT_ENABLE = 1'b1,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned TAG_COUNT_W =
    (RESPONSE_TAG_DEPTH <= 1) ? 1 :
    $clog2(L1_PORTS * RESPONSE_TAG_DEPTH + 1),
  localparam int unsigned BYPASS_COUNT_W =
    (BYPASS_ENTRIES <= 1) ? 1 : $clog2(BYPASS_ENTRIES + 1)
) (
  input  logic                       clk_i,
  input  logic                       reset_n,
  output logic fast_l1_req_valid_o,input logic fast_l1_req_ready_i,
  output logic [20:0] fast_l1_req_addr_o,
  output logic [FAST_L1_DATA_W/64-1:0] fast_l1_req_mask_o,
  input logic fast_l1_rsp_valid_i,output logic fast_l1_rsp_ready_o,
  input logic [FAST_L1_DATA_W-1:0] fast_l1_rsp_data_i,input logic [2:0] fast_l1_rsp_status_i,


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

  output logic [L1_PORTS*1-1:0] l1_req_valid_o,
  input  logic [L1_PORTS*1-1:0] l1_req_ready_i,
  output logic [L1_PORTS*1-1:0] l1_req_write_o,
  output logic [L1_PORTS*21-1:0] l1_req_addr_o,
  output logic [L1_PORTS*64-1:0] l1_req_wdata_o,
  output logic [L1_PORTS*8-1:0] l1_req_wstrb_o,
  input  logic [L1_PORTS*1-1:0] l1_rsp_valid_i,
  output logic [L1_PORTS*1-1:0] l1_rsp_ready_o,
  input  logic [L1_PORTS*64-1:0] l1_rsp_rdata_i,
  input  logic [L1_PORTS*3-1:0] l1_rsp_status_i,

  output logic                       panel_req_valid_o,
  input  logic                       panel_req_ready_i,
  output logic                       panel_req_write_o,
  output logic                       panel_req_b_only_o,
  output logic                       panel_req_compact_a_o,
  output logic [1:0]                 panel_req_dtype_o,
  output logic [20:0]                panel_req_a_base_o,
  output logic [20:0]                panel_req_b_base_o,
  output logic [20:0]                panel_req_c_base_o,
  output logic [14:0]                panel_req_group_o,
  output logic [2:0]                 panel_req_pair_o,
  output logic [16*64-1:0]           panel_req_wdata_o,
  input  logic                       panel_rsp_valid_i,
  output logic                       panel_rsp_ready_o,
  input  logic [32*64-1:0]           panel_rsp_rdata_i,
  input  logic [2:0]                 panel_rsp_status_i,

  input  logic                       protocol_error_clear_i,
  input  logic                       bypass_clear_i,
  input  logic                       external_write_valid_i,
  input  logic [20:0]                external_write_addr_i,
  input  logic [7:0]                 external_write_byte_mask_i,
  input  logic                       external_write_hazard_valid_i,
  input  logic [20:0]                external_write_hazard_addr_i,
  input  logic                       external_write_hazard_all_i,

  output logic [31:0]                bypass_hit_count_o,
  output logic [31:0]                vector_l1_count_o,
  output logic [TAG_COUNT_W-1:0]     l1_outstanding_o,
  output logic [BYPASS_COUNT_W-1:0]  bypass_occupancy_o,
  output logic                       protocol_error_o,

  output logic [31:0]                matrix_pe_grant_count_o,
  output logic [63:0]                matrix_compute_window_cycles_o,
  output logic [63:0]                matrix_active_step_cycles_o,
  output logic [63:0]                matrix_active_pe_slots_o,
  output logic [63:0]                matrix_available_pe_slots_o,
  output npu_rtl_pkg::npu_numeric_event_t numeric_event_o,
  output logic [31:0]                vector_pe_grant_count_o,
  output logic [31:0]                matrix_pe_wait_cycle_count_o,
  output logic [31:0]                vector_pe_wait_cycle_count_o,
  output logic [31:0]                pe_conflict_cycle_count_o,
  output logic [31:0]                pe_idle_cycle_count_o
);

  import npu_engine_pkg::*;

  logic matrix_l1_req_valid;
  logic matrix_l1_req_ready;
  logic matrix_l1_req_write;
  logic [20:0] matrix_l1_req_addr;
  logic [63:0] matrix_l1_req_wdata;
  logic [7:0] matrix_l1_req_wstrb;
  logic matrix_l1_rsp_valid;
  logic matrix_l1_rsp_ready;
  logic [63:0] matrix_l1_rsp_rdata;
  logic [2:0] matrix_l1_rsp_status;

  logic vector_l1_req_valid;
  logic vector_l1_req_ready;
  logic vector_l1_req_write;
  logic [20:0] vector_l1_req_addr;
  logic [63:0] vector_l1_req_wdata;
  logic [7:0] vector_l1_req_wstrb;
  logic vector_l1_rsp_valid;
  logic vector_l1_rsp_ready;
  logic [63:0] vector_l1_rsp_rdata;
  logic [2:0] vector_l1_rsp_status;
  logic vector_fast_pair_req_valid;
  logic vector_fast_pair_req_ready;
  logic [20:0] vector_fast_pair_src0_addr;
  logic [20:0] vector_fast_pair_src1_addr;
  logic vector_fast_pair_src0_rsp_valid;
  logic vector_fast_pair_src0_rsp_ready;
  logic [63:0] vector_fast_pair_src0_rsp_rdata;
  logic [2:0] vector_fast_pair_src0_rsp_status;
  logic vector_fast_pair_src1_rsp_valid;
  logic vector_fast_pair_src1_rsp_ready;
  logic [63:0] vector_fast_pair_src1_rsp_rdata;
  logic [2:0] vector_fast_pair_src1_rsp_status;

  logic matrix_engine_task_valid;
  logic matrix_engine_task_ready;
  logic vector_engine_task_valid;
  logic vector_engine_task_ready;
  logic vector_disabled_done_q;
  logic matrix_task_inflight_q;

  logic memory_matrix_rsp_valid;
  logic memory_matrix_rsp_ready;
  logic [63:0] memory_matrix_rsp_rdata;
  logic [2:0] memory_matrix_rsp_status;
  logic memory_vector_rsp_valid;
  logic memory_vector_rsp_ready;
  logic [63:0] memory_vector_rsp_rdata;
  logic [2:0] memory_vector_rsp_status;
  logic vector_pair_outstanding_q;
  logic vector_pair_src0_done_q;
  logic vector_pair_src1_done_q;
  logic vector_pair_issue;
  logic vector_pair_src0_accept;
  logic vector_pair_src1_accept;

  logic matrix_pe_issue;

  logic vector_pe_req_valid;
  logic vector_pe_req_ready;
  logic [10:0] vector_pe_req_tag;
  logic vector_pe_req_elementwise;
  logic [1:0] vector_pe_req_dtype_a;
  logic [1:0] vector_pe_req_dtype_b;
  logic [3:0] vector_pe_req_group_enable;
  logic [255:0] vector_pe_req_operand_a;
  logic [255:0] vector_pe_req_operand_b;
  logic vector_pe_rsp_valid;
  logic [10:0] vector_pe_rsp_tag;
  logic vector_pe_rsp_elementwise;
  logic [1:0] vector_pe_rsp_dtype_a;
  logic [1:0] vector_pe_rsp_dtype_b;
  logic [3:0] vector_pe_rsp_group_enable;
  logic vector_pe_rsp_pair_valid;
  logic vector_pe_rsp_error;
  logic [255:0] vector_pe_rsp_dot_contributions;
  logic [4:0] vector_pe_rsp_element_count;
  logic [511:0] vector_pe_rsp_elements;

  logic matrix_task_outer_supported;
  logic matrix_local_psum_valid;
  logic [11:0] matrix_active_command_id_q;

  logic [L1_PORTS*1-1:0] mv_l1_req_valid;
  logic [L1_PORTS*1-1:0] mv_l1_req_ready;
  logic [L1_PORTS*1-1:0] mv_l1_req_write;
  logic [L1_PORTS*21-1:0] mv_l1_req_addr;
  logic [L1_PORTS*64-1:0] mv_l1_req_wdata;
  logic [L1_PORTS*8-1:0] mv_l1_req_wstrb;
  logic output_fifo_pending_write_hazard;

  // The panel port fans into all L1 bank staging and arbitration logic.
  // Keep the Direct Array controller's request state local by registering the
  // complete request before it enters that distributed network.  The two
  // entries preserve one-request-per-cycle throughput while CUT_READY avoids
  // exposing the L1 ready cone back into the matrix controller.
  localparam int unsigned PANEL_REQ_W = $bits(npu_engine_pkg::npu_matrix_panel_request_t);
  logic raw_panel_req_valid;
  logic raw_panel_req_ready;
  logic raw_panel_req_write;
  logic raw_panel_req_b_only;
  logic raw_panel_req_compact_a;
  logic [1:0] raw_panel_req_dtype;
  logic [20:0] raw_panel_req_a_base;
  logic [20:0] raw_panel_req_b_base;
  logic [20:0] raw_panel_req_c_base;
  logic [14:0] raw_panel_req_group;
  logic [2:0] raw_panel_req_pair;
  logic [16*64-1:0] raw_panel_req_wdata;
  logic [PANEL_REQ_W-1:0] raw_panel_req_payload;
  logic [PANEL_REQ_W-1:0] panel_req_payload;
  logic unused_panel_req_empty;

  initial begin : check_array_parameters
    if (BASE_MUL_ROWS == 0)
      $fatal(1, "BASE_MUL_ROWS must be positive");
    if (BASE_MUL_COLS == 0)
      $fatal(1, "BASE_MUL_COLS must be positive");
    if ((BASE_MUL_ROWS % 4) != 0)
      $fatal(1, "BASE_MUL_ROWS must be a multiple of 4");
    if ((BASE_MUL_COLS % 4) != 0)
      $fatal(1, "BASE_MUL_COLS must be a multiple of 4");
    if (GROUP_COUNT < 4 || GROUP_COUNT > 16)
      $fatal(1, "Configured base multiplier grid supports 4 to 16 groups");
  end

  assign matrix_done_command_id_o = matrix_active_command_id_q;
  assign matrix_engine_task_valid =
    matrix_task_valid_i && !vector_pair_outstanding_q &&
    !vector_fast_pair_req_valid;
  assign vector_engine_task_valid = vector_task_valid_i;
  assign matrix_task_ready_o =
    !vector_pair_outstanding_q && !vector_fast_pair_req_valid &&
    matrix_engine_task_ready;
  assign vector_task_ready_o = vector_engine_task_ready;

  npu_matrix_engine #(
    .FAST_L1_DATA_W(FAST_L1_DATA_W),
    .PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT),
    .OUTER_ENABLE(1'b1),
    .SCALAR_ENABLE(SCALAR_ENABLE),
    .W4A8_ONLY(MATRIX_W4A8_ONLY),
    .MQR1_REQUANT_ENABLE(MATRIX_MQR1_REQUANT_ENABLE),
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_matrix_engine (
    .fast_l1_req_valid_o,.fast_l1_req_ready_i,.fast_l1_req_addr_o,.fast_l1_req_mask_o,
    .fast_l1_rsp_valid_i,.fast_l1_rsp_ready_o,.fast_l1_rsp_data_i,.fast_l1_rsp_status_i,
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(matrix_engine_task_valid),
    .task_ready_o(matrix_engine_task_ready),
    .opcode_i(matrix_opcode_i),
    .command_id_i(matrix_command_id_i),
    .desc_i(matrix_desc_i),
    .task_outer_supported_o(matrix_task_outer_supported),
    .local_psum_valid_o(matrix_local_psum_valid),
    .matrix_pe_issue_o(matrix_pe_issue),
    .matrix_compute_window_cycles_o(matrix_compute_window_cycles_o),
    .matrix_active_step_cycles_o(matrix_active_step_cycles_o),
    .matrix_active_pe_slots_o(matrix_active_pe_slots_o),
    .matrix_available_pe_slots_o(matrix_available_pe_slots_o),
    .numeric_event_o(numeric_event_o),
    .shared_pe_req_valid_i(vector_pe_req_valid),
    .shared_pe_req_ready_o(vector_pe_req_ready),
    .shared_pe_req_local_tag_i(vector_pe_req_tag),
    .shared_pe_req_elementwise_i(vector_pe_req_elementwise),
    .shared_pe_req_dtype_a_i(vector_pe_req_dtype_a),
    .shared_pe_req_dtype_b_i(vector_pe_req_dtype_b),
    .shared_pe_req_group_enable_i(vector_pe_req_group_enable),
    .shared_pe_req_operand_a_i(vector_pe_req_operand_a),
    .shared_pe_req_operand_b_i(vector_pe_req_operand_b),
    .shared_pe_rsp_valid_o(vector_pe_rsp_valid),
    .shared_pe_rsp_local_tag_o(vector_pe_rsp_tag),
    .shared_pe_rsp_elementwise_o(vector_pe_rsp_elementwise),
    .shared_pe_rsp_dtype_a_o(vector_pe_rsp_dtype_a),
    .shared_pe_rsp_dtype_b_o(vector_pe_rsp_dtype_b),
    .shared_pe_rsp_group_enable_o(vector_pe_rsp_group_enable),
    .shared_pe_rsp_pair_valid_o(vector_pe_rsp_pair_valid),
    .shared_pe_rsp_error_o(vector_pe_rsp_error),
    .shared_pe_rsp_dot_contributions_o(
      vector_pe_rsp_dot_contributions
    ),
    .shared_pe_rsp_element_count_o(vector_pe_rsp_element_count),
    .shared_pe_rsp_elements_o(vector_pe_rsp_elements),
    .done_valid_o(matrix_done_valid_o),
    .done_ready_i(matrix_done_ready_i),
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
    .panel_req_valid_o(raw_panel_req_valid),
    .panel_req_ready_i(raw_panel_req_ready),
    .panel_req_write_o(raw_panel_req_write),
    .panel_req_b_only_o(raw_panel_req_b_only),
    .panel_req_compact_a_o(raw_panel_req_compact_a),
    .panel_req_dtype_o(raw_panel_req_dtype),
    .panel_req_a_base_o(raw_panel_req_a_base),
    .panel_req_b_base_o(raw_panel_req_b_base),
    .panel_req_c_base_o(raw_panel_req_c_base),
    .panel_req_group_o(raw_panel_req_group),
    .panel_req_pair_o(raw_panel_req_pair),
    .panel_req_wdata_o(raw_panel_req_wdata),
    .panel_rsp_valid_i(panel_rsp_valid_i),
    .panel_rsp_ready_o(panel_rsp_ready_o),
    .panel_rsp_rdata_i(panel_rsp_rdata_i),
    .panel_rsp_status_i(panel_rsp_status_i)
  );

  assign raw_panel_req_payload = {
    raw_panel_req_write, raw_panel_req_b_only, raw_panel_req_compact_a,
    raw_panel_req_dtype, raw_panel_req_a_base, raw_panel_req_b_base,
    raw_panel_req_c_base, raw_panel_req_group, raw_panel_req_pair,
    raw_panel_req_wdata
  };

  npu_sync_fifo #(
    .WIDTH(PANEL_REQ_W),
    .DEPTH(2),
    .CIRCULAR_DEPTH2(1'b1),
    .CUT_READY(1'b1)
  ) u_panel_request_fifo (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(1'b0),
    .s_valid_i(raw_panel_req_valid),
    .s_ready_o(raw_panel_req_ready),
    .s_data_i(raw_panel_req_payload),
    .m_valid_o(panel_req_valid_o),
    .m_ready_i(panel_req_ready_i),
    .m_data_o(panel_req_payload),
    .empty_after_o(unused_panel_req_empty)
  );

  assign {
    panel_req_write_o, panel_req_b_only_o, panel_req_compact_a_o,
    panel_req_dtype_o, panel_req_a_base_o, panel_req_b_base_o,
    panel_req_c_base_o, panel_req_group_o, panel_req_pair_o,
    panel_req_wdata_o
  } = panel_req_payload;

  assign pe_conflict_cycle_count_o = 32'd0;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      matrix_pe_grant_count_o <= 32'd0;
      matrix_pe_wait_cycle_count_o <= 32'd0;
      vector_pe_grant_count_o <= 32'd0;
      vector_pe_wait_cycle_count_o <= 32'd0;
      pe_idle_cycle_count_o <= 32'd0;
    end else begin
      if (matrix_pe_issue)
        matrix_pe_grant_count_o <= matrix_pe_grant_count_o + 1'b1;
      if (vector_pe_req_valid && vector_pe_req_ready)
        vector_pe_grant_count_o <= vector_pe_grant_count_o + 1'b1;
      if (vector_pe_req_valid && !vector_pe_req_ready)
        vector_pe_wait_cycle_count_o <=
          vector_pe_wait_cycle_count_o + 1'b1;
      if (!(
        matrix_pe_issue ||
        (vector_pe_req_valid && vector_pe_req_ready)
      ))
        pe_idle_cycle_count_o <= pe_idle_cycle_count_o + 1'b1;
    end
  end

  generate
    if (VECTOR_ENABLE) begin : g_vector_engine
      npu_vector_engine u_vector_engine (
        .clk_i(clk_i),
        .reset_n(reset_n),
        .task_valid_i(vector_engine_task_valid),
        .task_ready_o(vector_engine_task_ready),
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
        .fast_pair_req_valid_o(vector_fast_pair_req_valid),
        .fast_pair_req_ready_i(vector_fast_pair_req_ready),
        .fast_pair_src0_addr_o(vector_fast_pair_src0_addr),
        .fast_pair_src1_addr_o(vector_fast_pair_src1_addr),
        .fast_pair_src0_rsp_valid_i(vector_fast_pair_src0_rsp_valid),
        .fast_pair_src0_rsp_ready_o(vector_fast_pair_src0_rsp_ready),
        .fast_pair_src0_rsp_rdata_i(vector_fast_pair_src0_rsp_rdata),
        .fast_pair_src0_rsp_status_i(vector_fast_pair_src0_rsp_status),
        .fast_pair_src1_rsp_valid_i(vector_fast_pair_src1_rsp_valid),
        .fast_pair_src1_rsp_ready_o(vector_fast_pair_src1_rsp_ready),
        .fast_pair_src1_rsp_rdata_i(vector_fast_pair_src1_rsp_rdata),
        .fast_pair_src1_rsp_status_i(vector_fast_pair_src1_rsp_status),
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
        .pe_rsp_dot_contributions_i(vector_pe_rsp_dot_contributions),
        .pe_rsp_element_count_i(vector_pe_rsp_element_count),
        .pe_rsp_elements_i(vector_pe_rsp_elements)
      );
    end else begin : g_vector_disabled
      assign vector_engine_task_ready = !vector_disabled_done_q;
      assign vector_done_valid_o = vector_disabled_done_q;
      assign vector_done_status_o = NPU_STATUS_ILLEGAL_OPCODE;
      assign vector_done_fault_addr_o = 48'd0;
      assign vector_done_progress_o = 64'd0;
      assign vector_l1_req_valid = 1'b0;
      assign vector_l1_req_write = 1'b0;
      assign vector_l1_req_addr = 20'd0;
      assign vector_l1_req_wdata = 64'd0;
      assign vector_l1_req_wstrb = 8'd0;
      assign vector_l1_rsp_ready = 1'b0;
      assign vector_fast_pair_req_valid = 1'b0;
      assign vector_fast_pair_src0_addr = 20'd0;
      assign vector_fast_pair_src1_addr = 20'd0;
      assign vector_fast_pair_src0_rsp_ready = 1'b0;
      assign vector_fast_pair_src1_rsp_ready = 1'b0;
      assign vector_pe_req_valid = 1'b0;
      assign vector_pe_req_tag = 11'd0;
      assign vector_pe_req_elementwise = 1'b0;
      assign vector_pe_req_dtype_a = 2'd0;
      assign vector_pe_req_dtype_b = 2'd0;
      assign vector_pe_req_group_enable = 4'd0;
      assign vector_pe_req_operand_a = 256'd0;
      assign vector_pe_req_operand_b = 256'd0;
      always_ff @(posedge clk_i or negedge reset_n) begin
        if (!reset_n)
          vector_disabled_done_q <= 1'b0;
        else begin
          if (vector_disabled_done_q && vector_done_ready_i)
            vector_disabled_done_q <= 1'b0;
          if (vector_engine_task_valid && vector_engine_task_ready)
            vector_disabled_done_q <= 1'b1;
        end
      end
    end
  endgenerate

  /* Fast Vector MUL reads both source beats atomically into the two
   * registered memory-path request holders.  Port 0 temporarily uses the
   * Matrix client lane after any live Matrix task has completed, so response
   * ownership remains unambiguous.  The downstream
   * per-bank L1 arbiters may still serialize same-bank addresses, while the
   * two response channels retain the completed beats until both are ready. */
  assign vector_fast_pair_req_ready =
    !matrix_task_inflight_q && !vector_pair_outstanding_q &&
    matrix_l1_req_ready && vector_l1_req_ready;
  assign vector_pair_issue =
    vector_fast_pair_req_valid && vector_fast_pair_req_ready;

  assign vector_fast_pair_src0_rsp_valid =
    vector_pair_outstanding_q && !vector_pair_src0_done_q &&
    memory_matrix_rsp_valid;
  assign vector_fast_pair_src0_rsp_rdata = memory_matrix_rsp_rdata;
  assign vector_fast_pair_src0_rsp_status = memory_matrix_rsp_status;
  assign vector_fast_pair_src1_rsp_valid =
    vector_pair_outstanding_q && !vector_pair_src1_done_q &&
    memory_vector_rsp_valid;
  assign vector_fast_pair_src1_rsp_rdata = memory_vector_rsp_rdata;
  assign vector_fast_pair_src1_rsp_status = memory_vector_rsp_status;
  assign vector_pair_src0_accept =
    vector_fast_pair_src0_rsp_valid && vector_fast_pair_src0_rsp_ready;
  assign vector_pair_src1_accept =
    vector_fast_pair_src1_rsp_valid && vector_fast_pair_src1_rsp_ready;

  assign matrix_l1_rsp_valid =
    !vector_pair_outstanding_q && memory_matrix_rsp_valid;
  assign matrix_l1_rsp_rdata = memory_matrix_rsp_rdata;
  assign matrix_l1_rsp_status = memory_matrix_rsp_status;
  assign vector_l1_rsp_valid =
    !vector_pair_outstanding_q && memory_vector_rsp_valid;
  assign vector_l1_rsp_rdata = memory_vector_rsp_rdata;
  assign vector_l1_rsp_status = memory_vector_rsp_status;
  assign memory_matrix_rsp_ready = vector_pair_outstanding_q ?
    vector_fast_pair_src0_rsp_ready : matrix_l1_rsp_ready;
  assign memory_vector_rsp_ready = vector_pair_outstanding_q ?
    vector_fast_pair_src1_rsp_ready : vector_l1_rsp_ready;

  npu_mv_memory_path #(
    .RESPONSE_TAG_DEPTH(RESPONSE_TAG_DEPTH),
    .L1_PORTS(L1_PORTS),
    .BYPASS_ENTRIES(BYPASS_ENTRIES)
  ) u_memory_path (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .protocol_error_clear_i(protocol_error_clear_i),
    .matrix_req_valid_i(
      vector_pair_issue ? 1'b1 : matrix_l1_req_valid
    ),
    .matrix_req_ready_o(matrix_l1_req_ready),
    .matrix_req_write_i(
      vector_pair_issue ? 1'b0 : matrix_l1_req_write
    ),
    .matrix_req_addr_i(
      vector_pair_issue ? vector_fast_pair_src0_addr :
      matrix_l1_req_addr
    ),
    .matrix_req_wdata_i(
      vector_pair_issue ? 64'd0 : matrix_l1_req_wdata
    ),
    .matrix_req_wstrb_i(
      vector_pair_issue ? 8'd0 : matrix_l1_req_wstrb
    ),
    .matrix_pending_write_hazard_i(
      output_fifo_pending_write_hazard
    ),
    .matrix_rsp_valid_o(memory_matrix_rsp_valid),
    .matrix_rsp_ready_i(memory_matrix_rsp_ready),
    .matrix_rsp_rdata_o(memory_matrix_rsp_rdata),
    .matrix_rsp_status_o(memory_matrix_rsp_status),
    .vector_req_valid_i(
      vector_pair_issue ? 1'b1 : vector_l1_req_valid
    ),
    .vector_req_ready_o(vector_l1_req_ready),
    .vector_req_write_i(
      vector_pair_issue ? 1'b0 : vector_l1_req_write
    ),
    .vector_req_addr_i(
      vector_pair_issue ? vector_fast_pair_src1_addr :
      vector_l1_req_addr
    ),
    .vector_req_wdata_i(
      vector_pair_issue ? 64'd0 : vector_l1_req_wdata
    ),
    .vector_req_wstrb_i(
      vector_pair_issue ? 8'd0 : vector_l1_req_wstrb
    ),
    .vector_rsp_valid_o(memory_vector_rsp_valid),
    .vector_rsp_ready_i(memory_vector_rsp_ready),
    .vector_rsp_rdata_o(memory_vector_rsp_rdata),
    .vector_rsp_status_o(memory_vector_rsp_status),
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
    .bypass_clear_i(bypass_clear_i || (panel_req_valid_o && panel_req_write_o)),
    .external_write_valid_i(external_write_valid_i),
    .external_write_addr_i(external_write_addr_i),
    .external_write_byte_mask_i(external_write_byte_mask_i),
    .external_write_hazard_valid_i(
      external_write_hazard_valid_i
    ),
    .external_write_hazard_addr_i(
      external_write_hazard_addr_i
    ),
    .external_write_hazard_all_i(
      external_write_hazard_all_i
    ),
    .bypass_hit_count_o(bypass_hit_count_o),
    .vector_l1_count_o(vector_l1_count_o),
    .outstanding_o(l1_outstanding_o),
    .bypass_occupancy_o(bypass_occupancy_o),
    .protocol_error_o(protocol_error_o)
  );

  logic [L1_PORTS-1:0] fifo_write_hazard;
  assign output_fifo_pending_write_hazard = fifo_write_hazard[0];
  for (genvar port_index = 0; port_index < L1_PORTS; port_index++) begin : g_l1_fifo
  npu_mv_l1_request_fifo #(
    .DEPTH(2)
  ) u_l1_request_fifo (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .s_valid_i(mv_l1_req_valid[port_index*1 +: 1]),
    .s_ready_o(mv_l1_req_ready[port_index*1 +: 1]),
    .s_write_i(mv_l1_req_write[port_index*1 +: 1]),
    .s_addr_i(mv_l1_req_addr[port_index*21 +: 21]),
    .s_wdata_i(mv_l1_req_wdata[port_index*64 +: 64]),
    .s_wstrb_i(mv_l1_req_wstrb[port_index*8 +: 8]),
    .m_valid_o(l1_req_valid_o[port_index*1 +: 1]),
    .m_ready_i(l1_req_ready_i[port_index*1 +: 1]),
    .m_write_o(l1_req_write_o[port_index*1 +: 1]),
    .m_addr_o(l1_req_addr_o[port_index*21 +: 21]),
    .m_wdata_o(l1_req_wdata_o[port_index*64 +: 64]),
    .m_wstrb_o(l1_req_wstrb_o[port_index*8 +: 8]),
    .pending_write_query_valid_i(vector_l1_req_valid),
    .pending_write_query_addr_i(vector_l1_req_addr),
    .pending_write_hazard_o(fifo_write_hazard[port_index])
  );
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      matrix_active_command_id_q <= 12'd0;
      matrix_task_inflight_q <= 1'b0;
      vector_pair_outstanding_q <= 1'b0;
      vector_pair_src0_done_q <= 1'b0;
      vector_pair_src1_done_q <= 1'b0;
    end else begin
      if (matrix_task_valid_i && matrix_task_ready_o) begin
        matrix_active_command_id_q <= matrix_command_id_i;
        matrix_task_inflight_q <= 1'b1;
      end else if (matrix_done_valid_o && matrix_done_ready_i) begin
        matrix_task_inflight_q <= 1'b0;
      end

      if (vector_pair_issue) begin
        vector_pair_outstanding_q <= 1'b1;
        vector_pair_src0_done_q <= 1'b0;
        vector_pair_src1_done_q <= 1'b0;
      end else if (
        (vector_pair_src0_done_q || vector_pair_src0_accept) &&
        (vector_pair_src1_done_q || vector_pair_src1_accept)
      ) begin
        vector_pair_outstanding_q <= 1'b0;
      end
      if (vector_pair_src0_accept)
        vector_pair_src0_done_q <= 1'b1;
      if (vector_pair_src1_accept)
        vector_pair_src1_done_q <= 1'b1;
    end
  end

  wire unused_compatibility_parameters = ^{
    PE_ISSUE_INTERVAL,
    fifo_write_hazard, matrix_task_outer_supported,
    matrix_local_psum_valid
  };

endmodule
