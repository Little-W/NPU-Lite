module npu_matrix_engine #(
  parameter int unsigned PHYSICAL_PE_COUNT = 16,
  parameter int unsigned FAST_L1_DATA_W = 256,
  parameter bit LOCAL_PSUM_ENABLE = 1'b1,
  parameter bit SCALAR_ENABLE = 1'b1,
  parameter bit OUTER_ENABLE = 1'b1,
  parameter bit W4A8_ONLY = 1'b0,
  parameter bit MQR1_REQUANT_ENABLE = 1'b1,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4)
) (
  input  logic          clk_i,
  input  logic          reset_n,
  output logic fast_l1_req_valid_o,input logic fast_l1_req_ready_i,
  output logic [20:0] fast_l1_req_addr_o,
  output logic [FAST_L1_DATA_W/64-1:0] fast_l1_req_mask_o,
  input logic fast_l1_rsp_valid_i,output logic fast_l1_rsp_ready_o,
  input logic [FAST_L1_DATA_W-1:0] fast_l1_rsp_data_i,input logic [2:0] fast_l1_rsp_status_i,


  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,
  output logic          task_outer_supported_o,
  output logic          local_psum_valid_o,
  output logic          matrix_pe_issue_o,
  output logic [63:0]   matrix_compute_window_cycles_o,
  output logic [63:0]   matrix_active_step_cycles_o,
  output logic [63:0]   matrix_active_pe_slots_o,
  output logic [63:0]   matrix_available_pe_slots_o,
  output npu_rtl_pkg::npu_numeric_event_t numeric_event_o,

  /* 向量 MUL/FMA 复用 Direct 的可配置物理 PE，按 16/P 个 phase 覆盖逻辑 lane。
   * Vector 的轻量 ALU 负责 add/compare/max/select；逻辑 lane 数不等于物理 PE 数。 */
  input  logic          shared_pe_req_valid_i,
  output logic          shared_pe_req_ready_o,
  input  logic [10:0]   shared_pe_req_local_tag_i,
  input  logic          shared_pe_req_elementwise_i,
  input  logic [1:0]    shared_pe_req_dtype_a_i,
  input  logic [1:0]    shared_pe_req_dtype_b_i,
  input  logic [3:0]    shared_pe_req_group_enable_i,
  input  logic [255:0]  shared_pe_req_operand_a_i,
  input  logic [255:0]  shared_pe_req_operand_b_i,
  output logic          shared_pe_rsp_valid_o,
  output logic [10:0]   shared_pe_rsp_local_tag_o,
  output logic          shared_pe_rsp_elementwise_o,
  output logic [1:0]    shared_pe_rsp_dtype_a_o,
  output logic [1:0]    shared_pe_rsp_dtype_b_o,
  output logic [3:0]    shared_pe_rsp_group_enable_o,
  output logic          shared_pe_rsp_pair_valid_o,
  output logic          shared_pe_rsp_error_o,
  output logic [255:0]  shared_pe_rsp_dot_contributions_o,
  output logic [4:0]    shared_pe_rsp_element_count_o,
  output logic [511:0]  shared_pe_rsp_elements_o,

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
  input  logic [2:0]    panel_rsp_status_i
);

  import npu_engine_pkg::*;
  generate if(!OUTER_ENABLE)begin:g_no_fast_read
    assign fast_l1_req_valid_o=0;assign fast_l1_req_addr_o=0;assign fast_l1_req_mask_o=0;assign fast_l1_rsp_ready_o=0;
  end endgenerate


  initial begin : check_matrix_engine_parameters
    if (GROUP_COUNT < 4 || GROUP_COUNT > 16)
      $fatal(1, "Matrix engine supports 4 to 16 groups");
    if (SCALAR_ENABLE && !OUTER_ENABLE)
      $fatal(1, "Scalar fallback requires the unified Direct array");
  end

  typedef enum logic [2:0] {
    PATH_IDLE,
    PATH_SCALAR,
    PATH_OUTER,
    PATH_GROUP_REQUANT,
    PATH_REJECT
  } path_t;

  path_t active_path_q;

  logic scalar_task_valid;
  logic scalar_task_ready;
  logic scalar_local_psum_valid;
  logic scalar_done_valid;
  logic [7:0] scalar_done_status;
  logic [47:0] scalar_done_fault_addr;
  logic [63:0] scalar_done_progress;
  logic scalar_l1_req_valid;
  logic scalar_l1_req_write;
  logic [20:0] scalar_l1_req_addr;
  logic [63:0] scalar_l1_req_wdata;
  logic [7:0] scalar_l1_req_wstrb;
  logic scalar_l1_rsp_ready;
  logic scalar_pe_req_valid;
  logic [10:0] scalar_pe_req_local_tag;
  logic scalar_pe_req_elementwise;
  logic [1:0] scalar_pe_req_dtype_a;
  logic [1:0] scalar_pe_req_dtype_b;
  logic [3:0] scalar_pe_req_group_enable;
  logic [255:0] scalar_pe_req_operand_a;
  logic [255:0] scalar_pe_req_operand_b;

  logic multi_dtype_outer_task_valid;
  logic multi_dtype_outer_task_ready;
  logic multi_dtype_outer_done_valid;
  logic [7:0] multi_dtype_outer_done_status;
  logic [47:0] multi_dtype_outer_done_fault_addr;
  logic [63:0] multi_dtype_outer_done_progress;
  logic multi_dtype_outer_l1_req_valid;
  logic multi_dtype_outer_l1_req_write;
  logic [20:0] multi_dtype_outer_l1_req_addr;
  logic [63:0] multi_dtype_outer_l1_req_wdata;
  logic [7:0] multi_dtype_outer_l1_req_wstrb;
  logic multi_dtype_outer_l1_rsp_ready;
  logic multi_dtype_outer_panel_req_valid;
  logic multi_dtype_outer_panel_req_write;
  logic multi_dtype_outer_panel_req_b_only;
  logic multi_dtype_outer_panel_req_compact_a;
  logic [1:0] multi_dtype_outer_panel_req_dtype;
  logic [20:0] multi_dtype_outer_panel_req_a_base;
  logic [20:0] multi_dtype_outer_panel_req_b_base;
  logic [20:0] multi_dtype_outer_panel_req_c_base;
  logic [14:0] multi_dtype_outer_panel_req_group;
  logic [2:0] multi_dtype_outer_panel_req_pair;
  logic [16*64-1:0] multi_dtype_outer_panel_req_wdata;
  logic multi_dtype_outer_panel_rsp_ready;
  logic multi_dtype_outer_task_supported;
  logic multi_dtype_outer_direct_array_candidate;
  logic multi_dtype_outer_local_psum_valid;
  logic multi_dtype_outer_array_issue;
  logic multi_dtype_outer_array_uop_ready;
  logic multi_dtype_outer_array_uop_rsp_valid;
  logic [16*48-1:0] multi_dtype_outer_array_uop_rsp_low;
  logic [16*48-1:0] multi_dtype_outer_array_uop_rsp_high;
  logic [16*32-1:0] multi_dtype_outer_direct_result;
  logic group_requant_task_valid;
  logic group_requant_task_ready;
  logic group_requant_task_supported;
  logic group_requant_done_valid;
  logic [7:0] group_requant_done_status;
  logic [47:0] group_requant_done_fault_addr;
  logic [63:0] group_requant_done_progress;
  logic group_requant_direct_task_valid;
  logic [2047:0] group_requant_direct_desc;
  logic group_requant_direct_done_ready;
  logic direct_activation_sum_capable,direct_activation_sum_valid;
  logic signed [31:0] direct_activation_sum;
  logic group_requant_l1_req_valid;
  logic group_requant_l1_req_write;
  logic [20:0] group_requant_l1_req_addr;
  logic [63:0] group_requant_l1_req_wdata;
  logic [7:0] group_requant_l1_req_wstrb;
  logic group_requant_l1_rsp_ready;
  /* Ordinary L1 is shared while a tiled GROUP_REQUANT group is in flight: Direct uses
   * it for compact-A fill and compact-C stores, while the GROUP_REQUANT controller can
   * fetch the current group's profile/activation context during panel-only
   * dot-product cycles.  Accepted responses remain ordered, so a small owner
   * FIFO is sufficient to route them without duplicating either client. */
  logic [31:0] group_requant_l1_owner_q;
  logic [4:0] group_requant_l1_owner_wr_q, group_requant_l1_owner_rd_q;
  logic [5:0] group_requant_l1_owner_count_q;
  logic [16*32-1:0] scalar_array_uop_row_operands;
  logic [16*32-1:0] scalar_array_uop_col_operands;
  logic [16*32-1:0] shared_array_uop_row_operands;
  logic [16*32-1:0] shared_array_uop_col_operands;
  logic [511:0] scalar_array_rsp_elements;
  logic shared_pe_busy_q;
  logic [10:0] shared_pe_local_tag_q;
  logic shared_pe_elementwise_q;
  logic [1:0] shared_pe_dtype_a_q;
  logic [1:0] shared_pe_dtype_b_q;
  logic [3:0] shared_pe_group_enable_q;
  logic [4:0] shared_pe_element_count_q;
  /* The direct array produces 48 bits per lane while the Vector client
   * consumes the narrowed INT32 values.  Register the complete response at
   * the array boundary so its accumulator/result-scatter cone cannot extend
   * through Vector arithmetic into the Vector controller state update. */
  logic shared_pe_response_pending_q;
  logic [511:0] shared_pe_rsp_elements_q;
  logic shared_pe_request_supported;
  logic shared_pe_accept;
  logic [4:0] shared_pe_element_count;
  logic [15:0] shared_pe_lane_mask;

  wire scalar_array_narrow_pair =
    (scalar_pe_req_dtype_a == NPU_DTYPE_INT4 ||
     scalar_pe_req_dtype_a == NPU_DTYPE_INT8) &&
    (scalar_pe_req_dtype_b == NPU_DTYPE_INT4 ||
     scalar_pe_req_dtype_b == NPU_DTYPE_INT8) &&
    (scalar_pe_req_dtype_a != NPU_DTYPE_INT4 ||
     scalar_pe_req_dtype_b != NPU_DTYPE_INT4);
  wire scalar_array_int16_pair =
    scalar_pe_req_dtype_a == NPU_DTYPE_INT16 &&
    scalar_pe_req_dtype_b == NPU_DTYPE_INT16;
  wire [1:0] scalar_array_exec_dtype = scalar_array_int16_pair
    ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8;
  wire [4:0] scalar_array_element_count = scalar_array_int16_pair
    ? 5'd1 : 5'd4;

  always_comb begin
    scalar_array_uop_row_operands = '0;
    scalar_array_uop_col_operands = '0;
    if (scalar_array_int16_pair) begin
      scalar_array_uop_row_operands[15:0] =
        scalar_pe_req_operand_a[15:0];
      scalar_array_uop_col_operands[15:0] =
        scalar_pe_req_operand_b[15:0];
    end else begin
      /* load_element already canonicalizes both INT4 and INT8 to signed
       * values.  One byte lane plus three zero lanes makes the physical
       * narrow dot product an exact mixed-width scalar product. */
      scalar_array_uop_row_operands[7:0] =
        scalar_pe_req_operand_a[7:0];
      scalar_array_uop_col_operands[7:0] =
        scalar_pe_req_operand_b[7:0];
    end

    scalar_array_rsp_elements = '0;
    scalar_array_rsp_elements[31:0] =
      multi_dtype_outer_array_uop_rsp_low[31:0];

    shared_array_uop_row_operands = '0;
    shared_array_uop_col_operands = '0;
    case (shared_pe_req_dtype_a_i)
      NPU_DTYPE_INT8: begin
        for (integer lane = 0; lane < 8; lane++) begin
          shared_array_uop_row_operands[lane*32 +: 8] =
            shared_pe_req_operand_a_i[lane*8 +: 8];
          shared_array_uop_col_operands[lane*32 +: 8] =
            shared_pe_req_operand_b_i[lane*8 +: 8];
        end
      end
      default: begin
        for (integer lane = 0; lane < 4; lane++) begin
          shared_array_uop_row_operands[lane*32 +: 16] =
            shared_pe_req_operand_a_i[lane*16 +: 16];
          shared_array_uop_col_operands[lane*32 +: 16] =
            shared_pe_req_operand_b_i[lane*16 +: 16];
        end
      end
    endcase
  end

  always_comb begin
    case (shared_pe_req_dtype_a_i)
      NPU_DTYPE_INT8: begin
        shared_pe_element_count = 5'd8;
        shared_pe_lane_mask = 16'h00ff;
      end
      NPU_DTYPE_INT16: begin
        shared_pe_element_count = 5'd4;
        shared_pe_lane_mask = 16'h000f;
      end
      default: begin
        shared_pe_element_count = 5'd0;
        shared_pe_lane_mask = 16'h0000;
      end
    endcase
  end

  assign shared_pe_request_supported =
    shared_pe_req_elementwise_i &&
    shared_pe_req_dtype_a_i == shared_pe_req_dtype_b_i &&
    shared_pe_req_dtype_a_i != NPU_DTYPE_INT4 &&
    shared_pe_req_group_enable_i == 4'b0001 &&
    shared_pe_element_count != 5'd0;

  wire choose_group_requant = opcode_i == NPU_MATRIX_GROUP_REQUANT_GEMM;
  wire choose_outer =
    multi_dtype_outer_task_supported &&
    multi_dtype_outer_direct_array_candidate;
  wire idle_path = active_path_q == PATH_IDLE && !shared_pe_busy_q;
  /* GROUP_REQUANT is descriptor-only and must take an independent route before the
   * existing Direct candidate selection.  In particular it must never enter
   * the MQR3/per-group-requant controller. */
  wire accept_group_requant = idle_path && choose_group_requant;
  wire accept_scalar =
    idle_path && !choose_group_requant && !choose_outer && SCALAR_ENABLE;
  wire accept_outer = idle_path && !choose_group_requant && choose_outer;
  wire accept_reject =
    idle_path && !choose_group_requant && !choose_outer && !SCALAR_ENABLE;
  wire task_fire = task_valid_i && task_ready_o;
  wire group_requant_l1_owner_full = group_requant_l1_owner_count_q == 6'd32;
  wire group_requant_l1_owner_empty = group_requant_l1_owner_count_q == 0;
  wire group_requant_l1_head_direct =
    group_requant_l1_owner_q[group_requant_l1_owner_rd_q];
  /* Direct has priority during its short compact-A and compact-C bursts.
   * The controller receives every otherwise-idle request slot. */
  wire group_requant_l1_direct_grant = active_path_q == PATH_GROUP_REQUANT &&
    multi_dtype_outer_l1_req_valid;
  wire group_requant_l1_ctrl_grant = active_path_q == PATH_GROUP_REQUANT &&
    !multi_dtype_outer_l1_req_valid && group_requant_l1_req_valid;
  wire group_requant_l1_push = active_path_q == PATH_GROUP_REQUANT &&
    l1_req_valid_o && l1_req_ready_i;
  wire group_requant_l1_pop = active_path_q == PATH_GROUP_REQUANT &&
    l1_rsp_valid_i && l1_rsp_ready_o;
  assign shared_pe_req_ready_o =
    active_path_q == PATH_IDLE && !shared_pe_busy_q &&
    !task_valid_i && multi_dtype_outer_array_uop_ready;
  assign shared_pe_accept =
    shared_pe_req_valid_i && shared_pe_req_ready_o;

  assign shared_pe_rsp_valid_o = shared_pe_response_pending_q;
  assign shared_pe_rsp_local_tag_o = shared_pe_local_tag_q;
  assign shared_pe_rsp_elementwise_o = shared_pe_elementwise_q;
  assign shared_pe_rsp_dtype_a_o = shared_pe_dtype_a_q;
  assign shared_pe_rsp_dtype_b_o = shared_pe_dtype_b_q;
  assign shared_pe_rsp_group_enable_o = shared_pe_group_enable_q;
  assign shared_pe_rsp_pair_valid_o = shared_pe_rsp_valid_o;
  assign shared_pe_rsp_error_o = 1'b0;
  assign shared_pe_rsp_dot_contributions_o = 256'd0;
  assign shared_pe_rsp_element_count_o = shared_pe_element_count_q;
  assign shared_pe_rsp_elements_o = shared_pe_rsp_elements_q;
  assign matrix_pe_issue_o =
    (active_path_q == PATH_OUTER && multi_dtype_outer_array_issue) ||
    (active_path_q == PATH_GROUP_REQUANT && multi_dtype_outer_array_issue) ||
    (active_path_q == PATH_SCALAR && scalar_pe_req_valid &&
     multi_dtype_outer_array_uop_ready);

  /* Keep optional panel configurations lint-clean. */
  wire unused_scalar_request_fields = ^{
    scalar_pe_req_elementwise,
    scalar_pe_req_group_enable,
    scalar_pe_req_operand_a[255:16],
    scalar_pe_req_operand_b[255:16]
  };
  wire unused_outer_panel_inputs = ^{
    LOCAL_PSUM_ENABLE,
    group_requant_task_supported,
    multi_dtype_outer_task_valid,
    unused_scalar_request_fields,
    scalar_array_narrow_pair,
    multi_dtype_outer_array_uop_rsp_low[16*48-1:32],
    multi_dtype_outer_array_uop_rsp_high,
    panel_req_ready_i,
    panel_rsp_valid_i,
    panel_rsp_rdata_i,
    panel_rsp_status_i
  };

  assign task_outer_supported_o =
    multi_dtype_outer_direct_array_candidate;
  assign local_psum_valid_o =
    scalar_local_psum_valid ||
    multi_dtype_outer_local_psum_valid;

  assign scalar_task_valid = task_valid_i && accept_scalar;
  assign multi_dtype_outer_task_valid =
    active_path_q == PATH_GROUP_REQUANT ? group_requant_direct_task_valid :
    task_valid_i && accept_outer;
  assign group_requant_task_valid = task_valid_i && accept_group_requant;
  assign task_ready_o =
    accept_group_requant ? group_requant_task_ready :
    accept_outer ? multi_dtype_outer_task_ready :
    accept_scalar ? scalar_task_ready :
    accept_reject;
  /*
   * The panel RAM observes write data only when panel_req_valid_o and
   * panel_req_write_o are asserted.  Passing the Direct Array's held data
   * bus through at all times removes a 1024-bit mux controlled by
   * active_path_q.  The transaction-valid signal still selects the owner
   * of the panel interface, so idle and Scalar operation are unchanged.
   */
  assign panel_req_wdata_o = multi_dtype_outer_panel_req_wdata;

  generate
    if (SCALAR_ENABLE) begin : g_scalar_engine
      npu_matrix_scalar_engine u_scalar_engine (
        .clk_i(clk_i),
        .reset_n(reset_n),
        .task_valid_i(scalar_task_valid),
        .task_ready_o(scalar_task_ready),
        .opcode_i(opcode_i),
        .command_id_i(command_id_i),
        .desc_i(desc_i),
        .local_psum_valid_o(scalar_local_psum_valid),
        .pe_req_valid_o(scalar_pe_req_valid),
        .pe_req_ready_i(
          multi_dtype_outer_array_uop_ready &&
          active_path_q == PATH_SCALAR
        ),
        .pe_req_local_tag_o(scalar_pe_req_local_tag),
        .pe_req_elementwise_o(scalar_pe_req_elementwise),
        .pe_req_dtype_a_o(scalar_pe_req_dtype_a),
        .pe_req_dtype_b_o(scalar_pe_req_dtype_b),
        .pe_req_group_enable_o(scalar_pe_req_group_enable),
        .pe_req_operand_a_o(scalar_pe_req_operand_a),
        .pe_req_operand_b_o(scalar_pe_req_operand_b),
        .pe_rsp_valid_i(
          multi_dtype_outer_array_uop_rsp_valid &&
          active_path_q == PATH_SCALAR
        ),
        .pe_rsp_local_tag_i(scalar_pe_req_local_tag),
        .pe_rsp_elementwise_i(1'b1),
        .pe_rsp_dtype_a_i(scalar_pe_req_dtype_a),
        .pe_rsp_dtype_b_i(scalar_pe_req_dtype_b),
        .pe_rsp_group_enable_i(4'b0001),
        .pe_rsp_pair_valid_i(1'b1),
        .pe_rsp_error_i(1'b0),
        .pe_rsp_dot_contributions_i(256'd0),
        .pe_rsp_element_count_i(scalar_array_element_count),
        .pe_rsp_elements_i(scalar_array_rsp_elements),
        .done_valid_o(scalar_done_valid),
        .done_ready_i(
          done_ready_i && active_path_q == PATH_SCALAR
        ),
        .done_status_o(scalar_done_status),
        .done_fault_addr_o(scalar_done_fault_addr),
        .done_progress_o(scalar_done_progress),
        .l1_req_valid_o(scalar_l1_req_valid),
        .l1_req_ready_i(
          l1_req_ready_i && active_path_q == PATH_SCALAR
        ),
        .l1_req_write_o(scalar_l1_req_write),
        .l1_req_addr_o(scalar_l1_req_addr),
        .l1_req_wdata_o(scalar_l1_req_wdata),
        .l1_req_wstrb_o(scalar_l1_req_wstrb),
        .l1_rsp_valid_i(
          l1_rsp_valid_i && active_path_q == PATH_SCALAR
        ),
        .l1_rsp_ready_o(scalar_l1_rsp_ready),
        .l1_rsp_rdata_i(l1_rsp_rdata_i),
        .l1_rsp_status_i(l1_rsp_status_i)
      );
    end else begin : g_no_scalar_engine
      always_comb begin
        scalar_task_ready = 1'b0;
        scalar_local_psum_valid = 1'b0;
        scalar_done_valid = 1'b0;
        scalar_done_status = NPU_STATUS_BAD_DESC;
        scalar_done_fault_addr = 48'd0;
        scalar_done_progress = 64'd0;
        scalar_l1_req_valid = 1'b0;
        scalar_l1_req_write = 1'b0;
        scalar_l1_req_addr = 20'd0;
        scalar_l1_req_wdata = 64'd0;
        scalar_l1_req_wstrb = 8'd0;
        scalar_l1_rsp_ready = 1'b0;
        scalar_pe_req_valid = 1'b0;
        scalar_pe_req_local_tag = 11'd0;
        scalar_pe_req_elementwise = 1'b0;
        scalar_pe_req_dtype_a = NPU_DTYPE_INT16;
        scalar_pe_req_dtype_b = NPU_DTYPE_INT16;
        scalar_pe_req_group_enable = 4'd0;
        scalar_pe_req_operand_a = 256'd0;
        scalar_pe_req_operand_b = 256'd0;
      end
    end
  endgenerate

  npu_rtl_pkg::npu_numeric_event_t group_numeric_event;
  logic [11:0] numeric_command_q;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) numeric_command_q <= 0;
    else if (task_valid_i && task_ready_o) numeric_command_q <= command_id_i;
  end
  always_comb begin
    numeric_event_o = group_numeric_event;
    numeric_event_o.engine = 4'd2;
    numeric_event_o.command_id = numeric_command_q;
  end

  npu_matrix_group_requant_controller #(
    .DIRECT_RESULT_BYPASS(1'b1)
  ) u_group_requant_controller (
    .direct_activation_sum_capable_i(direct_activation_sum_capable),
    .direct_activation_sum_valid_i(direct_activation_sum_valid),.direct_activation_sum_i(direct_activation_sum),
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(group_requant_task_valid),
    .task_ready_o(group_requant_task_ready),
    .opcode_i(opcode_i),
    .desc_i(desc_i),
    .task_supported_o(group_requant_task_supported),
    .direct_task_valid_o(group_requant_direct_task_valid),
    .direct_task_ready_i(multi_dtype_outer_task_ready),
    .direct_desc_o(group_requant_direct_desc),
    .direct_done_valid_i(multi_dtype_outer_done_valid),
    .direct_done_ready_o(group_requant_direct_done_ready),
    .direct_done_status_i(multi_dtype_outer_done_status),
    .direct_done_fault_addr_i(multi_dtype_outer_done_fault_addr),
    .direct_result_i(multi_dtype_outer_direct_result),
    .done_valid_o(group_requant_done_valid),
    .done_ready_i(done_ready_i && active_path_q == PATH_GROUP_REQUANT),
    .done_status_o(group_requant_done_status),
    .done_fault_addr_o(group_requant_done_fault_addr),
    .done_progress_o(group_requant_done_progress),
    .numeric_event_o(group_numeric_event),
    .l1_req_valid_o(group_requant_l1_req_valid),
    .l1_req_ready_i(l1_req_ready_i && !group_requant_l1_owner_full &&
                    group_requant_l1_ctrl_grant),
    .l1_req_write_o(group_requant_l1_req_write),
    .l1_req_addr_o(group_requant_l1_req_addr),
    .l1_req_wdata_o(group_requant_l1_req_wdata),
    .l1_req_wstrb_o(group_requant_l1_req_wstrb),
    .l1_rsp_valid_i(l1_rsp_valid_i && active_path_q == PATH_GROUP_REQUANT &&
                    !group_requant_l1_owner_empty && !group_requant_l1_head_direct),
    .l1_rsp_ready_o(group_requant_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i)
  );

  generate
    if (OUTER_ENABLE) begin : g_outer_engine
      npu_matrix_direct_array_engine #(
    .FAST_L1_DATA_W(FAST_L1_DATA_W),
    .PHYSICAL_PE_COUNT(PHYSICAL_PE_COUNT),
        .W4A8_ONLY(W4A8_ONLY),
        .MQR1_REQUANT_ENABLE(MQR1_REQUANT_ENABLE)
      ) u_multi_dtype_outer_engine (
        .activation_sum_capable_o(direct_activation_sum_capable),
        .activation_sum_valid_o(direct_activation_sum_valid),.activation_sum_o(direct_activation_sum),
    .fast_l1_req_valid_o,.fast_l1_req_ready_i,.fast_l1_req_addr_o,.fast_l1_req_mask_o,
    .fast_l1_rsp_valid_i,.fast_l1_rsp_ready_o,.fast_l1_rsp_data_i,.fast_l1_rsp_status_i,
        .clk_i(clk_i),
        .reset_n(reset_n),
        .task_valid_i(multi_dtype_outer_task_valid),
        .task_ready_o(multi_dtype_outer_task_ready),
        .opcode_i(active_path_q == PATH_GROUP_REQUANT
          ? NPU_MATRIX_DIRECT_GEMM : opcode_i),
        .command_id_i(command_id_i),
        .desc_i(active_path_q == PATH_GROUP_REQUANT ? group_requant_direct_desc : desc_i),
        .result_only_i(active_path_q == PATH_GROUP_REQUANT),
        .task_supported_o(multi_dtype_outer_task_supported),
        .direct_array_candidate_o(
          multi_dtype_outer_direct_array_candidate
        ),
        .local_psum_valid_o(multi_dtype_outer_local_psum_valid),
        .matrix_array_issue_o(multi_dtype_outer_array_issue),
        .compute_window_cycles_o(matrix_compute_window_cycles_o),
        .active_step_cycles_o(matrix_active_step_cycles_o),
        .active_pe_slots_o(matrix_active_pe_slots_o),
        .available_pe_slots_o(matrix_available_pe_slots_o),
        .direct_result_o(multi_dtype_outer_direct_result),
        .array_uop_valid_i(
          (scalar_pe_req_valid && active_path_q == PATH_SCALAR) ||
          (shared_pe_req_valid_i && active_path_q == PATH_IDLE &&
           !shared_pe_busy_q && !task_valid_i &&
           shared_pe_request_supported)
        ),
        .array_uop_ready_o(multi_dtype_outer_array_uop_ready),
        .array_uop_mode_i(
          active_path_q == PATH_SCALAR ? 2'd0 : 2'd1
        ),
        .array_uop_start_i(1'b1),
        .array_uop_last_i(1'b1),
        .array_uop_dtype_i(
          active_path_q == PATH_SCALAR ? scalar_array_exec_dtype :
          shared_pe_req_dtype_a_i
        ),
        .array_uop_row_mask_i(
          active_path_q == PATH_SCALAR ? 16'h0001 :
          shared_pe_lane_mask
        ),
        .array_uop_col_mask_i(
          active_path_q == PATH_SCALAR ? 16'h0001 : 16'hffff
        ),
        .array_uop_row_operands_i(
          active_path_q == PATH_SCALAR ?
          scalar_array_uop_row_operands : shared_array_uop_row_operands
        ),
        .array_uop_col_operands_i(
          active_path_q == PATH_SCALAR ?
          scalar_array_uop_col_operands : shared_array_uop_col_operands
        ),
        .array_uop_result_pair_i(3'd0),
        .array_uop_rsp_valid_o(
          multi_dtype_outer_array_uop_rsp_valid
        ),
        .array_uop_rsp_low_o(multi_dtype_outer_array_uop_rsp_low),
        .array_uop_rsp_high_o(multi_dtype_outer_array_uop_rsp_high),
        .done_valid_o(multi_dtype_outer_done_valid),
        .done_ready_i(active_path_q == PATH_GROUP_REQUANT
          ? group_requant_direct_done_ready
          : (done_ready_i && active_path_q == PATH_OUTER)),
        .done_status_o(multi_dtype_outer_done_status),
        .done_fault_addr_o(multi_dtype_outer_done_fault_addr),
        .done_progress_o(multi_dtype_outer_done_progress),
        .l1_req_valid_o(multi_dtype_outer_l1_req_valid),
        .l1_req_ready_i(
          (active_path_q == PATH_OUTER && l1_req_ready_i) ||
          (active_path_q == PATH_GROUP_REQUANT && l1_req_ready_i &&
           !group_requant_l1_owner_full && group_requant_l1_direct_grant)
        ),
        .l1_req_write_o(multi_dtype_outer_l1_req_write),
        .l1_req_addr_o(multi_dtype_outer_l1_req_addr),
        .l1_req_wdata_o(multi_dtype_outer_l1_req_wdata),
        .l1_req_wstrb_o(multi_dtype_outer_l1_req_wstrb),
        .l1_rsp_valid_i(
          (active_path_q == PATH_OUTER && l1_rsp_valid_i) ||
          (active_path_q == PATH_GROUP_REQUANT && l1_rsp_valid_i &&
           !group_requant_l1_owner_empty && group_requant_l1_head_direct)
        ),
        .l1_rsp_ready_o(multi_dtype_outer_l1_rsp_ready),
        .l1_rsp_rdata_i(l1_rsp_rdata_i),
        .l1_rsp_status_i(l1_rsp_status_i),
        .panel_req_valid_o(multi_dtype_outer_panel_req_valid),
        .panel_req_ready_i(
          panel_req_ready_i &&
          (active_path_q == PATH_OUTER || active_path_q == PATH_GROUP_REQUANT)
        ),
        .panel_req_write_o(multi_dtype_outer_panel_req_write),
        .panel_req_b_only_o(multi_dtype_outer_panel_req_b_only),
        .panel_req_compact_a_o(multi_dtype_outer_panel_req_compact_a),
        .panel_req_dtype_o(multi_dtype_outer_panel_req_dtype),
        .panel_req_a_base_o(multi_dtype_outer_panel_req_a_base),
        .panel_req_b_base_o(multi_dtype_outer_panel_req_b_base),
        .panel_req_c_base_o(multi_dtype_outer_panel_req_c_base),
        .panel_req_group_o(multi_dtype_outer_panel_req_group),
        .panel_req_pair_o(multi_dtype_outer_panel_req_pair),
        .panel_req_wdata_o(multi_dtype_outer_panel_req_wdata),
        .panel_rsp_valid_i(
          panel_rsp_valid_i &&
          (active_path_q == PATH_OUTER || active_path_q == PATH_GROUP_REQUANT)
        ),
        .panel_rsp_ready_o(multi_dtype_outer_panel_rsp_ready),
        .panel_rsp_rdata_i(panel_rsp_rdata_i),
        .panel_rsp_status_i(panel_rsp_status_i)
      );
    end else begin : g_no_outer_engine
      assign direct_activation_sum_capable=0;assign direct_activation_sum_valid=0;assign direct_activation_sum=0;
      assign matrix_compute_window_cycles_o = 64'd0;
      assign matrix_active_step_cycles_o = 64'd0;
      assign matrix_active_pe_slots_o = 64'd0;
      assign matrix_available_pe_slots_o = 64'd0;
      always_comb begin
        multi_dtype_outer_task_ready = 1'b0;
        multi_dtype_outer_done_valid = 1'b0;
        multi_dtype_outer_done_status = NPU_STATUS_BAD_DESC;
        multi_dtype_outer_done_fault_addr = 48'd0;
        multi_dtype_outer_done_progress = 64'd0;
        multi_dtype_outer_l1_req_valid = 1'b0;
        multi_dtype_outer_l1_req_write = 1'b0;
        multi_dtype_outer_l1_req_addr = 20'd0;
        multi_dtype_outer_l1_req_wdata = 64'd0;
        multi_dtype_outer_l1_req_wstrb = 8'd0;
        multi_dtype_outer_l1_rsp_ready = 1'b0;
        multi_dtype_outer_panel_req_valid = 1'b0;
        multi_dtype_outer_panel_req_write = 1'b0;
        multi_dtype_outer_panel_req_b_only = 1'b0;
        multi_dtype_outer_panel_req_compact_a = 1'b0;
        multi_dtype_outer_panel_req_dtype = '0;
        multi_dtype_outer_panel_req_a_base = '0;
        multi_dtype_outer_panel_req_b_base = '0;
        multi_dtype_outer_panel_req_c_base = '0;
        multi_dtype_outer_panel_req_group = '0;
        multi_dtype_outer_panel_req_pair = '0;
        multi_dtype_outer_panel_req_wdata = '0;
        multi_dtype_outer_panel_rsp_ready = 1'b0;
        multi_dtype_outer_task_supported = 1'b0;
        multi_dtype_outer_direct_array_candidate = 1'b0;
        multi_dtype_outer_local_psum_valid = 1'b0;
        multi_dtype_outer_array_issue = 1'b0;
        multi_dtype_outer_array_uop_ready = 1'b0;
        multi_dtype_outer_array_uop_rsp_valid = 1'b0;
        multi_dtype_outer_array_uop_rsp_low = '0;
        multi_dtype_outer_array_uop_rsp_high = '0;
        multi_dtype_outer_direct_result = '0;
      end
    end
  endgenerate

  always_comb begin
    done_valid_o = 1'b0;
    done_status_o = NPU_STATUS_SUCCESS;
    done_fault_addr_o = 48'd0;
    done_progress_o = 64'd0;
    l1_req_valid_o = 1'b0;
    l1_req_write_o = 1'b0;
    l1_req_addr_o = 21'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    l1_rsp_ready_o = 1'b0;
    panel_req_valid_o = 1'b0;
    panel_req_write_o = 1'b0;
    panel_req_b_only_o = 1'b0;
    panel_req_compact_a_o = 1'b0;
    panel_req_dtype_o = '0;
    panel_req_a_base_o = '0;
    panel_req_b_base_o = '0;
    panel_req_c_base_o = '0;
    panel_req_group_o = '0;
    panel_req_pair_o = '0;
    panel_rsp_ready_o = 1'b0;
    case (active_path_q)
      PATH_SCALAR: begin
        done_valid_o = scalar_done_valid;
        done_status_o = scalar_done_status;
        done_fault_addr_o = scalar_done_fault_addr;
        done_progress_o = scalar_done_progress;
        l1_req_valid_o = scalar_l1_req_valid;
        l1_req_write_o = scalar_l1_req_write;
        l1_req_addr_o = scalar_l1_req_addr;
        l1_req_wdata_o = scalar_l1_req_wdata;
        l1_req_wstrb_o = scalar_l1_req_wstrb;
        l1_rsp_ready_o = scalar_l1_rsp_ready;
      end

      PATH_GROUP_REQUANT: begin
        done_valid_o = group_requant_done_valid;
        done_status_o = group_requant_done_status;
        done_fault_addr_o = group_requant_done_fault_addr;
        done_progress_o = group_requant_done_progress;
        if (group_requant_l1_direct_grant) begin
          l1_req_valid_o = multi_dtype_outer_l1_req_valid;
          l1_req_write_o = multi_dtype_outer_l1_req_write;
          l1_req_addr_o = multi_dtype_outer_l1_req_addr;
          l1_req_wdata_o = multi_dtype_outer_l1_req_wdata;
          l1_req_wstrb_o = multi_dtype_outer_l1_req_wstrb;
          l1_rsp_ready_o = multi_dtype_outer_l1_rsp_ready;
        end else if (group_requant_l1_ctrl_grant) begin
          l1_req_valid_o = group_requant_l1_req_valid;
          l1_req_write_o = group_requant_l1_req_write;
          l1_req_addr_o = group_requant_l1_req_addr;
          l1_req_wdata_o = group_requant_l1_req_wdata;
          l1_req_wstrb_o = group_requant_l1_req_wstrb;
          l1_rsp_ready_o = group_requant_l1_rsp_ready;
        end
        l1_req_valid_o = (group_requant_l1_direct_grant || group_requant_l1_ctrl_grant) &&
                         !group_requant_l1_owner_full;
        if (!group_requant_l1_owner_empty)
          l1_rsp_ready_o = group_requant_l1_head_direct
            ? multi_dtype_outer_l1_rsp_ready : group_requant_l1_rsp_ready;
        panel_req_valid_o = multi_dtype_outer_panel_req_valid;
        panel_req_write_o = multi_dtype_outer_panel_req_write;
        panel_req_b_only_o = multi_dtype_outer_panel_req_b_only;
        panel_req_compact_a_o = multi_dtype_outer_panel_req_compact_a;
        panel_req_dtype_o = multi_dtype_outer_panel_req_dtype;
        panel_req_a_base_o = multi_dtype_outer_panel_req_a_base;
        panel_req_b_base_o = multi_dtype_outer_panel_req_b_base;
        panel_req_c_base_o = multi_dtype_outer_panel_req_c_base;
        panel_req_group_o = multi_dtype_outer_panel_req_group;
        panel_req_pair_o = multi_dtype_outer_panel_req_pair;
        panel_rsp_ready_o = multi_dtype_outer_panel_rsp_ready;
      end

      PATH_OUTER: begin
        done_valid_o = multi_dtype_outer_done_valid;
        done_status_o = multi_dtype_outer_done_status;
        done_fault_addr_o = multi_dtype_outer_done_fault_addr;
        done_progress_o = multi_dtype_outer_done_progress;
        l1_req_valid_o = multi_dtype_outer_l1_req_valid;
        l1_req_write_o = multi_dtype_outer_l1_req_write;
        l1_req_addr_o = multi_dtype_outer_l1_req_addr;
        l1_req_wdata_o = multi_dtype_outer_l1_req_wdata;
        l1_req_wstrb_o = multi_dtype_outer_l1_req_wstrb;
        l1_rsp_ready_o = multi_dtype_outer_l1_rsp_ready;
        panel_req_valid_o = multi_dtype_outer_panel_req_valid;
        panel_req_write_o = multi_dtype_outer_panel_req_write;
        panel_req_b_only_o = multi_dtype_outer_panel_req_b_only;
        panel_req_compact_a_o = multi_dtype_outer_panel_req_compact_a;
        panel_req_dtype_o = multi_dtype_outer_panel_req_dtype;
        panel_req_a_base_o = multi_dtype_outer_panel_req_a_base;
        panel_req_b_base_o = multi_dtype_outer_panel_req_b_base;
        panel_req_c_base_o = multi_dtype_outer_panel_req_c_base;
        panel_req_group_o = multi_dtype_outer_panel_req_group;
        panel_req_pair_o = multi_dtype_outer_panel_req_pair;
        panel_rsp_ready_o = multi_dtype_outer_panel_rsp_ready;
      end

      PATH_REJECT: begin
        done_valid_o = 1'b1;
        done_status_o = NPU_STATUS_BAD_DESC;
      end

      default: begin end
    endcase
  end

`ifndef SYNTHESIS
  // Simulation-only route coverage; no software-visible counter exists.
  logic [31:0] multi_dtype_outer_task_count_q;
  logic [31:0] group_requant_task_count_q;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      multi_dtype_outer_task_count_q <= '0;
      group_requant_task_count_q <= '0;
    end else begin
      if (task_fire && choose_outer)
        multi_dtype_outer_task_count_q <= multi_dtype_outer_task_count_q + 1'b1;
      if (task_fire && choose_group_requant)
        group_requant_task_count_q <= group_requant_task_count_q + 1'b1;
    end
  end
`endif

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      active_path_q <= PATH_IDLE;
      shared_pe_busy_q <= 1'b0;
      shared_pe_local_tag_q <= 11'd0;
      shared_pe_elementwise_q <= 1'b0;
      shared_pe_dtype_a_q <= NPU_DTYPE_INT16;
      shared_pe_dtype_b_q <= NPU_DTYPE_INT16;
      shared_pe_group_enable_q <= 4'd0;
      shared_pe_element_count_q <= 5'd0;
      shared_pe_response_pending_q <= 1'b0;
      shared_pe_rsp_elements_q <= '0;
      group_requant_l1_owner_q <= '0;
      group_requant_l1_owner_wr_q <= '0;
      group_requant_l1_owner_rd_q <= '0;
      group_requant_l1_owner_count_q <= '0;
    end else begin
      if (group_requant_l1_push) begin
        group_requant_l1_owner_q[group_requant_l1_owner_wr_q] <= group_requant_l1_direct_grant;
        group_requant_l1_owner_wr_q <= group_requant_l1_owner_wr_q + 1'b1;
      end
      if (group_requant_l1_pop)
        group_requant_l1_owner_rd_q <= group_requant_l1_owner_rd_q + 1'b1;
      case ({group_requant_l1_push,group_requant_l1_pop})
        2'b10: group_requant_l1_owner_count_q <= group_requant_l1_owner_count_q + 1'b1;
        2'b01: group_requant_l1_owner_count_q <= group_requant_l1_owner_count_q - 1'b1;
        default: begin end
      endcase
      if (shared_pe_accept) begin
        shared_pe_busy_q <= 1'b1;
        shared_pe_local_tag_q <= shared_pe_req_local_tag_i;
        shared_pe_elementwise_q <= shared_pe_req_elementwise_i;
        shared_pe_dtype_a_q <= shared_pe_req_dtype_a_i;
        shared_pe_dtype_b_q <= shared_pe_req_dtype_b_i;
        shared_pe_group_enable_q <= shared_pe_req_group_enable_i;
        shared_pe_element_count_q <= shared_pe_element_count;
      end else if (shared_pe_busy_q && multi_dtype_outer_array_uop_rsp_valid) begin
        shared_pe_response_pending_q <= 1'b1;
        for (integer lane = 0; lane < 16; lane++)
          shared_pe_rsp_elements_q[lane*32 +: 32] <=
            multi_dtype_outer_array_uop_rsp_low[lane*48 +: 32];
      end else if (shared_pe_response_pending_q) begin
        shared_pe_busy_q <= 1'b0;
        shared_pe_response_pending_q <= 1'b0;
      end
      if (task_fire) begin
        if (choose_group_requant)
          active_path_q <= PATH_GROUP_REQUANT;
        else if (choose_outer)
          active_path_q <= PATH_OUTER;
        else if (SCALAR_ENABLE)
          active_path_q <= PATH_SCALAR;
        else
          active_path_q <= PATH_REJECT;
      end else if (
        (active_path_q == PATH_SCALAR &&
         scalar_done_valid && done_ready_i) ||
        (active_path_q == PATH_OUTER &&
         multi_dtype_outer_done_valid && done_ready_i) ||
        (active_path_q == PATH_GROUP_REQUANT &&
         group_requant_done_valid && done_ready_i) ||
        (active_path_q == PATH_REJECT && done_ready_i)
      ) begin
        active_path_q <= PATH_IDLE;
      end
    end
  end

endmodule
