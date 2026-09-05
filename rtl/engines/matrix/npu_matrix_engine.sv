module npu_matrix_engine #(
  parameter bit LOCAL_PSUM_ENABLE = 1'b1,
  parameter bit SCALAR_ENABLE = 1'b1,
  parameter bit OUTER_ENABLE = 1'b1,
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,
  output logic          task_outer_supported_o,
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
  input  logic [2:0]    l1_rsp_status_i,

  output logic          panel_req_valid_o,
  input  logic          panel_req_ready_i,
  output logic          panel_req_write_o,
  output logic [1:0]    panel_req_dtype_o,
  output logic [19:0]   panel_req_a_base_o,
  output logic [19:0]   panel_req_b_base_o,
  output logic [19:0]   panel_req_c_base_o,
  output logic [14:0]   panel_req_group_o,
  output logic [2:0]    panel_req_pair_o,
  output logic [16*64-1:0] panel_req_wdata_o,
  input  logic          panel_rsp_valid_i,
  output logic          panel_rsp_ready_o,
  input  logic [24*64-1:0] panel_rsp_rdata_i,
  input  logic [2:0]    panel_rsp_status_i
);

  import npu_engine_pkg::*;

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
  logic [19:0] scalar_l1_req_addr;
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
  logic [19:0] multi_dtype_outer_l1_req_addr;
  logic [63:0] multi_dtype_outer_l1_req_wdata;
  logic [7:0] multi_dtype_outer_l1_req_wstrb;
  logic multi_dtype_outer_l1_rsp_ready;
  logic multi_dtype_outer_panel_req_valid;
  logic multi_dtype_outer_panel_req_write;
  logic [1:0] multi_dtype_outer_panel_req_dtype;
  logic [19:0] multi_dtype_outer_panel_req_a_base;
  logic [19:0] multi_dtype_outer_panel_req_b_base;
  logic [19:0] multi_dtype_outer_panel_req_c_base;
  logic [14:0] multi_dtype_outer_panel_req_group;
  logic [2:0] multi_dtype_outer_panel_req_pair;
  logic [16*64-1:0] multi_dtype_outer_panel_req_wdata;
  logic multi_dtype_outer_panel_rsp_ready;
  logic multi_dtype_outer_task_supported;
  logic multi_dtype_outer_direct_array_candidate;
  logic multi_dtype_outer_local_psum_valid;
  logic multi_dtype_outer_array_uop_ready;
  logic multi_dtype_outer_array_uop_rsp_valid;
  logic [16*48-1:0] multi_dtype_outer_array_uop_rsp_low;
  logic [16*48-1:0] multi_dtype_outer_array_uop_rsp_high;
  logic [16*32-1:0] scalar_array_uop_row_operands;
  logic [16*32-1:0] scalar_array_uop_col_operands;
  logic [511:0] scalar_array_rsp_elements;

  wire scalar_array_narrow_pair =
    (scalar_pe_req_dtype_a == NPU_DTYPE_INT4 ||
     scalar_pe_req_dtype_a == NPU_DTYPE_INT8) &&
    (scalar_pe_req_dtype_b == NPU_DTYPE_INT4 ||
     scalar_pe_req_dtype_b == NPU_DTYPE_INT8);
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
  end

  wire choose_outer =
    multi_dtype_outer_task_supported &&
    multi_dtype_outer_direct_array_candidate;
  wire idle_path = active_path_q == PATH_IDLE;
  wire accept_scalar = idle_path && !choose_outer && SCALAR_ENABLE;
  wire accept_outer = idle_path && choose_outer;
  wire accept_reject = idle_path && !choose_outer && !SCALAR_ENABLE;
  wire task_fire = task_valid_i && task_ready_o;
  /* Scalar arithmetic responses now come from the unified Direct array.
   * Keep the retired external Matrix-MAC response port and optional panel
   * configurations lint-clean while the request port remains observable
   * for the existing performance counters. */
  wire unused_outer_panel_inputs = ^{
    LOCAL_PSUM_ENABLE,
    multi_dtype_outer_task_valid,
    pe_req_ready_i,
    pe_rsp_valid_i,
    pe_rsp_local_tag_i,
    pe_rsp_elementwise_i,
    pe_rsp_dtype_a_i,
    pe_rsp_dtype_b_i,
    pe_rsp_group_enable_i,
    pe_rsp_pair_valid_i,
    pe_rsp_error_i,
    pe_rsp_dot_contributions_i,
    pe_rsp_element_count_i,
    pe_rsp_elements_i,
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
  assign multi_dtype_outer_task_valid = task_valid_i && accept_outer;
  assign task_ready_o =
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

  generate
    if (OUTER_ENABLE) begin : g_outer_engine
      npu_matrix_direct_array_engine u_multi_dtype_outer_engine (
        .clk_i(clk_i),
        .reset_n(reset_n),
        .task_valid_i(multi_dtype_outer_task_valid),
        .task_ready_o(multi_dtype_outer_task_ready),
        .opcode_i(opcode_i),
        .command_id_i(command_id_i),
        .desc_i(desc_i),
        .task_supported_o(multi_dtype_outer_task_supported),
        .direct_array_candidate_o(
          multi_dtype_outer_direct_array_candidate
        ),
        .local_psum_valid_o(multi_dtype_outer_local_psum_valid),
        .array_uop_valid_i(
          scalar_pe_req_valid && active_path_q == PATH_SCALAR
        ),
        .array_uop_ready_o(multi_dtype_outer_array_uop_ready),
        .array_uop_mode_i(2'd0),
        .array_uop_start_i(1'b1),
        .array_uop_last_i(1'b1),
        .array_uop_dtype_i(scalar_array_exec_dtype),
        .array_uop_row_mask_i(16'h0001),
        .array_uop_col_mask_i(16'h0001),
        .array_uop_row_operands_i(scalar_array_uop_row_operands),
        .array_uop_col_operands_i(scalar_array_uop_col_operands),
        .array_uop_result_pair_i(3'd0),
        .array_uop_rsp_valid_o(
          multi_dtype_outer_array_uop_rsp_valid
        ),
        .array_uop_rsp_low_o(multi_dtype_outer_array_uop_rsp_low),
        .array_uop_rsp_high_o(multi_dtype_outer_array_uop_rsp_high),
        .done_valid_o(multi_dtype_outer_done_valid),
        .done_ready_i(
          done_ready_i && active_path_q == PATH_OUTER
        ),
        .done_status_o(multi_dtype_outer_done_status),
        .done_fault_addr_o(multi_dtype_outer_done_fault_addr),
        .done_progress_o(multi_dtype_outer_done_progress),
        .l1_req_valid_o(multi_dtype_outer_l1_req_valid),
        .l1_req_ready_i(
          l1_req_ready_i && active_path_q == PATH_OUTER
        ),
        .l1_req_write_o(multi_dtype_outer_l1_req_write),
        .l1_req_addr_o(multi_dtype_outer_l1_req_addr),
        .l1_req_wdata_o(multi_dtype_outer_l1_req_wdata),
        .l1_req_wstrb_o(multi_dtype_outer_l1_req_wstrb),
        .l1_rsp_valid_i(
          l1_rsp_valid_i && active_path_q == PATH_OUTER
        ),
        .l1_rsp_ready_o(multi_dtype_outer_l1_rsp_ready),
        .l1_rsp_rdata_i(l1_rsp_rdata_i),
        .l1_rsp_status_i(l1_rsp_status_i),
        .panel_req_valid_o(multi_dtype_outer_panel_req_valid),
        .panel_req_ready_i(
          panel_req_ready_i && active_path_q == PATH_OUTER
        ),
        .panel_req_write_o(multi_dtype_outer_panel_req_write),
        .panel_req_dtype_o(multi_dtype_outer_panel_req_dtype),
        .panel_req_a_base_o(multi_dtype_outer_panel_req_a_base),
        .panel_req_b_base_o(multi_dtype_outer_panel_req_b_base),
        .panel_req_c_base_o(multi_dtype_outer_panel_req_c_base),
        .panel_req_group_o(multi_dtype_outer_panel_req_group),
        .panel_req_pair_o(multi_dtype_outer_panel_req_pair),
        .panel_req_wdata_o(multi_dtype_outer_panel_req_wdata),
        .panel_rsp_valid_i(
          panel_rsp_valid_i && active_path_q == PATH_OUTER
        ),
        .panel_rsp_ready_o(multi_dtype_outer_panel_rsp_ready),
        .panel_rsp_rdata_i(panel_rsp_rdata_i),
        .panel_rsp_status_i(panel_rsp_status_i)
      );
    end else begin : g_no_outer_engine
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
        multi_dtype_outer_array_uop_ready = 1'b0;
        multi_dtype_outer_array_uop_rsp_valid = 1'b0;
        multi_dtype_outer_array_uop_rsp_low = '0;
        multi_dtype_outer_array_uop_rsp_high = '0;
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
    l1_req_addr_o = 20'd0;
    l1_req_wdata_o = 64'd0;
    l1_req_wstrb_o = 8'd0;
    l1_rsp_ready_o = 1'b0;
    panel_req_valid_o = 1'b0;
    panel_req_write_o = 1'b0;
    panel_req_dtype_o = '0;
    panel_req_a_base_o = '0;
    panel_req_b_base_o = '0;
    panel_req_c_base_o = '0;
    panel_req_group_o = '0;
    panel_req_pair_o = '0;
    panel_rsp_ready_o = 1'b0;
    pe_req_valid_o = 1'b0;
    pe_req_local_tag_o = 11'd0;
    pe_req_elementwise_o = 1'b0;
    pe_req_dtype_a_o = NPU_DTYPE_INT16;
    pe_req_dtype_b_o = NPU_DTYPE_INT16;
    pe_req_group_enable_o = '0;
    pe_req_operand_a_o = '0;
    pe_req_operand_b_o = '0;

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
        pe_req_valid_o = scalar_pe_req_valid;
        pe_req_local_tag_o = scalar_pe_req_local_tag;
        pe_req_elementwise_o = scalar_pe_req_elementwise;
        pe_req_dtype_a_o = scalar_pe_req_dtype_a;
        pe_req_dtype_b_o = scalar_pe_req_dtype_b;
        pe_req_group_enable_o[3:0] =
          scalar_pe_req_group_enable;
        pe_req_operand_a_o[255:0] = scalar_pe_req_operand_a;
        pe_req_operand_b_o[255:0] = scalar_pe_req_operand_b;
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
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) multi_dtype_outer_task_count_q <= '0;
    else if (task_fire && choose_outer)
      multi_dtype_outer_task_count_q <= multi_dtype_outer_task_count_q + 1'b1;
  end
`endif

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      active_path_q <= PATH_IDLE;
    end else begin
      if (task_fire) begin
        if (choose_outer)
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
        (active_path_q == PATH_REJECT && done_ready_i)
      ) begin
        active_path_q <= PATH_IDLE;
      end
    end
  end

endmodule
