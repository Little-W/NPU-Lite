`timescale 1ns/1ps

module tb_npu_matrix_direct_l1;
  import npu_engine_pkg::*;

  localparam int unsigned CLIENTS = 2;
  localparam int unsigned L1_BYTES = 64 * 1024;
  localparam int unsigned A_BASE = 'h1000;
  localparam int unsigned B_BASE = 'h4000;
  localparam int unsigned C_BASE = 'h6000;
  localparam int unsigned M_SIZE = 1;
  localparam int unsigned N_SIZE = 16;
  localparam int unsigned K_SIZE = 511;
  localparam int unsigned GROUPS = (K_SIZE + 15) / 16;

  logic clk;
  logic reset_n;

  logic task_valid;
  logic task_ready;
  logic [2047:0] desc;
  logic task_supported;
  logic direct_array_candidate;
  logic done_valid;
  logic [7:0] done_status;
  logic [47:0] done_fault_addr;
  logic [63:0] done_progress;
  logic matrix_array_issue;

  logic direct_req_valid;
  logic direct_req_ready;
  logic direct_req_write;
  logic [19:0] direct_req_addr;
  logic [63:0] direct_req_wdata;
  logic [7:0] direct_req_wstrb;
  logic direct_rsp_valid;
  logic direct_rsp_ready;
  logic [63:0] direct_rsp_rdata;
  logic [2:0] direct_rsp_status;

  logic bfm_req_valid;
  logic bfm_req_ready;
  logic bfm_req_write;
  logic [19:0] bfm_req_addr;
  logic [63:0] bfm_req_wdata;
  logic [7:0] bfm_req_wstrb;
  logic bfm_rsp_valid;
  logic [63:0] bfm_rsp_rdata;
  logic [2:0] bfm_rsp_status;

  logic [CLIENTS-1:0] l1_req_valid;
  logic [CLIENTS-1:0] l1_req_ready;
  logic [CLIENTS-1:0] l1_req_write;
  logic [CLIENTS*20-1:0] l1_req_addr;
  logic [CLIENTS*64-1:0] l1_req_wdata;
  logic [CLIENTS*8-1:0] l1_req_wstrb;
  logic [CLIENTS-1:0] l1_rsp_valid;
  logic [CLIENTS-1:0] l1_rsp_ready;
  logic [CLIENTS*64-1:0] l1_rsp_rdata;
  logic [CLIENTS*3-1:0] l1_rsp_status;

  logic panel_req_valid;
  logic panel_req_ready;
  logic panel_req_write;
  logic panel_req_b_only;
  logic panel_req_compact_a;
  logic [1:0] panel_req_dtype;
  logic [19:0] panel_req_a_base;
  logic [19:0] panel_req_b_base;
  logic [19:0] panel_req_c_base;
  logic [14:0] panel_req_group;
  logic [2:0] panel_req_pair;
  logic [16*64-1:0] panel_req_wdata;
  logic panel_rsp_valid;
  logic panel_rsp_ready;
  logic [32*64-1:0] panel_rsp_rdata;
  logic [2:0] panel_rsp_status;

  integer cycle_count;
  integer command_start_cycle;
  integer first_issue_cycle;
  integer last_issue_cycle;
  integer issue_count;
  integer direct_a_read_count;
  integer b_only_request_count;
  integer b_only_response_count;
  wire trace_events = $test$plusargs("trace_events");

  always #5 clk = ~clk;

  function automatic integer a_value(input integer k);
    return ((k * 5 + 1) % 13) - 6;
  endfunction

  function automatic integer b_value(input integer k, input integer col);
    return ((k * 7 + col * 2 + 3) % 11) - 5;
  endfunction

  function automatic logic [63:0] packed_a_word(input integer group_index);
    logic [63:0] value;
    integer k;
    begin
      value = '0;
      for (integer lane = 0; lane < 16; lane++) begin
        k = group_index * 16 + lane;
        if (k < K_SIZE)
          value[lane*4 +: 4] = 4'(a_value(k));
      end
      return value;
    end
  endfunction

  function automatic logic [63:0] packed_b_word(
    input integer group_index,
    input integer col
  );
    logic [63:0] value;
    integer k;
    begin
      value = '0;
      for (integer lane = 0; lane < 16; lane++) begin
        k = group_index * 16 + lane;
        if (k < K_SIZE)
          value[lane*4 +: 4] = 4'(b_value(k, col));
      end
      return value;
    end
  endfunction

  task automatic set_byte(input integer byte_index, input logic [7:0] value);
    desc[byte_index*8 +: 8] = value;
  endtask

  task automatic set_word(input integer byte_index, input logic [31:0] value);
    desc[byte_index*8 +: 32] = value;
  endtask

  task automatic set_dword(input integer byte_index, input logic [63:0] value);
    desc[byte_index*8 +: 64] = value;
  endtask

  task automatic l1_access(
    input logic write_access,
    input logic [19:0] address,
    input logic [63:0] write_data,
    output logic [63:0] read_data
  );
    begin
      @(negedge clk);
      bfm_req_valid = 1'b1;
      bfm_req_write = write_access;
      bfm_req_addr = address;
      bfm_req_wdata = write_data;
      bfm_req_wstrb = 8'hff;
      do @(posedge clk); while (!bfm_req_ready);
      @(negedge clk);
      bfm_req_valid = 1'b0;
      while (!bfm_rsp_valid) @(negedge clk);
      if (bfm_rsp_status != npu_rtl_pkg::NPU_L1_OK)
        $fatal(1, "L1 access status=%0d address=%05x", bfm_rsp_status,
               address);
      read_data = bfm_rsp_rdata;
    end
  endtask

  task automatic l1_write_word(
    input logic [19:0] address,
    input logic [63:0] data
  );
    logic [63:0] unused_read_data;
    l1_access(1'b1, address, data, unused_read_data);
  endtask

  task automatic l1_read_word(
    input logic [19:0] address,
    output logic [63:0] data
  );
    l1_access(1'b0, address, 64'd0, data);
  endtask

  assign l1_req_valid = {direct_req_valid, bfm_req_valid};
  assign l1_req_write = {direct_req_write, bfm_req_write};
  assign l1_req_addr = {direct_req_addr, bfm_req_addr};
  assign l1_req_wdata = {direct_req_wdata, bfm_req_wdata};
  assign l1_req_wstrb = {direct_req_wstrb, bfm_req_wstrb};
  assign l1_rsp_ready = {direct_rsp_ready, 1'b1};
  assign bfm_req_ready = l1_req_ready[0];
  assign direct_req_ready = l1_req_ready[1];
  assign bfm_rsp_valid = l1_rsp_valid[0];
  assign direct_rsp_valid = l1_rsp_valid[1];
  assign bfm_rsp_rdata = l1_rsp_rdata[0*64 +: 64];
  assign direct_rsp_rdata = l1_rsp_rdata[1*64 +: 64];
  assign bfm_rsp_status = l1_rsp_status[0*3 +: 3];
  assign direct_rsp_status = l1_rsp_status[1*3 +: 3];

  /* verilator lint_off PINCONNECTEMPTY */
  npu_l1buf #(
    .CLIENTS(CLIENTS),
    .L1_BYTES(L1_BYTES),
    .BANKS(16)
  ) u_l1 (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(l1_req_valid),
    .req_ready_o(l1_req_ready),
    .req_write_i(l1_req_write),
    .req_addr_i(l1_req_addr),
    .req_wdata_i(l1_req_wdata),
    .req_wstrb_i(l1_req_wstrb),
    .rsp_valid_o(l1_rsp_valid),
    .rsp_ready_i(l1_rsp_ready),
    .rsp_rdata_o(l1_rsp_rdata),
    .rsp_status_o(l1_rsp_status),
    .panel_req_valid_i(panel_req_valid),
    .panel_req_ready_o(panel_req_ready),
    .panel_req_write_i(panel_req_write),
    .panel_req_b_only_i(panel_req_b_only),
    .panel_req_compact_a_i(panel_req_compact_a),
    .panel_req_dtype_i(panel_req_dtype),
    .panel_req_a_base_i(panel_req_a_base),
    .panel_req_b_base_i(panel_req_b_base),
    .panel_req_c_base_i(panel_req_c_base),
    .panel_req_group_i(panel_req_group),
    .panel_req_pair_i(panel_req_pair),
    .panel_req_wdata_i(panel_req_wdata),
    .panel_rsp_valid_o(panel_rsp_valid),
    .panel_rsp_ready_i(panel_rsp_ready),
    .panel_rsp_rdata_o(panel_rsp_rdata),
    .panel_rsp_status_o(panel_rsp_status),
    .l1_idle_o(),
    .write_pending_o(),
    .panel_write_pending_o()
  );

  npu_matrix_direct_array_engine dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .task_valid_i(task_valid),
    .task_ready_o(task_ready),
    .opcode_i(NPU_MATRIX_DIRECT_GEMM),
    .command_id_i(12'd1),
    .desc_i(desc),
    .task_supported_o(task_supported),
    .direct_array_candidate_o(direct_array_candidate),
    .local_psum_valid_o(),
    .matrix_array_issue_o(matrix_array_issue),
    .array_uop_valid_i(1'b0),
    .array_uop_ready_o(),
    .array_uop_mode_i(2'd0),
    .array_uop_start_i(1'b0),
    .array_uop_last_i(1'b0),
    .array_uop_dtype_i(NPU_DTYPE_INT4),
    .array_uop_row_mask_i(16'd0),
    .array_uop_col_mask_i(16'd0),
    .array_uop_row_operands_i('0),
    .array_uop_col_operands_i('0),
    .array_uop_result_pair_i(3'd0),
    .array_uop_rsp_valid_o(),
    .array_uop_rsp_low_o(),
    .array_uop_rsp_high_o(),
    .done_valid_o(done_valid),
    .done_ready_i(1'b1),
    .done_status_o(done_status),
    .done_fault_addr_o(done_fault_addr),
    .done_progress_o(done_progress),
    .l1_req_valid_o(direct_req_valid),
    .l1_req_ready_i(direct_req_ready),
    .l1_req_write_o(direct_req_write),
    .l1_req_addr_o(direct_req_addr),
    .l1_req_wdata_o(direct_req_wdata),
    .l1_req_wstrb_o(direct_req_wstrb),
    .l1_rsp_valid_i(direct_rsp_valid),
    .l1_rsp_ready_o(direct_rsp_ready),
    .l1_rsp_rdata_i(direct_rsp_rdata),
    .l1_rsp_status_i(direct_rsp_status),
    .panel_req_valid_o(panel_req_valid),
    .panel_req_ready_i(panel_req_ready),
    .panel_req_write_o(panel_req_write),
    .panel_req_b_only_o(panel_req_b_only),
    .panel_req_compact_a_o(panel_req_compact_a),
    .panel_req_dtype_o(panel_req_dtype),
    .panel_req_a_base_o(panel_req_a_base),
    .panel_req_b_base_o(panel_req_b_base),
    .panel_req_c_base_o(panel_req_c_base),
    .panel_req_group_o(panel_req_group),
    .panel_req_pair_o(panel_req_pair),
    .panel_req_wdata_o(panel_req_wdata),
    .panel_rsp_valid_i(panel_rsp_valid),
    .panel_rsp_ready_o(panel_rsp_ready),
    .panel_rsp_rdata_i(panel_rsp_rdata),
    .panel_rsp_status_i(panel_rsp_status)
  );
  /* verilator lint_on PINCONNECTEMPTY */

  always @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      cycle_count <= 0;
      first_issue_cycle <= -1;
      last_issue_cycle <= -1;
      issue_count <= 0;
      direct_a_read_count <= 0;
      b_only_request_count <= 0;
      b_only_response_count <= 0;
    end else begin
      cycle_count <= cycle_count + 1;
      if (matrix_array_issue) begin
        if (trace_events)
          $display("DIRECT_L1_EVENT cycle=%0d array_issue", cycle_count);
        if (first_issue_cycle < 0) first_issue_cycle <= cycle_count;
        last_issue_cycle <= cycle_count;
        issue_count <= issue_count + 1;
      end
      if (direct_req_valid && direct_req_ready && !direct_req_write)
        direct_a_read_count <= direct_a_read_count + 1;
      if (panel_req_valid && panel_req_ready && panel_req_b_only &&
          !panel_req_write) begin
        if (trace_events)
          $display("DIRECT_L1_EVENT cycle=%0d b_request group=%0d",
                   cycle_count, panel_req_group);
        b_only_request_count <= b_only_request_count + 1;
      end
      if (panel_rsp_valid && panel_rsp_ready &&
          b_only_response_count < GROUPS) begin
        if (trace_events)
          $display("DIRECT_L1_EVENT cycle=%0d b_response", cycle_count);
        b_only_response_count <= b_only_response_count + 1;
      end
    end
  end

  initial begin
    logic [63:0] read_data;
    longint signed expected;
    integer timeout;

    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    desc = '0;
    bfm_req_valid = 1'b0;
    bfm_req_write = 1'b0;
    bfm_req_addr = '0;
    bfm_req_wdata = '0;
    bfm_req_wstrb = '0;

    repeat (5) @(posedge clk);
    reset_n = 1'b1;
    repeat (3) @(posedge clk);

    for (integer group_index = 0; group_index < GROUPS; group_index++) begin
      l1_write_word(20'(A_BASE + group_index * 128),
                    packed_a_word(group_index));
      for (integer col = 0; col < N_SIZE; col++)
        l1_write_word(20'(B_BASE + group_index * 128 + col * 8),
                      packed_b_word(group_index, col));
    end

    set_byte('h00, 8'h01);
    set_byte('h01, 8'h02);
    desc['h02*8 +: 16] = 16'd256;
    set_dword('h08, 64'(A_BASE));
    set_dword('h10, 64'(B_BASE));
    set_dword('h20, 64'(C_BASE));
    set_word('h38, {24'd0, NPU_DTYPE_INT32, NPU_DTYPE_INT32,
                    NPU_DTYPE_INT4, NPU_DTYPE_INT4});
    set_word('h40, M_SIZE);
    set_word('h44, N_SIZE);
    set_word('h48, K_SIZE);
    set_word('h4c, 32'd1);
    set_word('h5c, 32'h0000_0080);
    set_word('h60, GROUPS * 128);
    set_word('h64, GROUPS * 128);
    set_word('h68, 32'd1024);
    set_byte('h90, 8'd7);
    set_byte('h91, 8'd8);
    set_byte('h92, 8'd11);
    #1;
    if (!task_supported || !direct_array_candidate)
      $fatal(1, "M1 INT4 descriptor rejected");

    @(negedge clk);
    command_start_cycle = cycle_count;
    task_valid = 1'b1;
    do @(posedge clk); while (!task_ready);
    @(negedge clk);
    task_valid = 1'b0;

    timeout = 0;
    while (!done_valid && timeout < 5000) begin
      @(posedge clk);
      timeout++;
    end
    if (!done_valid)
      $fatal(1, "real-L1 Direct command timeout");
    if (done_status != NPU_STATUS_SUCCESS || done_fault_addr != 0 ||
        done_progress != M_SIZE * N_SIZE)
      $fatal(1, "Direct completion status=%0d fault=%h progress=%0d",
             done_status, done_fault_addr, done_progress);

    if (direct_a_read_count != GROUPS)
      $fatal(1, "A reads=%0d expected=%0d", direct_a_read_count, GROUPS);
    if (b_only_request_count != GROUPS)
      $fatal(1, "B-only requests=%0d expected=%0d", b_only_request_count,
             GROUPS);
    if (b_only_response_count != GROUPS)
      $fatal(1, "B-only responses=%0d expected=%0d", b_only_response_count,
             GROUPS);
    if (issue_count != GROUPS)
      $fatal(1, "array issues=%0d expected=%0d", issue_count, GROUPS);
    if (last_issue_cycle - first_issue_cycle + 1 != GROUPS)
      $fatal(1, "array issue window has bubbles first=%0d last=%0d count=%0d",
             first_issue_cycle, last_issue_cycle, issue_count);
    if (dut.u_datapath.compute_window_cycles_o != 64'(GROUPS) ||
        dut.u_datapath.active_step_cycles_o != 64'(GROUPS))
      $fatal(1, "compute counters window=%0d active=%0d expected=%0d",
             dut.u_datapath.compute_window_cycles_o,
             dut.u_datapath.active_step_cycles_o, GROUPS);
    if (dut.u_datapath.active_pe_slots_o != GROUPS * 16 ||
        dut.u_datapath.available_pe_slots_o != GROUPS * 16)
      $fatal(1, "PE slots active=%0d available=%0d expected=%0d",
             dut.u_datapath.active_pe_slots_o,
             dut.u_datapath.available_pe_slots_o, GROUPS * 16);

    for (integer col = 0; col < N_SIZE; col += 2) begin
      l1_read_word(20'(C_BASE + (col / 2) * 128), read_data);
      for (integer pair_lane = 0; pair_lane < 2; pair_lane++) begin
        expected = 0;
        for (integer k = 0; k < K_SIZE; k++)
          expected += a_value(k) * b_value(k, col + pair_lane);
        if ($signed(read_data[pair_lane*32 +: 32]) != 32'(expected))
          $fatal(1, "result col=%0d got=%0d expected=%0d",
                 col + pair_lane,
                 $signed(read_data[pair_lane*32 +: 32]), expected);
      end
    end

    $display("DIRECT_REAL_L1_PASS m=%0d n=%0d k=%0d groups=%0d command_cycles=%0d issue_window=%0d a_reads=%0d b_only=%0d pe_time_x1000=%0d pe_steady_x1000=1000 pe_space_x1000=1000",
             M_SIZE, N_SIZE, K_SIZE, GROUPS,
             cycle_count - command_start_cycle,
             last_issue_cycle - first_issue_cycle + 1,
             direct_a_read_count, b_only_request_count,
             (issue_count * 1000) / (cycle_count - command_start_cycle));
    $finish;
  end
endmodule
