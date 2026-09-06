`timescale 1ns/1ps

module tb_npu_matrix_stream;
  import npu_rtl_pkg::*;

  localparam int unsigned CLIENTS = 2;
  localparam int unsigned L1_BYTES = 64 * 1024;
  localparam int unsigned MATRIX_M = 16;
  localparam int unsigned MATRIX_N = 16;
  localparam int unsigned MATRIX_K = 64;
  localparam int unsigned N_TILES = MATRIX_N / 8;
  localparam int unsigned GEMM_TASKS = 8;
  localparam int unsigned ACCUM_TASKS = 4;
  localparam int unsigned TOTAL_TASKS = GEMM_TASKS + ACCUM_TASKS;
  /*
   * This system-level stream test exercises the default 16x16 outer
   * product array.  Smaller configurable arrays are covered by the
   * dedicated Matrix-engine regression.
   */
  localparam int unsigned BASE_MUL_ROWS = 16;
  localparam int unsigned BASE_MUL_COLS = 16;
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4);
  localparam int unsigned GROUP_OPERAND_W = GROUP_COUNT * 64;
  /* Eight direct-array GEMM tasks and four scalar accumulation tasks. */
  localparam longint unsigned EXECUTION_WINDOW_LIMIT = 64'd900_000;
  localparam int unsigned DIRECT_A_BASE = 'h1000;
  localparam int unsigned DIRECT_B_BASE = 'h2000;
  localparam int unsigned SCALAR_A_BASE = 'h3000;
  localparam int unsigned SCALAR_B_BASE = 'h3400;
  localparam int unsigned GEMM_C_BASE = 'h4000;
  localparam int unsigned GEMM_C_STRIDE = 'h0400;
  localparam int unsigned ACCUM_C_BASE = 'h7000;

  logic clk;
  logic reset_n;

  logic cfe_cmd_valid;
  logic cfe_cmd_ready;
  logic [127:0] cfe_cmd;

  logic matrix_task_valid;
  logic matrix_task_ready;
  logic matrix_outer_supported;
  logic matrix_local_psum_valid_unused;
  logic [7:0] matrix_task_opcode;
  logic [11:0] matrix_task_command_id;
  logic [2047:0] matrix_task_desc;
  logic matrix_done_valid;
  logic matrix_done_ready;
  logic [7:0] matrix_done_status;
  logic [47:0] matrix_done_fault_addr;
  logic [63:0] matrix_done_progress;
  logic [11:0] matrix_active_command_id_q;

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
  logic [11:0] matrix_pe_rsp_tag;
  logic matrix_pe_rsp_elementwise;
  logic [1:0] matrix_pe_rsp_dtype_a;
  logic [1:0] matrix_pe_rsp_dtype_b;
  logic [GROUP_COUNT-1:0] matrix_pe_rsp_group_enable;
  logic matrix_pe_rsp_pair_valid;
  logic matrix_pe_rsp_error;
  logic [GROUP_OPERAND_W-1:0] matrix_pe_rsp_dot_contributions;
  logic [4:0] matrix_pe_rsp_element_count;
  logic [511:0] matrix_pe_rsp_elements;

  logic bfm_req_valid;
  logic bfm_req_ready;
  logic bfm_req_write;
  logic [19:0] bfm_req_addr;
  logic [63:0] bfm_req_wdata;
  logic [7:0] bfm_req_wstrb;
  logic bfm_rsp_valid;
  logic bfm_rsp_ready;
  logic [63:0] bfm_rsp_rdata;
  logic [2:0] bfm_rsp_status;

  logic panel_req_valid;
  logic panel_req_ready;
  logic panel_req_write;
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

  logic [CLIENTS-1:0] l1_req_valid;
  logic [CLIENTS-1:0] l1_req_ready;
  logic [CLIENTS-1:0] l1_req_write;
  logic [CLIENTS*20-1:0] l1_req_addr;
  logic [CLIENTS*64-1:0] l1_req_wdata;
  logic [CLIENTS*8-1:0] l1_req_wstrb;
  logic [CLIENTS-1:0] l1_rsp_valid;
  logic [CLIENTS-1:0] l1_rsp_ready;
  logic [CLIENTS-1:0] l1_write_pending_unused;
  logic l1_panel_write_pending_unused;
  logic [CLIENTS*64-1:0] l1_rsp_rdata;
  logic [CLIENTS*3-1:0] l1_rsp_status;
  logic l1_idle;

  logic completion_valid;
  logic [11:0] completion_command_id;
  logic [3:0] completion_engine;
  logic [7:0] completion_opcode;
  logic [7:0] completion_status;
  logic [47:0] completion_fault_addr;
  logic [63:0] completion_progress;

  longint unsigned cycle_count;
  longint unsigned dispatch_cycle [0:TOTAL_TASKS-1];
  longint unsigned done_cycle [0:TOTAL_TASKS-1];
  logic [11:0] dispatch_command_id [0:TOTAL_TASKS-1];
  longint unsigned gap_decode_scan [0:TOTAL_TASKS-2];
  longint unsigned gap_decode_pending [0:TOTAL_TASKS-2];
  longint unsigned gap_dispatch_buffer [0:TOTAL_TASKS-2];
  longint unsigned gap_scheduler_active [0:TOTAL_TASKS-2];
  longint unsigned gap_other [0:TOTAL_TASKS-2];
  logic [TOTAL_TASKS-1:0] dispatch_seen_q;
  logic [TOTAL_TASKS-1:0] completion_seen_q;
  logic gap_tracking_q;
  longint unsigned gap_decode_scan_q;
  longint unsigned gap_decode_pending_q;
  longint unsigned gap_dispatch_buffer_q;
  longint unsigned gap_scheduler_active_q;
  longint unsigned gap_other_q;
  int unsigned accepted_count;
  int unsigned dispatch_count;
  int unsigned done_count;
  int unsigned completion_count;
  int unsigned matrix_prefetch_hit_count;
  longint unsigned matrix_active_cycles;
  longint unsigned matrix_idle_pending_cycles;
  longint unsigned scheduler_decode_cycles;
  longint unsigned l1_request_cycles;
  longint unsigned l1_read_requests;
  longint unsigned l1_write_requests;
  longint unsigned l1_wait_cycles;
  longint unsigned mac_cycles;
  longint unsigned array_core_cycles;
  longint unsigned outer_load_cycles;
  longint unsigned outer_epilogue_cycles;
  longint unsigned outer_c_access_cycles;

  always #5 clk = ~clk;

  function automatic integer a_value(
    input integer row,
    input integer k
  );
    return ((row * 3 + k * 5) % 7) - 3;
  endfunction

  function automatic integer b_value(
    input integer k,
    input integer col
  );
    return ((k * 7 + col * 3) % 9) - 4;
  endfunction

  function automatic integer dot_value(
    input integer row,
    input integer col
  );
    integer result;
    begin
      result = 0;
      for (int unsigned k = 0; k < MATRIX_K; k++)
        result += a_value(row, k) * b_value(k, col);
      return 32'(result);
    end
  endfunction

  function automatic integer initial_accum_value(
    input integer row,
    input integer col
  );
    return (row * 17) - (col * 3) + 5;
  endfunction

  function automatic logic [127:0] make_command(
    input logic [5:0] command_opcode,
    input logic [9:0] command_id,
    input logic [1:0] dtype,
    input logic [79:0] payload
  );
    logic [127:0] command;
    begin
      command = 128'd0;
      command[127:122] = command_opcode;
      command[121:112] = command_id;
      command[111:104] = 8'hff;
      command[103:96] = 8'hff;
      command[95:88] = 8'hff;
      command[81:80] = dtype;
      command[79:0] = payload;
      return command;
    end
  endfunction

  function automatic logic [127:0] task_command(
    input int unsigned task_index
  );
    logic [79:0] payload;
    logic [13:0] c_ref;
    begin
      if (task_index < GEMM_TASKS) begin
        c_ref =
          14'((GEMM_C_BASE + task_index * GEMM_C_STRIDE) >> 6);
        payload = {
          14'(DIRECT_A_BASE >> 6),
          14'(DIRECT_B_BASE >> 6),
          c_ref,
          6'(MATRIX_M - 1),
          6'(MATRIX_N - 1),
          /* Direct K occupies the full cmd[25:12] field. */
          14'(MATRIX_K - 1),
          11'd0,
          1'b0
        };
        return make_command(
          6'd35,
          10'(task_index + 1),
          NPU_DTYPE_INT8,
          payload
        );
      end

      payload = {
        14'(SCALAR_A_BASE >> 6),
        14'(SCALAR_B_BASE >> 6),
        14'(ACCUM_C_BASE >> 6),
        12'd0,
        6'(MATRIX_M - 1),
        6'(MATRIX_N - 1),
        6'(MATRIX_K - 1),
        1'b0,
        NPU_DTYPE_INT32,
        5'd0
      };
      return make_command(
        6'd14,
        10'(task_index + 1),
        NPU_DTYPE_INT8,
        payload
      );
    end
  endfunction

  task automatic l1_write_word(
    input logic [19:0] address,
    input logic [63:0] data,
    input logic [7:0] strobe
  );
    begin
      @(negedge clk);
      bfm_req_valid = 1'b1;
      bfm_req_write = 1'b1;
      bfm_req_addr = address;
      bfm_req_wdata = data;
      bfm_req_wstrb = strobe;
      while (!bfm_req_ready)
        @(negedge clk);
      @(posedge clk);
      @(negedge clk);
      bfm_req_valid = 1'b0;
      while (!bfm_rsp_valid)
        @(negedge clk);
      if (bfm_rsp_status != NPU_L1_OK)
        $fatal(
          1,
          "L1 preload write failed at %05x: status=%0d",
          address,
          bfm_rsp_status
        );
    end
  endtask

  task automatic l1_read_word(
    input logic [19:0] address,
    output logic [63:0] data
  );
    begin
      @(negedge clk);
      bfm_req_valid = 1'b1;
      bfm_req_write = 1'b0;
      bfm_req_addr = address;
      bfm_req_wdata = 64'd0;
      bfm_req_wstrb = 8'd0;
      while (!bfm_req_ready)
        @(negedge clk);
      @(posedge clk);
      @(negedge clk);
      bfm_req_valid = 1'b0;
      while (!bfm_rsp_valid)
        @(negedge clk);
      if (bfm_rsp_status != NPU_L1_OK)
        $fatal(
          1,
          "L1 verification read failed at %05x: status=%0d",
          address,
          bfm_rsp_status
        );
      data = bfm_rsp_rdata;
    end
  endtask

  task automatic preload_operands;
    logic [63:0] word_data;
    integer address;
    begin
      for (int unsigned group = 0;
           group < MATRIX_K / 4; group++) begin
        for (int unsigned row = 0; row < MATRIX_M; row++) begin
          word_data = 64'd0;
          for (int unsigned lane = 0; lane < 4; lane++) begin
            word_data[lane*8 +: 8] =
              8'(a_value(row, group * 4 + lane));
          end
          address = DIRECT_A_BASE + group * 128 + row * 8;
          l1_write_word(20'(address), word_data, 8'hff);
        end
        for (int unsigned k_lane = 0; k_lane < 4; k_lane++) begin
          for (int unsigned half = 0; half < 2; half++) begin
            word_data = 64'd0;
            for (int unsigned lane = 0; lane < 8; lane++) begin
              word_data[lane*8 +: 8] =
                8'(b_value(group * 4 + k_lane, half * 8 + lane));
            end
            address =
              DIRECT_B_BASE + group * 64 + (k_lane * 2 + half) * 8;
            l1_write_word(20'(address), word_data, 8'hff);
          end
        end
      end

      for (int unsigned row = 0; row < MATRIX_M; row++) begin
        for (int unsigned k_base = 0; k_base < MATRIX_K; k_base += 8) begin
          word_data = 64'd0;
          for (int unsigned lane = 0; lane < 8; lane++)
            word_data[lane*8 +: 8] = 8'(a_value(row, k_base + lane));
          address = SCALAR_A_BASE + row * MATRIX_K + k_base;
          l1_write_word(20'(address), word_data, 8'hff);
        end
      end

      for (int unsigned k_block = 0;
           k_block < MATRIX_K; k_block += 16) begin
        for (int unsigned n_tile = 0;
             n_tile < N_TILES; n_tile++) begin
          for (int unsigned k_lane = 0; k_lane < 16; k_lane++) begin
            word_data = 64'd0;
            for (int unsigned lane = 0; lane < 8; lane++) begin
              word_data[lane*8 +: 8] =
                8'(b_value(k_block + k_lane, n_tile * 8 + lane));
            end
            address =
              SCALAR_B_BASE +
              (k_block / 16) * N_TILES * 128 +
              n_tile * 128 +
              k_lane * 8;
            l1_write_word(20'(address), word_data, 8'hff);
          end
        end
      end

      for (int unsigned row = 0; row < MATRIX_M; row++) begin
        for (int unsigned col = 0; col < MATRIX_N; col += 2) begin
          word_data = 64'd0;
          word_data[31:0] = 32'(initial_accum_value(row, col));
          word_data[63:32] = 32'(initial_accum_value(row, col + 1));
          address = ACCUM_C_BASE + (row * MATRIX_N + col) * 4;
          l1_write_word(20'(address), word_data, 8'hff);
        end
      end
    end
  endtask

  task automatic verify_gemm_outputs;
    logic [63:0] word_data;
    integer address;
    integer actual;
    integer expected;
    begin
      for (int unsigned task_index = 0;
           task_index < GEMM_TASKS; task_index++) begin
        for (int unsigned row = 0; row < MATRIX_M; row++) begin
          for (int unsigned col_base = 0;
               col_base < MATRIX_N; col_base += 2) begin
            address = GEMM_C_BASE + task_index * GEMM_C_STRIDE +
              (col_base / 2) * 128 + row * 8;
            l1_read_word(20'(address), word_data);
            for (int unsigned lane = 0; lane < 2; lane++) begin
              actual = $signed(word_data[lane*32 +: 32]);
              expected = dot_value(row, col_base + lane);
              if (actual != expected)
                $fatal(
                  1,
                  "GEMM task=%0d row=%0d col=%0d got=%0d expected=%0d",
                  task_index,
                  row,
                  col_base + lane,
                  actual,
                  expected
                );
            end
          end
        end
      end
    end
  endtask

  task automatic verify_accum_output;
    logic [63:0] word_data;
    integer address;
    integer actual;
    integer expected;
    begin
      for (int unsigned row = 0; row < MATRIX_M; row++) begin
        for (int unsigned col = 0; col < MATRIX_N; col += 2) begin
          address = ACCUM_C_BASE + (row * MATRIX_N + col) * 4;
          l1_read_word(20'(address), word_data);
          for (int unsigned lane = 0; lane < 2; lane++) begin
            actual = $signed(word_data[lane*32 +: 32]);
            expected =
              initial_accum_value(row, col + lane) +
              ACCUM_TASKS * dot_value(row, col + lane);
            if (actual != expected)
              $fatal(
                1,
                "GEMM_ACCUM row=%0d col=%0d got=%0d expected=%0d",
                row,
                col + lane,
                actual,
                expected
              );
          end
        end
      end
    end
  endtask

  assign l1_req_valid = {
    matrix_l1_req_valid,
    bfm_req_valid
  };
  assign l1_req_write = {
    matrix_l1_req_write,
    bfm_req_write
  };
  assign l1_req_addr = {
    matrix_l1_req_addr,
    bfm_req_addr
  };
  assign l1_req_wdata = {
    matrix_l1_req_wdata,
    bfm_req_wdata
  };
  assign l1_req_wstrb = {
    matrix_l1_req_wstrb,
    bfm_req_wstrb
  };
  assign l1_rsp_ready = {
    matrix_l1_rsp_ready,
    bfm_rsp_ready
  };

  assign bfm_req_ready = l1_req_ready[0];
  assign matrix_l1_req_ready = l1_req_ready[1];
  assign bfm_rsp_valid = l1_rsp_valid[0];
  assign matrix_l1_rsp_valid = l1_rsp_valid[1];
  assign bfm_rsp_rdata = l1_rsp_rdata[0*64 +: 64];
  assign matrix_l1_rsp_rdata = l1_rsp_rdata[1*64 +: 64];
  assign bfm_rsp_status = l1_rsp_status[0*3 +: 3];
  assign matrix_l1_rsp_status = l1_rsp_status[1*3 +: 3];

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
    .l1_idle_o(l1_idle),
    .write_pending_o(l1_write_pending_unused),
    .panel_write_pending_o(l1_panel_write_pending_unused)
  );

  npu_matrix_engine #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_matrix (
    .clk_i(clk),
    .reset_n(reset_n),
    .task_valid_i(matrix_task_valid),
    .task_ready_o(matrix_task_ready),
    .opcode_i(matrix_task_opcode),
    .command_id_i(matrix_task_command_id),
    .desc_i(matrix_task_desc),
    .task_outer_supported_o(matrix_outer_supported),
    .local_psum_valid_o(matrix_local_psum_valid_unused),
    .pe_req_valid_o(matrix_pe_req_valid),
    .pe_req_ready_i(matrix_pe_req_ready),
    .pe_req_local_tag_o(matrix_pe_req_tag),
    .pe_req_elementwise_o(matrix_pe_req_elementwise),
    .pe_req_dtype_a_o(matrix_pe_req_dtype_a),
    .pe_req_dtype_b_o(matrix_pe_req_dtype_b),
    .pe_req_group_enable_o(matrix_pe_req_group_enable),
    .pe_req_operand_a_o(matrix_pe_req_operand_a),
    .pe_req_operand_b_o(matrix_pe_req_operand_b),
    .pe_rsp_valid_i(matrix_pe_rsp_valid),
    .pe_rsp_local_tag_i(matrix_pe_rsp_tag[10:0]),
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
    .done_valid_o(matrix_done_valid),
    .done_ready_i(matrix_done_ready),
    .done_status_o(matrix_done_status),
    .done_fault_addr_o(matrix_done_fault_addr),
    .done_progress_o(matrix_done_progress),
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
    .panel_req_valid_o(panel_req_valid),
    .panel_req_ready_i(panel_req_ready),
    .panel_req_write_o(panel_req_write),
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

  npu_shared_mac_pe_array #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) u_matrix_pe (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(matrix_pe_req_valid),
    .req_ready_o(matrix_pe_req_ready),
    .req_client_tag_i({1'b0, matrix_pe_req_tag}),
    .req_elementwise_i(matrix_pe_req_elementwise),
    .req_dtype_a_i(matrix_pe_req_dtype_a),
    .req_dtype_b_i(matrix_pe_req_dtype_b),
    .req_group_enable_i(matrix_pe_req_group_enable),
    .req_operand_a_i(matrix_pe_req_operand_a),
    .req_operand_b_i(matrix_pe_req_operand_b),
    .rsp_valid_o(matrix_pe_rsp_valid),
    .rsp_client_tag_o(matrix_pe_rsp_tag),
    .rsp_elementwise_o(matrix_pe_rsp_elementwise),
    .rsp_dtype_a_o(matrix_pe_rsp_dtype_a),
    .rsp_dtype_b_o(matrix_pe_rsp_dtype_b),
    .rsp_group_enable_o(matrix_pe_rsp_group_enable),
    .rsp_pair_valid_o(matrix_pe_rsp_pair_valid),
    .rsp_error_o(matrix_pe_rsp_error),
    .rsp_dot_contributions_o(
      matrix_pe_rsp_dot_contributions
    ),
    .rsp_element_count_o(matrix_pe_rsp_element_count),
    .rsp_elements_o(matrix_pe_rsp_elements)
  );

  /* verilator lint_off PINCONNECTEMPTY */
  npu_task_scheduler #(
    .TASK_SLOTS(16),
    .EVENT_COUNT(255)
  ) u_scheduler (
    .clk_i(clk),
    .reset_n(reset_n),
    .enable_i(1'b1),
    .quiesce_i(1'b0),
    .abort_i(1'b0),
    .cfe_cmd_valid_i(cfe_cmd_valid),
    .cfe_cmd_ready_o(cfe_cmd_ready),
    .cfe_cmd_i(cfe_cmd),
    .input_base_i(48'd0),
    .weight_base_i(48'd0),
    .work_base_i(48'd0),
    .output_base_i(48'd0),
    .kv_base_i(48'd0),
    .param_l1_base_i(20'd0),
    .cmd_id_lookup_valid_i(1'b0),
    .cmd_id_lookup_ready_o(),
    .cmd_id_lookup_id_i(10'd0),
    .cmd_id_lookup_rsp_valid_o(),
    .cmd_id_busy_o(),
    .dma_task_valid_o(),
    .dma_task_ready_i(1'b0),
    .dma_task_opcode_o(),
    .dma_task_command_id_o(),
    .dma_task_desc_flat_o(),
    .dma_done_valid_i(1'b0),
    .dma_done_ready_o(),
    .dma_done_command_id_i(12'd0),
    .dma_done_status_i(NPU_STATUS_SUCCESS),
    .dma_done_fault_addr_i(48'd0),
    .dma_done_progress_i(64'd0),
    .matrix_task_valid_o(matrix_task_valid),
    .matrix_task_ready_i(matrix_task_ready),
    .matrix_task_opcode_o(matrix_task_opcode),
    .matrix_task_command_id_o(matrix_task_command_id),
    .matrix_task_desc_flat_o(matrix_task_desc),
    .matrix_done_valid_i(matrix_done_valid),
    .matrix_done_ready_o(matrix_done_ready),
    .matrix_done_command_id_i(matrix_active_command_id_q),
    .matrix_done_status_i(matrix_done_status),
    .matrix_done_fault_addr_i(matrix_done_fault_addr),
    .matrix_done_progress_i(matrix_done_progress),
    .vector_task_valid_o(),
    .vector_task_ready_i(1'b0),
    .vector_task_opcode_o(),
    .vector_task_command_id_o(),
    .vector_task_desc_flat_o(),
    .vector_done_valid_i(1'b0),
    .vector_done_ready_o(),
    .vector_done_command_id_i(12'd0),
    .vector_done_status_i(NPU_STATUS_SUCCESS),
    .vector_done_fault_addr_i(48'd0),
    .vector_done_progress_i(64'd0),
    .complex_task_valid_o(),
    .complex_task_ready_i(1'b0),
    .complex_task_opcode_o(),
    .complex_task_command_id_o(),
    .complex_task_desc_flat_o(),
    .complex_done_valid_i(1'b0),
    .complex_done_ready_o(),
    .complex_done_command_id_i(12'd0),
    .complex_done_status_i(NPU_STATUS_SUCCESS),
    .complex_done_fault_addr_i(48'd0),
    .complex_done_progress_i(64'd0),
    .completion_valid_o(completion_valid),
    .completion_ready_i(1'b1),
    .completion_command_id_o(completion_command_id),
    .completion_engine_o(completion_engine),
    .completion_opcode_o(completion_opcode),
    .completion_status_o(completion_status),
    .completion_fault_addr_o(completion_fault_addr),
    .completion_progress_o(completion_progress),
    .completion_irq_success_o(),
    .completion_irq_error_o(),
    .axi_ctl_valid_i(1'b0),
    .axi_ctl_ready_o(),
    .axi_ctl_op_i(2'd0),
    .axi_ctl_arg0_i(64'd0),
    .axi_ctl_arg1_i(64'd0),
    .axi_ctl_cancel_i(1'b0),
    .axi_ctl_rsp_valid_o(),
    .axi_ctl_rsp_ready_i(1'b1),
    .axi_ctl_rsp_data_o(),
    .event_query_valid_i(1'b0),
    .event_query_ref_i(12'd0),
    .event_query_found_o(),
    .event_query_state_o(),
    .event_query_producer_command_id_o(),
    .task_query_valid_i(1'b0),
    .task_query_command_id_i(12'd0),
    .task_query_found_o(),
    .task_query_state_o(),
    .task_query_status_o(),
    .task_query_fault_addr_o(),
    .task_query_progress_o(),
    .task_query_user_tag_o(),
    .task_query_signal_event_o(),
    .task_query_error_info_o(),
    .task_query_done_flags_o(),
    .task_ack_valid_i(1'b0),
    .task_ack_command_id_i(12'd0),
    .task_ack_ready_o(),
    .matrix_done_protocol_error_o(),
    .scheduler_idle_o(),
    .scheduler_quiescent_o(),
    .engine_quiescent_o(),
    .task_occupancy_o()
  );
  /* verilator lint_on PINCONNECTEMPTY */

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      matrix_active_command_id_q <= 12'd0;
    end else if (matrix_task_valid && matrix_task_ready) begin
      matrix_active_command_id_q <= matrix_task_command_id;
    end
  end

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      cycle_count <= 0;
      accepted_count <= 0;
      dispatch_count <= 0;
      done_count <= 0;
      completion_count <= 0;
      matrix_prefetch_hit_count <= 0;
      dispatch_seen_q <= '0;
      completion_seen_q <= '0;
      gap_tracking_q <= 1'b0;
      gap_decode_scan_q <= 0;
      gap_decode_pending_q <= 0;
      gap_dispatch_buffer_q <= 0;
      gap_scheduler_active_q <= 0;
      gap_other_q <= 0;
      matrix_active_cycles <= 0;
      matrix_idle_pending_cycles <= 0;
      scheduler_decode_cycles <= 0;
      l1_request_cycles <= 0;
      l1_read_requests <= 0;
      l1_write_requests <= 0;
      l1_wait_cycles <= 0;
      mac_cycles <= 0;
      array_core_cycles <= 0;
      outer_load_cycles <= 0;
      outer_epilogue_cycles <= 0;
      outer_c_access_cycles <= 0;
    end else begin
      cycle_count <= cycle_count + 1;

      if (cfe_cmd_valid && cfe_cmd_ready)
        accepted_count <= accepted_count + 1;

      if (matrix_task_valid && matrix_task_ready) begin
        if (dispatch_count >= TOTAL_TASKS)
          $fatal(1, "unexpected extra Matrix dispatch");
        dispatch_cycle[dispatch_count] <= cycle_count;
        dispatch_command_id[dispatch_count] <= matrix_task_command_id;
        if (
          matrix_task_command_id == 0 ||
          int'(matrix_task_command_id) > TOTAL_TASKS ||
          dispatch_seen_q[matrix_task_command_id - 1]
        )
          $fatal(
            1,
            "invalid or repeated dispatch id=%0d",
            matrix_task_command_id
          );
        dispatch_seen_q[matrix_task_command_id - 1] <= 1'b1;
        if (
          (int'(matrix_task_command_id) <= GEMM_TASKS &&
           matrix_task_opcode != NPU_OPCODE_DIRECT_GEMM) ||
          (int'(matrix_task_command_id) > GEMM_TASKS &&
           matrix_task_opcode != NPU_OPCODE_GEMM_ACCUM)
        )
          $fatal(
            1,
            "dispatch opcode mismatch for task %0d: %02x",
            dispatch_count,
            matrix_task_opcode
          );
        if (gap_tracking_q) begin
          gap_decode_scan[dispatch_count-1] <= gap_decode_scan_q;
          gap_decode_pending[dispatch_count-1] <=
            gap_decode_pending_q;
          gap_dispatch_buffer[dispatch_count-1] <=
            gap_dispatch_buffer_q;
          gap_scheduler_active[dispatch_count-1] <=
            gap_scheduler_active_q;
          gap_other[dispatch_count-1] <= gap_other_q;
          gap_tracking_q <= 1'b0;
        end
        dispatch_count <= dispatch_count + 1;
      end

      if (panel_req_valid && panel_req_ready &&
          matrix_active_command_id_q >= 1 &&
          matrix_active_command_id_q <= GEMM_TASKS) begin
        if (!panel_req_write) begin
          if (panel_req_group >= (MATRIX_K + 3) / 4)
            $fatal(
              1,
              "Direct panel group=%0d exceeds expected INT8 groups=%0d",
              panel_req_group, (MATRIX_K + 3) / 4
            );
          if (panel_req_a_base + panel_req_group * 128 + 128 >
              L1_BYTES)
            $fatal(
              1,
              "Direct A panel out of range group=%0d first=%05x end=%05x",
              panel_req_group,
              panel_req_a_base + panel_req_group * 128,
              panel_req_a_base + panel_req_group * 128 + 127
            );
          if (panel_req_b_base + panel_req_group * 64 + 64 >
              L1_BYTES)
            $fatal(
              1,
              "Direct B panel out of range group=%0d first=%05x end=%05x",
              panel_req_group,
              panel_req_b_base + panel_req_group * 64,
              panel_req_b_base + panel_req_group * 64 + 63
            );
        end else if (panel_req_c_base + panel_req_pair * 128 + 128 >
                     L1_BYTES) begin
          $fatal(
            1,
            "Direct C panel out of range pair=%0d first=%05x end=%05x",
            panel_req_pair,
            panel_req_c_base + panel_req_pair * 128,
            panel_req_c_base + panel_req_pair * 128 + 127
          );
        end
      end

      if (matrix_done_valid && matrix_done_ready) begin
        if (done_count >= TOTAL_TASKS)
          $fatal(1, "unexpected extra Matrix completion");
        done_cycle[done_count] <= cycle_count;
        if (
          matrix_active_command_id_q !=
          dispatch_command_id[done_count]
        )
          $fatal(
            1,
            "done id=%0d does not match dispatched id=%0d",
            matrix_active_command_id_q,
            dispatch_command_id[done_count]
          );
        if (matrix_done_status != NPU_STATUS_SUCCESS)
          $fatal(
            1,
            "Matrix task %0d failed: status=%0d fault=%012x",
            done_count,
            matrix_done_status,
            matrix_done_fault_addr
          );
        if (matrix_done_progress != MATRIX_M * MATRIX_N)
          $fatal(
            1,
            "Matrix task %0d progress=%0d expected=%0d",
            done_count,
            matrix_done_progress,
            MATRIX_M * MATRIX_N
          );
        if (done_count + 1 < TOTAL_TASKS) begin
          if (u_scheduler.matrix_dispatch_valid_q)
            matrix_prefetch_hit_count <=
              matrix_prefetch_hit_count + 1;
          gap_tracking_q <= 1'b1;
          gap_decode_scan_q <= 0;
          gap_decode_pending_q <= 0;
          gap_dispatch_buffer_q <= 0;
          gap_scheduler_active_q <= 0;
          gap_other_q <= 0;
        end
        done_count <= done_count + 1;
      end

      if (completion_valid) begin
        if (
          completion_command_id == 0 ||
          int'(completion_command_id) > TOTAL_TASKS ||
          completion_seen_q[completion_command_id - 1] ||
          completion_engine != NPU_ENGINE_MATRIX ||
          completion_status != NPU_STATUS_SUCCESS ||
          completion_fault_addr != 48'd0 ||
          completion_progress != MATRIX_M * MATRIX_N
        )
          $fatal(
            1,
            "scheduler completion failed: id=%0d status=%0d",
            completion_command_id,
            completion_status
          );
        completion_seen_q[completion_command_id - 1] <= 1'b1;
        completion_count <= completion_count + 1;
      end

      if (
        gap_tracking_q &&
        !(matrix_task_valid && matrix_task_ready)
      ) begin
        if (u_scheduler.decode_scan_active_q)
          gap_decode_scan_q <= gap_decode_scan_q + 1;
        if (u_scheduler.decode_pending_valid_q)
          gap_decode_pending_q <= gap_decode_pending_q + 1;
        if (u_scheduler.matrix_dispatch_valid_q)
          gap_dispatch_buffer_q <= gap_dispatch_buffer_q + 1;
        if (u_scheduler.matrix_active_q)
          gap_scheduler_active_q <= gap_scheduler_active_q + 1;
        if (
          !u_scheduler.decode_scan_active_q &&
          !u_scheduler.decode_pending_valid_q &&
          !u_scheduler.matrix_dispatch_valid_q &&
          !u_scheduler.matrix_active_q
        )
          gap_other_q <= gap_other_q + 1;
      end

      if (dispatch_count != 0 && done_count < TOTAL_TASKS) begin
        if (u_matrix.active_path_q != 3'd0)
          matrix_active_cycles <= matrix_active_cycles + 1;
        if (
          matrix_task_ready &&
          dispatch_count < TOTAL_TASKS
        )
          matrix_idle_pending_cycles <=
            matrix_idle_pending_cycles + 1;
        if (u_scheduler.decode_scan_active_q)
          scheduler_decode_cycles <= scheduler_decode_cycles + 1;
      end

      if (matrix_l1_req_valid && matrix_l1_req_ready) begin
        l1_request_cycles <= l1_request_cycles + 1;
        if (matrix_l1_req_write)
          l1_write_requests <= l1_write_requests + 1;
        else
          l1_read_requests <= l1_read_requests + 1;
      end
      if (matrix_l1_req_valid && !matrix_l1_req_ready)
        l1_wait_cycles <= l1_wait_cycles + 1;

      if (matrix_pe_req_valid && matrix_pe_req_ready)
        mac_cycles <= mac_cycles + 1;
      if (
        u_matrix.g_outer_engine.u_multi_dtype_outer_engine
          .u_controller.state_q == 4'd5
      )
        array_core_cycles <= array_core_cycles + 1;
      if (
        u_matrix.g_outer_engine.u_multi_dtype_outer_engine
          .u_controller.state_q inside {
          4'd1, 4'd2, 4'd3, 4'd4
        }
      )
        outer_load_cycles <= outer_load_cycles + 1;
      if (
        u_matrix.g_outer_engine.u_multi_dtype_outer_engine
          .u_controller.state_q inside {
          4'd6, 4'd7
        }
      )
        outer_epilogue_cycles <= outer_epilogue_cycles + 1;
      if (
        u_matrix.g_outer_engine.u_multi_dtype_outer_engine
          .u_controller.state_q inside {
          4'd8, 4'd9
        }
      )
        outer_c_access_cycles <= outer_c_access_cycles + 1;
    end
  end

  initial begin
    logic [63:0] execution_window;
    logic [63:0] total_gap_cycles;
    logic [63:0] min_gap_cycles;
    logic [63:0] max_gap_cycles;
    int unsigned command_index;
    int unsigned timeout;

    clk = 1'b0;
    reset_n = 1'b0;
    cfe_cmd_valid = 1'b0;
    cfe_cmd = 128'd0;
    bfm_req_valid = 1'b0;
    bfm_req_write = 1'b0;
    bfm_req_addr = 20'd0;
    bfm_req_wdata = 64'd0;
    bfm_req_wstrb = 8'd0;
    bfm_rsp_ready = 1'b1;

    repeat (5) @(posedge clk);
    reset_n = 1'b1;
    repeat (3) @(posedge clk);

    preload_operands();

    command_index = 0;
    @(negedge clk);
    cfe_cmd_valid = 1'b1;
    cfe_cmd = task_command(command_index);
    while (command_index < TOTAL_TASKS) begin
      @(posedge clk);
      if (cfe_cmd_ready) begin
        command_index++;
        @(negedge clk);
        if (command_index < TOTAL_TASKS)
          cfe_cmd = task_command(command_index);
        else begin
          cfe_cmd_valid = 1'b0;
          cfe_cmd = 128'd0;
        end
      end else begin
        @(negedge clk);
      end
    end

    timeout = 0;
    while (done_count < TOTAL_TASKS && timeout < 1000000) begin
      @(posedge clk);
      timeout++;
    end
    if (done_count != TOTAL_TASKS) begin
      $display(
        "Matrix stream state: cycle=%0d path=%0d task_valid=%0b task_opcode=%02x task_id=%0d outer=%0d scalar=%0d dispatched_at=%0d previous_done_at=%0d pe_req=%0b pe_ready=%0b pe_rsp=%0b panel_req=%0b panel_ready=%0b l1_req=%0b l1_ready=%0b l1_rsp=%0b l1_rsp_ready=%0b addr=%05x idle=%0b l1_reqq=%0b l1_completeq=%0b l1_rspq=%b bfm_rsp=%0b",
        cycle_count,
        u_matrix.active_path_q,
        matrix_task_valid,
        matrix_task_opcode,
        matrix_task_command_id,
        u_matrix.g_outer_engine.u_multi_dtype_outer_engine
          .u_controller.state_q,
        u_matrix.g_scalar_engine.u_scalar_engine.state_q,
        dispatch_cycle[9],
        done_cycle[8],
        matrix_pe_req_valid,
        matrix_pe_req_ready,
        matrix_pe_rsp_valid,
        panel_req_valid,
        panel_req_ready,
        matrix_l1_req_valid,
        matrix_l1_req_ready,
        matrix_l1_rsp_valid,
        matrix_l1_rsp_ready,
        matrix_l1_req_addr,
        l1_idle,
        u_l1.request_valid_q,
        u_l1.completion_valid_q,
        u_l1.rsp_valid_o,
        bfm_rsp_valid
      );
      $fatal(
        1,
        "Matrix stream timeout: accepted=%0d dispatch=%0d done=%0d",
        accepted_count,
        dispatch_count,
        done_count
      );
    end

    timeout = 0;
    while (completion_count < TOTAL_TASKS && timeout < 2000) begin
      @(posedge clk);
      timeout++;
    end
    if (completion_count != TOTAL_TASKS)
      $fatal(
        1,
        "scheduler completion count=%0d expected=%0d",
        completion_count,
        TOTAL_TASKS
      );

    verify_gemm_outputs();
    verify_accum_output();

    if (accepted_count != TOTAL_TASKS)
      $fatal(
        1,
        "accepted command count=%0d expected=%0d",
        accepted_count,
        TOTAL_TASKS
      );
    if (dispatch_count != TOTAL_TASKS)
      $fatal(
        1,
        "dispatch count=%0d expected=%0d",
        dispatch_count,
        TOTAL_TASKS
      );
    if (dispatch_seen_q != {TOTAL_TASKS{1'b1}})
      $fatal(1, "not every command id reached the Matrix engine");
    if (completion_seen_q != {TOTAL_TASKS{1'b1}})
      $fatal(1, "not every command id reached scheduler completion");
    if (mac_cycles !=
        64'(ACCUM_TASKS) * 64'(MATRIX_M) * 64'(MATRIX_N) *
        64'(MATRIX_K))
      $fatal(
        1,
        "shared MAC cycle count=%0d expected=%0d",
        mac_cycles,
        64'(ACCUM_TASKS) * 64'(MATRIX_M) * 64'(MATRIX_N) *
        64'(MATRIX_K)
      );
    if (array_core_cycles !=
        64'(GEMM_TASKS) * 64'(MATRIX_K) / 64'd4)
      $fatal(
        1,
        "outer array core cycle count=%0d expected=%0d",
        array_core_cycles,
        64'(GEMM_TASKS) * 64'(MATRIX_K) / 64'd4
      );
    if (matrix_prefetch_hit_count != TOTAL_TASKS - 1)
      $fatal(
        1,
        "Matrix prefetch hits=%0d expected=%0d",
        matrix_prefetch_hit_count,
        TOTAL_TASKS - 1
      );

    execution_window =
      done_cycle[TOTAL_TASKS-1] - dispatch_cycle[0] + 1;
    total_gap_cycles = 0;
    min_gap_cycles = 64'hffff_ffff_ffff_ffff;
    max_gap_cycles = 0;
    for (int unsigned task_index = 1;
         task_index < TOTAL_TASKS; task_index++) begin
      logic [63:0] gap_cycles;
      gap_cycles =
        dispatch_cycle[task_index] - done_cycle[task_index-1] - 1;
      total_gap_cycles += gap_cycles;
      if (gap_cycles < min_gap_cycles)
        min_gap_cycles = gap_cycles;
      if (gap_cycles > max_gap_cycles)
        max_gap_cycles = gap_cycles;
      $display(
        "MATRIX_STREAM_GAP previous_id=%0d next_id=%0d cycles=%0d decode_scan=%0d decode_pending=%0d dispatch_buffer=%0d scheduler_active=%0d other=%0d",
        dispatch_command_id[task_index-1],
        dispatch_command_id[task_index],
        gap_cycles,
        gap_decode_scan[task_index-1],
        gap_decode_pending[task_index-1],
        gap_dispatch_buffer[task_index-1],
        gap_scheduler_active[task_index-1],
        gap_other[task_index-1]
      );
    end
    if (total_gap_cycles != 0 || max_gap_cycles != 0)
      $fatal(
        1,
        "Matrix dispatch gap remains: total=%0d max=%0d",
        total_gap_cycles,
        max_gap_cycles
      );
    if (l1_read_requests > 64'd140_000)
      $fatal(
        1,
        "Matrix input beat reuse regressed: reads=%0d limit=140000",
        l1_read_requests
      );
    if (outer_load_cycles > 64'd184320)
      $fatal(
        1,
        "Matrix input load cycles regressed: cycles=%0d limit=184320",
        outer_load_cycles
      );
    /*
     * The limit follows the exact INT8 workload above.  It permits one
     * additional control cycle for each of the sixteen output tiles in a
     * task; any further per-tile increase still fails this test.
     */
    if (execution_window > EXECUTION_WINDOW_LIMIT)
      $fatal(
        1,
        "Matrix execution window regressed: cycles=%0d limit=%0d",
        execution_window,
        EXECUTION_WINDOW_LIMIT
      );

    $display(
      "MATRIX_STREAM_SUMMARY tasks=%0d gemm=%0d gemm_accum=%0d m=%0d n=%0d k=%0d",
      TOTAL_TASKS,
      GEMM_TASKS,
      ACCUM_TASKS,
      MATRIX_M,
      MATRIX_N,
      MATRIX_K
    );
    $display(
      "MATRIX_STREAM_TIMING first_dispatch=%0d last_done=%0d window=%0d active=%0d idle_pending=%0d",
      dispatch_cycle[0],
      done_cycle[TOTAL_TASKS-1],
      execution_window,
      matrix_active_cycles,
      matrix_idle_pending_cycles
    );
    $display(
      "MATRIX_STREAM_DISPATCH accepted=%0d dispatched=%0d done=%0d scheduler_decode=%0d prefetch_hits=%0d",
      accepted_count,
      dispatch_count,
      done_count,
      scheduler_decode_cycles,
      matrix_prefetch_hit_count
    );
    $display(
      "MATRIX_STREAM_TASK_GAPS total=%0d min=%0d max=%0d average_x1000=%0d",
      total_gap_cycles,
      min_gap_cycles,
      max_gap_cycles,
      (total_gap_cycles * 1000) / 64'(TOTAL_TASKS - 1)
    );
    $display(
      "MATRIX_STREAM_L1 requests=%0d reads=%0d writes=%0d wait=%0d wait_x1000=%0d",
      l1_request_cycles,
      l1_read_requests,
      l1_write_requests,
      l1_wait_cycles,
      (l1_wait_cycles * 1000) /
        (l1_request_cycles + l1_wait_cycles)
    );
    $display(
      "MATRIX_STREAM_COMPUTE shared_mac=%0d array_core=%0d load=%0d epilogue=%0d c_access=%0d shared_mac_duty_x1000=%0d",
      mac_cycles,
      array_core_cycles,
      outer_load_cycles,
      outer_epilogue_cycles,
      outer_c_access_cycles,
      (mac_cycles * 1000) / execution_window
    );
    $display("MATRIX_STREAM_TEST PASSED");
    $finish;
  end
endmodule
