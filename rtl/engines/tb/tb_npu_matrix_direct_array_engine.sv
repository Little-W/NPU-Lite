`timescale 1ns/1ps

module tb_npu_matrix_direct_array_engine;
  import npu_engine_pkg::*;

  /* Reserve independent A, B, and C panel regions. */
  localparam integer MEM_BYTES = 262144;
  localparam integer A_BASE = 0;
  localparam integer B_BASE = 65536;
  localparam integer C_BASE = 131072;

  logic clk;
  logic reset_n;
  logic task_valid;
  logic task_ready;
  logic [7:0] opcode;
  logic [11:0] command_id;
  logic [2047:0] desc;
  logic task_supported;
  logic direct_array_candidate;
  logic local_psum_valid;
  logic done_valid;
  logic [7:0] done_status;
  logic [47:0] done_fault_addr;
  logic [63:0] done_progress;
  logic l1_req_valid;
  logic l1_req_ready;
  logic l1_req_write;
  logic [19:0] l1_req_addr;
  logic [63:0] l1_req_wdata;
  logic [7:0] l1_req_wstrb;
  logic l1_rsp_valid;
  logic l1_rsp_ready;
  logic [63:0] l1_rsp_rdata;
  logic [2:0] l1_rsp_status;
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
  logic [24*64-1:0] panel_rsp_rdata;
  logic [2:0] panel_rsp_status;
  logic panel_pending_q;
  int unsigned panel_delay_q;
  int unsigned panel_sequence_q;
  wire panel_gaps = $test$plusargs("panel_gaps");
  logic [24*64-1:0] panel_data_q;
  logic [2:0] panel_status_q;

  wire unused_task_outputs = ^{task_ready, local_psum_valid};

  function automatic logic is_narrow(input logic [1:0] dtype);
    is_narrow = dtype == NPU_DTYPE_INT4 || dtype == NPU_DTYPE_INT8;
  endfunction

  npu_matrix_direct_array_engine dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .task_valid_i(task_valid),
    .task_ready_o(task_ready),
    .opcode_i(opcode),
    .command_id_i(command_id),
    .desc_i(desc),
    .task_supported_o(task_supported),
    .direct_array_candidate_o(direct_array_candidate),
    .local_psum_valid_o(local_psum_valid),
    .done_valid_o(done_valid),
    .done_ready_i(1'b1),
    .done_status_o(done_status),
    .done_fault_addr_o(done_fault_addr),
    .done_progress_o(done_progress),
    .l1_req_valid_o(l1_req_valid),
    .l1_req_ready_i(l1_req_ready),
    .l1_req_write_o(l1_req_write),
    .l1_req_addr_o(l1_req_addr),
    .l1_req_wdata_o(l1_req_wdata),
    .l1_req_wstrb_o(l1_req_wstrb),
    .l1_rsp_valid_i(l1_rsp_valid),
    .l1_rsp_ready_o(l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata),
    .l1_rsp_status_i(l1_rsp_status),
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

  npu_pipelined_memory_model #(
    .ADDR_W(20),
    .MEM_BYTES(MEM_BYTES),
    .QUEUE_DEPTH(16),
    .RESPONSE_LATENCY(2)
  ) l1 (
    .clk_i(clk),
    .reset_n(reset_n),
    .stall_mode_i(1'b0),
    .req_valid_i(l1_req_valid),
    .req_ready_o(l1_req_ready),
    .req_write_i(l1_req_write),
    .req_addr_i(l1_req_addr),
    .req_wdata_i(l1_req_wdata),
    .req_wstrb_i(l1_req_wstrb),
    .rsp_valid_o(l1_rsp_valid),
    .rsp_ready_i(l1_rsp_ready),
    .rsp_rdata_o(l1_rsp_rdata),
    .rsp_status_o(l1_rsp_status)
  );

  assign panel_req_ready = !panel_pending_q || (panel_rsp_valid && panel_rsp_ready);
  assign panel_rsp_valid = panel_pending_q && panel_delay_q == 0;
  assign panel_rsp_rdata = panel_data_q;
  assign panel_rsp_status = panel_status_q;

  function automatic logic panel_lane_enabled(input integer lane);
    begin
      if (panel_req_write || panel_req_dtype == NPU_DTYPE_INT32)
        panel_lane_enabled = lane < 16;
      else if (lane < 16)
        panel_lane_enabled = 1'b1;
      else
        panel_lane_enabled =
          is_narrow(panel_req_dtype) || lane < 20;
    end
  endfunction

  function automatic logic [19:0] panel_lane_address(input integer lane);
    logic [20:0] address;
    begin
      if (panel_req_write || panel_req_dtype == NPU_DTYPE_INT32) begin
        address = {1'b0, panel_req_c_base} +
          ({18'd0, panel_req_pair} << 7) + 21'(lane << 3);
      end else if (lane < 16) begin
        address = {1'b0, panel_req_a_base} +
          ({6'd0, panel_req_group} << 7) + 21'(lane << 3);
      end else begin
        address = {1'b0, panel_req_b_base} +
          ({6'd0, panel_req_group} <<
            (is_narrow(panel_req_dtype) ? 6 : 5)) +
          21'((lane - 16) << 3);
      end
      panel_lane_address = address[19:0];
    end
  endfunction

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      panel_pending_q <= 1'b0;
      panel_delay_q <= 0;
      panel_sequence_q <= 0;
      panel_data_q <= '0;
      panel_status_q <= '0;
    end else begin
      if (panel_delay_q != 0) panel_delay_q <= panel_delay_q - 1;
      if (panel_rsp_valid && panel_rsp_ready)
        panel_pending_q <= 1'b0;
      if (panel_req_valid && panel_req_ready) begin
        panel_pending_q <= 1'b1;
        panel_delay_q <= panel_gaps ? panel_sequence_q % 4 : 0;
        panel_sequence_q <= panel_sequence_q + 1;
        for (integer lane = 0; lane < 24; lane++) begin
          if (panel_lane_enabled(lane)) begin
            if (panel_req_write) begin
              for (integer byte_idx = 0; byte_idx < 8; byte_idx++) begin
                if (lane < 16) begin
                  l1.mem[panel_lane_address(lane) + byte_idx] <=
                    panel_req_wdata[lane*64 + byte_idx*8 +: 8];
                end
              end
            end
            panel_data_q[lane*64 +: 64] <= {
              l1.mem[panel_lane_address(lane) + 7],
              l1.mem[panel_lane_address(lane) + 6],
              l1.mem[panel_lane_address(lane) + 5],
              l1.mem[panel_lane_address(lane) + 4],
              l1.mem[panel_lane_address(lane) + 3],
              l1.mem[panel_lane_address(lane) + 2],
              l1.mem[panel_lane_address(lane) + 1],
              l1.mem[panel_lane_address(lane)]
            };
          end else begin
            panel_data_q[lane*64 +: 64] <= 64'd0;
          end
        end
        panel_status_q <= 3'd0;
      end
    end
  end

  always #5 clk = ~clk;

  function automatic integer a_value(
    input logic [1:0] dtype,
    input integer row,
    input integer k
  );
    integer raw;
    begin
      if (dtype == npu_engine_pkg::NPU_DTYPE_INT16 &&
          $test$plusargs("saturate_int16")) begin
        a_value = 32767;
      end else begin
      raw = ((row * 3 + k * 5 + 1) % 13) - 6;
      a_value = dtype == npu_engine_pkg::NPU_DTYPE_INT16 ? raw * 127 : raw;
      end
    end
  endfunction

  function automatic integer b_value(
    input logic [1:0] dtype,
    input integer k,
    input integer col
  );
    integer raw;
    begin
      if (dtype == npu_engine_pkg::NPU_DTYPE_INT16 &&
          $test$plusargs("saturate_int16")) begin
        b_value = 32767;
      end else begin
      raw = ((k * 7 + col * 2 + 3) % 11) - 5;
      b_value = dtype == npu_engine_pkg::NPU_DTYPE_INT16 ? raw * 113 : raw;
      end
    end
  endfunction

  function automatic integer b_offset(
    input logic [1:0] dtype,
    input integer k,
    input integer col,
    input integer n_size
  );
    integer element_index;
    integer element_bytes;
    begin
      element_bytes = dtype == npu_engine_pkg::NPU_DTYPE_INT16 ? 2 : 1;
      element_index = ((((k / 16) * ((n_size + 7) / 8) +
                         (col / 8)) * 16 + (k % 16)) * 8) +
                       (col % 8);
      b_offset = element_index * element_bytes;
    end
  endfunction

  task automatic write_value(
    input integer address,
    input logic [1:0] dtype,
    input logic signed [15:0] value
  );
    begin
      l1.mem[address] = value[7:0];
      if (dtype == npu_engine_pkg::NPU_DTYPE_INT16)
        l1.mem[address + 1] = value[15:8];
    end
  endtask

  function automatic integer read_s32(input integer address);
    logic signed [31:0] value;
    begin
      value = {l1.mem[address + 3], l1.mem[address + 2],
               l1.mem[address + 1], l1.mem[address]};
      read_s32 = value;
    end
  endfunction

  task automatic set_byte(input integer byte_index, input logic [7:0] value);
    begin
      desc[byte_index * 8 +: 8] = value;
    end
  endtask

  task automatic set_word(input integer byte_index, input logic [31:0] value);
    begin
      desc[byte_index * 8 +: 32] = value;
    end
  endtask

  task automatic set_dword(input integer byte_index, input logic [63:0] value);
    begin
      desc[byte_index * 8 +: 64] = value;
    end
  endtask

  task automatic run_case(
    input logic [1:0] dtype,
    input integer m_size,
    input integer n_size,
    input integer k_size,
    input integer c_seed,
    input string label
  );
    integer address;
    longint signed expected;
    integer timeout;
    integer compute_cycles;
    integer element_bytes;
    integer a_tile_stride;
    integer b_tile_stride;
    begin
      element_bytes = dtype == npu_engine_pkg::NPU_DTYPE_INT16 ? 2 : 1;
      a_tile_stride = is_narrow(dtype)
        ? ((k_size + 3) / 4) * 128 : k_size * 128;
      b_tile_stride = is_narrow(dtype)
        ? ((k_size + 3) / 4) * 64 : k_size * 32;
      for (integer index = 0; index < MEM_BYTES; index++)
        l1.mem[index] = 8'd0;
      for (integer row = 0; row < m_size; row++)
        for (integer k = 0; k < k_size; k++) begin
          address = A_BASE + (row / 16) * a_tile_stride +
            (is_narrow(dtype) ? (k / 4) * 128 :
             k * 128) + (row % 16) * 8 +
            (is_narrow(dtype) ? (k % 4) : 0) *
              element_bytes;
          write_value(address, dtype, 16'(a_value(dtype, row, k)));
        end
      for (integer k = 0; k < k_size; k++)
        for (integer col = 0; col < n_size; col++) begin
          address = B_BASE + (col / 16) * b_tile_stride +
            (is_narrow(dtype) ? (k / 4) * 64 :
             k * 32) +
            (is_narrow(dtype) ?
             ((k % 4) * 16 + (col % 16)) : (col % 16) * 2);
          write_value(address, dtype, 16'(b_value(dtype, k, col)));
        end
      if (c_seed != 0) begin
        for (integer row = 0; row < m_size; row++) begin
          for (integer col = 0; col < n_size; col++) begin
            address = C_BASE +
              ((row / 16) * (n_size / 16) + (col / 16)) * 1024 +
              ((col % 16) / 2) * 16 * 8 + (row % 16) * 8 +
              ((col % 2) * 4);
            l1.mem[address] = c_seed[7:0];
            l1.mem[address + 1] = c_seed[15:8];
            l1.mem[address + 2] = c_seed[23:16];
            l1.mem[address + 3] = c_seed[31:24];
          end
        end
      end

      desc = '0;
      opcode = npu_engine_pkg::NPU_MATRIX_DIRECT_GEMM;
      set_byte('h00, 8'h01);
      set_byte('h01, 8'h02);
      desc['h02 * 8 +: 16] = 16'd256;
      set_dword('h08, 64'(A_BASE));
      set_dword('h10, 64'(B_BASE));
      set_dword('h20, 64'(C_BASE));
      set_word('h38, {24'd0, npu_engine_pkg::NPU_DTYPE_INT32,
                      npu_engine_pkg::NPU_DTYPE_INT32, dtype, dtype});
      set_word('h40, m_size);
      set_word('h44, n_size);
      set_word('h48, k_size);
      set_word('h4c, 32'd1);
      set_word(
        'h5c,
        c_seed == 0 ? 32'h0000_0080 : 32'h0000_00c0
      );
      set_word('h60, a_tile_stride);
      set_word('h64, b_tile_stride);
      set_word('h68, 32'd1024);
      if (dtype == npu_engine_pkg::NPU_DTYPE_INT16) begin
        set_byte('h90, 8'd9);
        set_byte('h91, 8'd10);
      end else begin
        set_byte('h90, 8'd7);
        set_byte('h91, 8'd8);
      end
      set_byte('h92, 8'd11);
      #1;
      if (!task_supported || !direct_array_candidate)
        $fatal(1, "%s descriptor was not accepted", label);
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      compute_cycles = 0;
      while (!done_valid && timeout < 200000) begin
        @(posedge clk);
        timeout++;
        if (dut.compute_step)
          compute_cycles++;
      end
      if (!done_valid)
        $fatal(1, "%s timeout", label);
      if (done_status != npu_engine_pkg::NPU_STATUS_SUCCESS)
        $fatal(1, "%s status=%0d fault=%h", label, done_status,
               done_fault_addr);
      if (done_progress != m_size * n_size)
        $fatal(1, "%s progress=%0d", label, done_progress);
      for (integer row = 0; row < m_size; row++)
        for (integer col = 0; col < n_size; col++) begin
          expected = c_seed;
          for (integer k = 0; k < k_size; k++)
            expected += a_value(dtype, row, k) * b_value(dtype, k, col);
          if (expected > 64'sd2147483647)
            expected = 64'sd2147483647;
          else if (expected < -64'sd2147483648)
            expected = -64'sd2147483648;
          address = C_BASE +
            ((row / 16) * (n_size / 16) + (col / 16)) * 1024 +
            ((col % 16) / 2) * 16 * 8 + (row % 16) * 8 +
            ((col % 2) * 4);
          if (read_s32(address) != expected)
            $fatal(1, "%s row=%0d col=%0d got=%0d expected=%0d",
                   label, row, col, read_s32(address), expected);
        end
      $display("DIRECT_ARRAY_PASS %s M=%0d N=%0d K=%0d cycles=%0d compute=%0d pe_time_x1000=%0d pe_space_x1000=1000",
               label, m_size, n_size, k_size, timeout, compute_cycles,
               (compute_cycles * 1000) / timeout);
      @(negedge clk);
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    opcode = npu_engine_pkg::NPU_MATRIX_DIRECT_GEMM;
    command_id = 12'd0;
    desc = '0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;
    run_case(npu_engine_pkg::NPU_DTYPE_INT4, 16, 16, 7, 0,
             "int4_byte_aligned_tail_k");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 16, 16, 5, 0,
             "int8_single_tile_tail_k");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 16, 16, 5, 37,
             "int8_accumulate_c");
    if (!$test$plusargs("skip_max_k"))
      run_case(npu_engine_pkg::NPU_DTYPE_INT8, 16, 16, 1024, 0,
               "int8_single_tile_k1024");
    run_case(npu_engine_pkg::NPU_DTYPE_INT16, 16, 16, 3, 0,
             "int16_single_tile");
    run_case(npu_engine_pkg::NPU_DTYPE_INT16, 16, 16, 5, 0,
             "int16_second_tile_sequence");
    run_case(npu_engine_pkg::NPU_DTYPE_INT8, 16, 16, 8, 0,
             "int8_second_tile_sequence");
    $display("TB_NPU_MATRIX_DIRECT_ARRAY_ENGINE_PASS");
    $finish;
  end
endmodule
