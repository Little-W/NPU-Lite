`timescale 1ns/1ps

module tb_npu_matrix_outer_pipeline;

  import npu_engine_pkg::*;

  localparam integer MEM_BYTES = 131072;

  logic clk;
  logic reset_n;
  logic task_valid;
  logic task_ready;
  logic [7:0] opcode;
  logic [11:0] command_id;
  logic [2047:0] desc;
  logic done_valid;
  logic done_ready;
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
  logic stall_mode;
  logic measure_active;
  longint unsigned cycle_count;
  longint unsigned operand_request_count;
  longint unsigned first_operand_request_cycle;
  longint unsigned last_operand_request_cycle;
  longint unsigned mac_update_count;
  longint unsigned first_mac_cycle;
  longint unsigned last_mac_cycle;

  npu_matrix_outer_engine dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .task_valid_i(task_valid),
    .task_ready_o(task_ready),
    .opcode_i(opcode),
    .command_id_i(command_id),
    .desc_i(desc),
    .done_valid_o(done_valid),
    .done_ready_i(done_ready),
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
    .l1_rsp_status_i(l1_rsp_status)
  );

  npu_pipelined_memory_model #(
    .MEM_BYTES(MEM_BYTES),
    .QUEUE_DEPTH(16),
    .RESPONSE_LATENCY(2)
  ) l1 (
    .clk_i(clk),
    .reset_n(reset_n),
    .stall_mode_i(stall_mode),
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

  always #5 clk = ~clk;

  always_ff @(posedge clk or negedge reset_n) begin
    if (!reset_n) begin
      cycle_count <= 0;
      operand_request_count <= 0;
      first_operand_request_cycle <= 0;
      last_operand_request_cycle <= 0;
      mac_update_count <= 0;
      first_mac_cycle <= 0;
      last_mac_cycle <= 0;
    end else begin
      cycle_count <= cycle_count + 1;
      if (!measure_active) begin
        operand_request_count <= 0;
        first_operand_request_cycle <= 0;
        last_operand_request_cycle <= 0;
        mac_update_count <= 0;
        first_mac_cycle <= 0;
        last_mac_cycle <= 0;
      end else begin
        if (
          l1_req_valid &&
          l1_req_ready &&
          !l1_req_write
        ) begin
          if (operand_request_count == 0)
            first_operand_request_cycle <= cycle_count;
          last_operand_request_cycle <= cycle_count;
          operand_request_count <= operand_request_count + 1;
        end
        if (dut.mac_valid_q) begin
          if (mac_update_count == 0)
            first_mac_cycle <= cycle_count;
          last_mac_cycle <= cycle_count;
          mac_update_count <= mac_update_count + 1;
        end
      end
    end
  end

  task automatic put8(
    input integer byte_offset,
    input logic [7:0] value
  );
    desc[byte_offset * 8 +: 8] = value;
  endtask

  task automatic put32(
    input integer byte_offset,
    input logic [31:0] value
  );
    desc[byte_offset * 8 +: 32] = value;
  endtask

  task automatic put64(
    input integer byte_offset,
    input logic [63:0] value
  );
    desc[byte_offset * 8 +: 64] = value;
  endtask

  function automatic integer a_pattern(input integer k);
    return ((k * 5) % 15) - 7;
  endfunction

  function automatic integer b_pattern(
    input integer k,
    input integer col
  );
    return ((k * 7 + col * 3) % 13) - 6;
  endfunction

  function automatic integer nearest_even_shift(
    input longint signed value,
    input integer shift
  );
    longint unsigned magnitude;
    longint unsigned quotient;
    longint unsigned remainder;
    longint unsigned halfway;
    longint signed result;
    begin
      magnitude = value < 0 ? -value : value;
      quotient = magnitude >> shift;
      if (shift == 0) begin
        remainder = 0;
        halfway = 0;
      end else begin
        remainder = magnitude & ((64'd1 << shift) - 1);
        halfway = 64'd1 << (shift - 1);
        if (
          remainder > halfway ||
          (remainder == halfway && quotient[0])
        )
          quotient = quotient + 1;
      end
      result = value < 0 ? -$signed(quotient) : $signed(quotient);
      if (result < -128)
        return -128;
      if (result > 127)
        return 127;
      return result;
    end
  endfunction

  task automatic load_inputs(
    input integer a_base,
    input integer b_base,
    input integer k
  );
    integer address;
    begin
      for (int kk = 0; kk < k; kk++)
        l1.mem[a_base + kk] = a_pattern(kk);
      for (int kk = 0; kk < k; kk++) begin
        for (int lane = 0; lane < 8; lane++) begin
          address =
            b_base +
            ((kk / 16) * 128) +
            ((kk % 16) * 8) +
            lane;
          l1.mem[address] = b_pattern(kk, lane);
        end
      end
    end
  endtask

  task automatic build_desc(
    input integer a_base,
    input integer b_base,
    input integer c_base,
    input integer k,
    input integer shift
  );
    begin
      desc = '0;
      opcode = NPU_MATRIX_GEMM;
      put64('h08, a_base);
      put64('h10, b_base);
      put64('h20, c_base);
      put32('h40, 1);
      put32('h44, 8);
      put32('h48, k);
      put32('h60, k);
      put32('h68, 8);
      put8('hb1, shift);
    end
  endtask

  task automatic submit(
    input logic [7:0] expected_status,
    input logic [47:0] expected_fault,
    output longint unsigned elapsed_cycles
  );
    longint unsigned start_cycle;
    integer timeout;
    begin
      while (!task_ready)
        @(posedge clk);
      @(negedge clk);
      task_valid = 1'b1;
      start_cycle = cycle_count;
      @(negedge clk);
      task_valid = 1'b0;
      timeout = 0;
      while (!done_valid && timeout < 20000) begin
        @(posedge clk);
        timeout++;
      end
      if (!done_valid)
        $fatal(1, "pipeline test timeout");
      elapsed_cycles = cycle_count - start_cycle;
      if (done_status != expected_status)
        $fatal(
          1, "status=%02x expected=%02x fault=%012x",
          done_status, expected_status, done_fault_addr
        );
      if (
        expected_status != NPU_STATUS_SUCCESS &&
        done_fault_addr != expected_fault
      )
        $fatal(
          1, "fault=%012x expected=%012x",
          done_fault_addr, expected_fault
        );
      @(posedge clk);
    end
  endtask

  task automatic check_output(
    input integer c_base,
    input integer k,
    input integer shift
  );
    longint signed accumulator;
    integer expected;
    begin
      for (int col = 0; col < 8; col++) begin
        accumulator = 0;
        for (int kk = 0; kk < k; kk++)
          accumulator += a_pattern(kk) * b_pattern(kk, col);
        expected = nearest_even_shift(accumulator, shift);
        if ($signed(l1.mem[c_base + col]) != expected)
          $fatal(
            1,
            "col=%0d got=%0d expected=%0d",
            col, $signed(l1.mem[c_base + col]), expected
          );
      end
    end
  endtask

  task automatic run_no_stall_throughput;
    longint unsigned elapsed;
    longint unsigned request_span;
    longint unsigned mac_span;
    begin
      stall_mode = 1'b0;
      load_inputs('h0100, 'h1000, 64);
      build_desc('h0100, 'h1000, 'h8000, 64, 5);
      @(negedge clk);
      measure_active = 1'b1;
      submit(NPU_STATUS_SUCCESS, 48'd0, elapsed);
      check_output('h8000, 64, 5);
      request_span =
        last_operand_request_cycle -
        first_operand_request_cycle + 1;
      mac_span = last_mac_cycle - first_mac_cycle + 1;
      if (operand_request_count != 128)
        $fatal(
          1, "operand requests=%0d expected=128",
          operand_request_count
        );
      if (request_span != 128)
        $fatal(
          1, "request span=%0d expected=128",
          request_span
        );
      if (mac_update_count != 64)
        $fatal(
          1, "MAC updates=%0d expected=64",
          mac_update_count
        );
      if (mac_span != 127)
        $fatal(1, "MAC span=%0d expected=127", mac_span);
      $display(
        "PIPELINE_NO_STALL PASS cycles=%0d requests=%0d request_span=%0d mac_updates=%0d mac_span=%0d",
        elapsed, operand_request_count, request_span,
        mac_update_count, mac_span
      );
      @(negedge clk);
      measure_active = 1'b0;
    end
  endtask

  task automatic run_backpressure;
    longint unsigned elapsed;
    begin
      stall_mode = 1'b1;
      load_inputs('h0200, 'h2000, 17);
      build_desc('h0200, 'h2000, 'h8100, 17, 2);
      submit(NPU_STATUS_SUCCESS, 48'd0, elapsed);
      check_output('h8100, 17, 2);
      $display(
        "PIPELINE_BACKPRESSURE PASS cycles=%0d",
        elapsed
      );
      stall_mode = 1'b0;
    end
  endtask

  task automatic run_error_drain;
    longint unsigned elapsed;
    begin
      for (int kk = 0; kk < 17; kk++)
        l1.mem['h0300 + kk] = a_pattern(kk);
      for (int address = 'h1ff80; address < MEM_BYTES; address++)
        l1.mem[address] = address[7:0];
      build_desc('h0300, 'h1ff80, 'h8200, 17, 2);
      submit(
        NPU_STATUS_ADDR_FAULT,
        48'h0000_0002_0000,
        elapsed
      );
      $display(
        "PIPELINE_ERROR_DRAIN PASS cycles=%0d fault=%012x",
        elapsed, done_fault_addr
      );
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    done_ready = 1'b1;
    opcode = NPU_MATRIX_GEMM;
    command_id = 12'h234;
    desc = '0;
    stall_mode = 1'b0;
    measure_active = 1'b0;
    for (int address = 0; address < MEM_BYTES; address++)
      l1.mem[address] = 8'd0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    run_no_stall_throughput();
    run_backpressure();
    run_error_drain();

    $display("tb_npu_matrix_outer_pipeline PASS");
    $finish;
  end

endmodule
