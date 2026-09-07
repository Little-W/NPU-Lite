module tb_npu_complex_fp32_add_stream;
  import npu_engine_pkg::*;

  logic clk, reset_n;
  logic task_valid, task_ready, desc_valid;
  logic [19:0] src0_base, src1_base, dst_base, row_stride;
  logic [8:0] length;
  logic [5:0] rows;
  logic done_valid, done_ready;
  logic [7:0] done_status;
  logic [47:0] done_fault_addr;
  logic [63:0] done_progress;
  logic write_intent;
  logic [19:0] write_intent_addr;
  logic req_valid, req_ready, req_write;
  logic [19:0] req_addr;
  logic [63:0] req_wdata;
  logic [7:0] req_wstrb;
  logic rsp_valid, rsp_ready;
  logic [63:0] rsp_rdata;
  logic [2:0] rsp_status;
  logic add0_req_valid, add0_req_ready, add0_rsp_valid, add0_rsp_ready;
  logic add1_req_valid, add1_req_ready, add1_rsp_valid, add1_rsp_ready;
  logic [31:0] add0_req_lhs, add0_req_rhs, add0_rsp_result;
  logic [31:0] add1_req_lhs, add1_req_rhs, add1_rsp_result;
  logic [21:0] add0_req_tag, add0_rsp_tag, add1_req_tag, add1_rsp_tag;
  integer index, row, request_streak, max_request_streak;
  integer request_count, first_request_cycle, last_request_cycle, cycle_count;
  logic [31:0] expected [0:29];

  npu_complex_fp32_add_stream dut (
    .clk_i(clk), .reset_n(reset_n),
    .task_valid_i(task_valid), .task_ready_o(task_ready),
    .desc_valid_i(desc_valid),
    .src0_base_i(src0_base), .src1_base_i(src1_base),
    .dst_base_i(dst_base), .row_stride_i(row_stride),
    .length_i(length), .rows_i(rows),
    .done_valid_o(done_valid), .done_ready_i(done_ready),
    .done_status_o(done_status), .done_fault_addr_o(done_fault_addr),
    .done_progress_o(done_progress),
    .write_intent_o(write_intent),
    .write_intent_addr_o(write_intent_addr),
    .l1_req_valid_o(req_valid), .l1_req_ready_i(req_ready),
    .l1_req_write_o(req_write), .l1_req_addr_o(req_addr),
    .l1_req_wdata_o(req_wdata), .l1_req_wstrb_o(req_wstrb),
    .l1_rsp_valid_i(rsp_valid), .l1_rsp_ready_o(rsp_ready),
    .l1_rsp_rdata_i(rsp_rdata), .l1_rsp_status_i(rsp_status),
    .add0_req_valid_o(add0_req_valid), .add0_req_ready_i(add0_req_ready),
    .add0_req_lhs_o(add0_req_lhs), .add0_req_rhs_o(add0_req_rhs),
    .add0_req_tag_o(add0_req_tag), .add0_rsp_valid_i(add0_rsp_valid),
    .add0_rsp_ready_o(add0_rsp_ready),
    .add0_rsp_result_i(add0_rsp_result), .add0_rsp_tag_i(add0_rsp_tag),
    .add1_req_valid_o(add1_req_valid), .add1_req_ready_i(add1_req_ready),
    .add1_req_lhs_o(add1_req_lhs), .add1_req_rhs_o(add1_req_rhs),
    .add1_req_tag_o(add1_req_tag), .add1_rsp_valid_i(add1_rsp_valid),
    .add1_rsp_ready_o(add1_rsp_ready),
    .add1_rsp_result_i(add1_rsp_result), .add1_rsp_tag_i(add1_rsp_tag)
  );

  npu_fp32_add_pipeline #(.TAG_WIDTH(22)) add_lane0 (
    .clk_i(clk), .reset_n(reset_n), .clear_i(task_valid && task_ready),
    .s_valid_i(add0_req_valid), .s_ready_o(add0_req_ready),
    .s_lhs_i(add0_req_lhs), .s_rhs_i(add0_req_rhs), .s_tag_i(add0_req_tag),
    .m_valid_o(add0_rsp_valid), .m_ready_i(add0_rsp_ready),
    .m_result_o(add0_rsp_result), .m_tag_o(add0_rsp_tag)
  );
  npu_fp32_add_pipeline #(.TAG_WIDTH(22)) add_lane1 (
    .clk_i(clk), .reset_n(reset_n), .clear_i(task_valid && task_ready),
    .s_valid_i(add1_req_valid), .s_ready_o(add1_req_ready),
    .s_lhs_i(add1_req_lhs), .s_rhs_i(add1_req_rhs), .s_tag_i(add1_req_tag),
    .m_valid_o(add1_rsp_valid), .m_ready_i(add1_rsp_ready),
    .m_result_o(add1_rsp_result), .m_tag_o(add1_rsp_tag)
  );

  npu_pipelined_memory_model #(
    .ADDR_W(20), .MEM_BYTES(4096), .QUEUE_DEPTH(16), .RESPONSE_LATENCY(2)
  ) l1 (
    .clk_i(clk), .reset_n(reset_n), .stall_mode_i(1'b0),
    .req_valid_i(req_valid), .req_ready_o(req_ready),
    .req_write_i(req_write), .req_addr_i(req_addr),
    .req_wdata_i(req_wdata), .req_wstrb_i(req_wstrb),
    .rsp_valid_o(rsp_valid), .rsp_ready_i(rsp_ready),
    .rsp_rdata_o(rsp_rdata), .rsp_status_o(rsp_status)
  );

  always #5 clk = ~clk;

  task automatic put32(input integer addr, input logic [31:0] value);
    begin
      l1.mem[addr] = value[7:0];
      l1.mem[addr + 1] = value[15:8];
      l1.mem[addr + 2] = value[23:16];
      l1.mem[addr + 3] = value[31:24];
    end
  endtask

  function automatic logic [31:0] get32(input integer addr);
    return {l1.mem[addr + 3], l1.mem[addr + 2],
            l1.mem[addr + 1], l1.mem[addr]};
  endfunction

  always_ff @(posedge clk) begin
    cycle_count <= cycle_count + 1;
    if (task_valid) begin
      request_streak <= 0;
      max_request_streak <= 0;
      request_count <= 0;
      first_request_cycle <= -1;
      last_request_cycle <= -1;
    end else if (req_valid && req_ready) begin
      request_streak <= request_streak + 1;
      if (request_streak + 1 > max_request_streak)
        max_request_streak <= request_streak + 1;
      request_count <= request_count + 1;
      if (first_request_cycle < 0)
        first_request_cycle <= cycle_count;
      last_request_cycle <= cycle_count;
    end else begin
      request_streak <= 0;
    end
    if (write_intent && (!req_valid || !req_write ||
                         write_intent_addr != req_addr))
      $fatal(1, "write-intent does not match issued write");
    if (add0_rsp_valid != add1_rsp_valid)
      $fatal(1, "FP add lanes lost lockstep");
  end

  initial begin
    logic [31:0] lhs_value, rhs_value;
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    done_ready = 1'b1;
    desc_valid = 1'b1;
    src0_base = 20'h100;
    src1_base = 20'h300;
    dst_base = 20'h500;
    row_stride = 20'd64;
    length = 9'd15;
    rows = 6'd2;
    request_streak = 0;
    max_request_streak = 0;
    request_count = 0;
    first_request_cycle = -1;
    last_request_cycle = -1;
    cycle_count = 0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    for (row = 0; row < 2; row++) begin
      for (index = 0; index < 16; index++) begin
        lhs_value = 32'h3f00_0000 + 32'((row * 16 + index) << 17);
        rhs_value = 32'hbf80_0000 + 32'((row * 16 + index) << 16);
        if (row == 0 && index == 0) begin
          lhs_value = 32'h7f80_0000;
          rhs_value = 32'hff80_0000;
        end
        if (row == 0 && index == 1) begin
          lhs_value = 32'h0000_0001;
          rhs_value = 32'h0000_0001;
        end
        put32('h100 + row * 64 + index * 4, lhs_value);
        put32('h300 + row * 64 + index * 4, rhs_value);
        if (index < 15)
          expected[row * 15 + index] = fp32_add(lhs_value, rhs_value);
      end
    end

    @(negedge clk);
    task_valid = 1'b1;
    @(negedge clk);
    task_valid = 1'b0;
    wait (done_valid);
    if (done_status != NPU_STATUS_SUCCESS || done_fault_addr != 0 ||
        done_progress != 64'd30)
      $fatal(1, "FP32 stream completion mismatch status=%0d fault=%h progress=%0d",
             done_status, done_fault_addr, done_progress);
    for (row = 0; row < 2; row++) begin
      for (index = 0; index < 15; index++) begin
        if (get32('h500 + row * 64 + index * 4) !==
            expected[row * 15 + index])
          $fatal(1, "FP32 stream result row=%0d index=%0d got=%08x expected=%08x",
                 row, index,
                 get32('h500 + row * 64 + index * 4),
                 expected[row * 15 + index]);
      end
      if (get32('h500 + row * 64 + 60) != 0)
        $fatal(1, "odd tail write touched padded lane row=%0d", row);
    end
    if (request_count != 48)
      $fatal(1, "expected 32 reads plus 16 writes, got %0d requests",
             request_count);
    if (max_request_streak < 12)
      $fatal(1, "L1 request stream only reached %0d consecutive cycles",
             max_request_streak);
    $display("tb_npu_complex_fp32_add_stream PASS requests=%0d span=%0d max_streak=%0d",
             request_count, last_request_cycle - first_request_cycle + 1,
             max_request_streak);

    wait (task_ready);
    @(negedge clk);
    desc_valid = 1'b0;
    task_valid = 1'b1;
    @(negedge clk);
    task_valid = 1'b0;
    wait (done_valid);
    if (done_status != NPU_STATUS_BAD_DESC || done_progress != 0)
      $fatal(1, "invalid descriptor was not rejected");
    $finish;
  end

  initial begin
    #200000;
    $fatal(1, "tb_npu_complex_fp32_add_stream timeout");
  end
endmodule
