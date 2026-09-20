module tb_npu_complex_online_softmax_pv;
  import npu_engine_pkg::*;

  logic clk, reset_n;
  logic task_valid, task_ready, desc_valid;
  logic [19:0] src0_base, src1_base, dst_base;
  logic [7:0] length, valid_length;
  logic [1:0] stats_mode;
  logic       int16_mode;
  logic [3:0] score_exponent;
  logic [5:0] value_exponent;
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
  integer index;

  npu_complex_online_softmax_pv dut (
    .clk_i(clk), .reset_n(reset_n),
    .task_valid_i(task_valid), .task_ready_o(task_ready),
    .desc_valid_i(desc_valid), .src0_base_i(src0_base),
    .src1_base_i(src1_base), .dst_base_i(dst_base),
    .length_i(length), .valid_length_i(valid_length),
    .stats_mode_i(stats_mode),
    .int16_mode_i(int16_mode), .score_exponent_i(score_exponent),
    .value_exponent_i(value_exponent),
    .done_valid_o(done_valid), .done_ready_i(done_ready),
    .done_status_o(done_status), .done_fault_addr_o(done_fault_addr),
    .done_progress_o(done_progress), .write_intent_o(write_intent),
    .write_intent_addr_o(write_intent_addr),
    .l1_req_valid_o(req_valid), .l1_req_ready_i(req_ready),
    .l1_req_write_o(req_write), .l1_req_addr_o(req_addr),
    .l1_req_wdata_o(req_wdata), .l1_req_wstrb_o(req_wstrb),
    .l1_rsp_valid_i(rsp_valid), .l1_rsp_ready_o(rsp_ready),
    .l1_rsp_rdata_i(rsp_rdata), .l1_rsp_status_i(rsp_status)
  );

  npu_pipelined_memory_model #(
    .ADDR_W(20), .MEM_BYTES(65536), .QUEUE_DEPTH(16), .RESPONSE_LATENCY(2)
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

  task automatic put16(input integer addr, input logic signed [15:0] value);
    begin
      l1.mem[addr] = value[7:0];
      l1.mem[addr + 1] = value[15:8];
    end
  endtask

  function automatic logic [31:0] get32(input integer addr);
    get32 = {l1.mem[addr + 3], l1.mem[addr + 2],
             l1.mem[addr + 1], l1.mem[addr]};
  endfunction

  task automatic launch(input logic [1:0] mode);
    begin
      @(negedge clk);
      stats_mode = mode;
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      wait (done_valid);
      if (done_status != NPU_STATUS_SUCCESS || done_fault_addr != 0)
        $fatal(1, "online status=%0d fault=%h progress=%0d",
               done_status, done_fault_addr, done_progress);
      @(posedge clk);
    end
  endtask

  task automatic reset_online_state;
    begin
      @(negedge clk);
      reset_n = 1'b0;
      repeat (2) @(posedge clk);
      reset_n = 1'b1;
      @(posedge clk);
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    desc_valid = 1'b1;
    done_ready = 1'b1;
    src0_base = 20'h1000;
    src1_base = 20'h2000;
    dst_base = 20'h8000;
    length = 8'd2;
    valid_length = length;
    stats_mode = 2'd0;
    int16_mode = 1'b0;
    score_exponent = 4'd0;
    value_exponent = 6'd0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    put32('h1000, 32'h0000_0000);
    put32('h1004, 32'h3f80_0000); // scores 0 and 1
    for (index = 0; index < 64; index = index + 1) begin
      put32('h2000 + index * 4, 32'h3f80_0000); // V row 0 = 1
      put32('h2100 + index * 4, 32'h4000_0000); // V row 1 = 2
    end

    launch(2'd0);
    if (get32('h8000) != 32'h4f53_5056 || get32('h800c) == 0)
      $fatal(1, "INIT state record was not committed");

    launch(2'd2);
    if (get32('h8010) == 0 || get32('h800c) == 0)
      $fatal(1, "FINAL normalized state is empty");

    // Compact fixed-point path: scores and values are signed INT16 codes
    // with power-of-two scale metadata.  The values rows are 128 bytes apart
    // and the score row uses the 16-byte packed stride.
    reset_online_state();
    int16_mode = 1'b1;
    score_exponent = 4'd0;
    value_exponent = 6'd0;
    src0_base = 20'h3000;
    src1_base = 20'h4000;
    dst_base = 20'h9000;
    put16('h3000, 16'sd0);
    put16('h3002, 16'sd1);
    for (index = 0; index < 64; index = index + 1) begin
      put16('h4000 + index * 2, 16'sd1);
      put16('h4080 + index * 2, 16'sd2);
    end
    launch(2'd0);
    launch(2'd2);
    if (get32('h9010) == 0 || done_progress != 64)
      $fatal(1, "INT16 FINAL normalized state is empty progress=%0d",
             done_progress);

    // A tail chunk may occupy the full packed row while only the first
    // valid_length entries belong to the logical history.  The final entry
    // below is deliberately garbage; it must not affect the state update.
    reset_online_state();
    int16_mode = 1'b1;
    src0_base = 20'h6000;
    src1_base = 20'h7000;
    dst_base = 20'ha000;
    length = 8'd4;
    valid_length = 8'd3;
    put16('h6000, 16'sd0);
    put16('h6002, 16'sd1);
    put16('h6004, 16'sd2);
    put16('h6006, 16'sd999); // invalid tail
    for (index = 0; index < 64; index = index + 1) begin
      put16('h7000 + index * 2, 16'sd1);
      put16('h7080 + index * 2, 16'sd2);
      put16('h7100 + index * 2, 16'sd3);
      put16('h7180 + index * 2, 16'sd999); // invalid tail row
    end
    launch(2'd0);
    launch(2'd2);
    if (get32('ha010) == 0 || done_progress != 64)
      $fatal(1, "INT16 partial FINAL normalized state is empty progress=%0d",
             done_progress);

    $display("tb_npu_complex_online_softmax_pv PASS progress=%0d sum=%h",
             done_progress, get32('h800c));
    $finish;
  end

  initial begin
    #2000000;
    $fatal(1, "tb_npu_complex_online_softmax_pv timeout");
  end
endmodule
