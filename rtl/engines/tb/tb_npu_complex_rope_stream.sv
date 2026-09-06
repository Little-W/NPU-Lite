module tb_npu_complex_rope_stream;
  import npu_engine_pkg::*;

  logic clk, reset_n;
  logic task_valid, task_ready;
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
  integer index;
  integer request_streak, max_request_streak;
  integer compute_streak, max_compute_streak;

  npu_complex_rope_stream dut (
    .clk_i(clk), .reset_n(reset_n),
    .task_valid_i(task_valid), .task_ready_o(task_ready),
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
    .l1_rsp_rdata_i(rsp_rdata), .l1_rsp_status_i(rsp_status)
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

  task automatic put16(input integer addr, input logic signed [15:0] value);
    begin
      l1.mem[addr] = value[7:0];
      l1.mem[addr + 1] = value[15:8];
    end
  endtask

  always_ff @(posedge clk) begin
    if (task_valid) begin
      request_streak <= 0;
      max_request_streak <= 0;
      compute_streak <= 0;
      max_compute_streak <= 0;
    end else begin
      if (write_intent && (!req_valid || !req_write ||
                           write_intent_addr != req_addr))
        $fatal(1, "write-intent does not match the issued write");
      if (req_valid && req_ready) begin
        request_streak <= request_streak + 1;
        if (request_streak + 1 > max_request_streak)
          max_request_streak <= request_streak + 1;
      end else
        request_streak <= 0;
      if (dut.rope_input_fire) begin
        compute_streak <= compute_streak + 1;
        if (compute_streak + 1 > max_compute_streak)
          max_compute_streak <= compute_streak + 1;
      end else
        compute_streak <= 0;
    end
  end

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    done_ready = 1'b1;
    src0_base = '0;
    src1_base = '0;
    dst_base = '0;
    row_stride = '0;
    length = '0;
    rows = '0;
    request_streak = 0;
    max_request_streak = 0;
    compute_streak = 0;
    max_compute_streak = 0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;
    @(posedge clk);
    if (!task_ready)
      $fatal(1, "stream did not become ready after reset");

    /* Two 16-element rows: eight x0/x1 pairs per row. */
    for (index = 0; index < 32; index++) begin
      put16('h100 + index * 2, 16'(index * 31 - 400));
      put16('h200 + index * 2,
            (index % 16) < 8 ? 16'sh7fff : 16'sd0);
    end

    src0_base = 20'h100;
    src1_base = 20'h200;
    dst_base = 20'h300;
    row_stride = 20'd32;
    length = 9'd16;
    rows = 6'd2;

    @(negedge clk);
    task_valid = 1'b1;
    @(negedge clk);
    task_valid = 1'b0;
    wait (done_valid);
    if (done_status != NPU_STATUS_SUCCESS || done_fault_addr != 0 ||
        done_progress != 64'd32)
      $fatal(1, "stream completion mismatch status=%0d fault=%h progress=%0d",
             done_status, done_fault_addr, done_progress);
    for (index = 0; index < 32; index++) begin
      if ($signed({l1.mem['h301 + index * 2],
                   l1.mem['h300 + index * 2]}) !=
          $signed(16'(index * 31 - 400)))
        $fatal(1, "stream result %0d mismatch", index);
    end
    if (max_request_streak < 4)
      $fatal(1, "L1 request stream only reached %0d consecutive cycles",
             max_request_streak);
    if (max_compute_streak < 4)
      $fatal(1, "RoPE compute only reached %0d consecutive cycles",
             max_compute_streak);
    $display("tb_npu_complex_rope_stream PASS requests=%0d compute=%0d",
             max_request_streak, max_compute_streak);
    $finish;
  end

  initial begin
    #100000;
    $fatal(1, "tb_npu_complex_rope_stream timeout");
  end
endmodule
