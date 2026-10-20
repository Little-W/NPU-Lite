module tb_npu_complex_fp32_sum_stream;
  import npu_engine_pkg::*;

  logic clk, reset_n;
  logic task_valid, task_ready, desc_valid;
  logic [19:0] src_base, dst_base, src_stride, dst_stride;
  logic [8:0] length;
  logic [5:0] rows;
  logic [2:0] slice_role;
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
  logic pair_req_valid, pair_req_ready, pair_rsp_valid, pair_rsp_ready;
  logic [31:0] pair_req_lhs, pair_req_rhs, pair_rsp_result;
  logic [4:0] pair_req_tag, pair_rsp_tag;
  logic accum_req_valid, accum_req_ready, accum_rsp_valid, accum_rsp_ready;
  logic [31:0] accum_req_lhs, accum_req_rhs, accum_rsp_result;
  logic [2:0] accum_req_tag, accum_rsp_tag;
  integer cycle_count, read_count, read_streak, max_read_streak;

  npu_complex_fp32_sum_stream dut (
    .clk_i(clk), .reset_n(reset_n), .clear_i(1'b0),
    .task_valid_i(task_valid), .task_ready_o(task_ready),
    .desc_valid_i(desc_valid),
    .src_base_i(src_base), .dst_base_i(dst_base),
    .src_row_stride_i(src_stride), .dst_row_stride_i(dst_stride),
    .length_i(length), .rows_i(rows), .slice_role_i(slice_role),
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
    .pair_add_req_valid_o(pair_req_valid),
    .pair_add_req_ready_i(pair_req_ready),
    .pair_add_req_lhs_o(pair_req_lhs), .pair_add_req_rhs_o(pair_req_rhs),
    .pair_add_req_tag_o(pair_req_tag), .pair_add_rsp_valid_i(pair_rsp_valid),
    .pair_add_rsp_ready_o(pair_rsp_ready),
    .pair_add_rsp_result_i(pair_rsp_result), .pair_add_rsp_tag_i(pair_rsp_tag),
    .accum_add_req_valid_o(accum_req_valid),
    .accum_add_req_ready_i(accum_req_ready),
    .accum_add_req_lhs_o(accum_req_lhs), .accum_add_req_rhs_o(accum_req_rhs),
    .accum_add_req_tag_o(accum_req_tag),
    .accum_add_rsp_valid_i(accum_rsp_valid),
    .accum_add_rsp_ready_o(accum_rsp_ready),
    .accum_add_rsp_result_i(accum_rsp_result),
    .accum_add_rsp_tag_i(accum_rsp_tag)
  );

  npu_fp32_add_pipeline #(.TAG_WIDTH(5)) pair_add (
    .clk_i(clk), .reset_n(reset_n), .clear_i(task_valid && task_ready),
    .s_valid_i(pair_req_valid), .s_ready_o(pair_req_ready),
    .s_lhs_i(pair_req_lhs), .s_rhs_i(pair_req_rhs), .s_tag_i(pair_req_tag),
    .m_valid_o(pair_rsp_valid), .m_ready_i(pair_rsp_ready),
    .m_result_o(pair_rsp_result), .m_tag_o(pair_rsp_tag)
  );
  npu_fp32_add_pipeline #(.TAG_WIDTH(3)) accum_add (
    .clk_i(clk), .reset_n(reset_n), .clear_i(task_valid && task_ready),
    .s_valid_i(accum_req_valid), .s_ready_o(accum_req_ready),
    .s_lhs_i(accum_req_lhs), .s_rhs_i(accum_req_rhs), .s_tag_i(accum_req_tag),
    .m_valid_o(accum_rsp_valid), .m_ready_i(accum_rsp_ready),
    .m_result_o(accum_rsp_result), .m_tag_o(accum_rsp_tag)
  );

  npu_pipelined_memory_model #(
    .ADDR_W(20), .MEM_BYTES(8192), .QUEUE_DEPTH(16), .RESPONSE_LATENCY(2)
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

  task automatic run_task(
    input logic [19:0] source,
    input logic [19:0] destination,
    input logic [8:0] element_count,
    input logic [2:0] role,
    input logic [63:0] expected_progress
  );
    begin
      wait (task_ready);
      @(negedge clk);
      src_base = source;
      dst_base = destination;
      length = element_count;
      src_stride = {9'd0,
                    element_count[8:1] + {7'd0, element_count[0]},
                    3'b000};
      slice_role = role;
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      wait (done_valid);
      if (done_status != NPU_STATUS_SUCCESS || done_fault_addr != 0 ||
          done_progress != expected_progress)
        $fatal(1, "FP32 SUM completion mismatch role=%0d status=%0d fault=%h progress=%0d",
               role, done_status, done_fault_addr, done_progress);
      @(posedge clk);
    end
  endtask

  always_ff @(posedge clk) begin
    cycle_count <= cycle_count + 1;
    if (task_valid) begin
      read_count <= 0;
      read_streak <= 0;
      max_read_streak <= 0;
    end else if (req_valid && req_ready && !req_write) begin
      read_count <= read_count + 1;
      read_streak <= read_streak + 1;
      if (read_streak + 1 > max_read_streak)
        max_read_streak <= read_streak + 1;
    end else begin
      read_streak <= 0;
    end
    if (write_intent && (!req_valid || !req_write ||
                         write_intent_addr != req_addr))
      $fatal(1, "write-intent does not match issued write");
  end

  initial begin
    integer index;
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    done_ready = 1'b1;
    desc_valid = 1'b1;
    src_base = 20'h100;
    dst_base = 20'h700;
    src_stride = 20'd1024;
    dst_stride = 20'd8;
    length = 9'd256;
    rows = 6'd1;
    slice_role = 3'd0;
    cycle_count = 0;
    read_count = 0;
    read_streak = 0;
    max_read_streak = 0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    for (index = 0; index < 512; index++)
      put32('h100 + index * 4, 32'h3f80_0000);
    put32('h700, 32'd0);
    put32('h708, 32'd0);
    put32('h710, 32'd0);
    put32('h500, 32'h3f80_0000);
    put32('h504, 32'h4000_0000);
    put32('h508, 32'h4040_0000);
    put32('h50c, 32'h447a_0000);

    run_task(20'h100, 20'h700, 9'd256, 3'd0, 64'd1);
    if (get32('h700) != 32'h4380_0000)
      $fatal(1, "single FP32 SUM got=%08x expected=43800000", get32('h700));
    if (read_count != 128 || max_read_streak != 128)
      $fatal(1, "FP32 SUM read stream count=%0d streak=%0d", read_count,
             max_read_streak);

    run_task(20'h500, 20'h710, 9'd3, 3'd0, 64'd1);
    if (get32('h710) != 32'h40c0_0000)
      $fatal(1, "odd FP32 SUM consumed padding got=%08x expected=40c00000",
             get32('h710));

    run_task(20'h100, 20'h708, 9'd128, 3'd1, 64'd0);
    if (get32('h708) != 0)
      $fatal(1, "partial slice unexpectedly wrote output");
    run_task(20'h300, 20'h708, 9'd128, 3'd2, 64'd1);
    if (get32('h708) != 32'h4380_0000)
      $fatal(1, "sliced FP32 SUM got=%08x expected=43800000", get32('h708));

    wait (task_ready);
    @(negedge clk);
    src_base = 20'h100;
    dst_base = 20'h718;
    length = 9'd16;
    slice_role = 3'd2;
    task_valid = 1'b1;
    @(negedge clk);
    task_valid = 1'b0;
    wait (done_valid);
    if (done_status != NPU_STATUS_BAD_DESC || done_progress != 0)
      $fatal(1, "orphan FINAL slice was not rejected");

    $display("tb_npu_complex_fp32_sum_stream PASS full_read_streak=128");
    $finish;
  end

  initial begin
    #300000;
    $fatal(1, "tb_npu_complex_fp32_sum_stream timeout");
  end
endmodule
