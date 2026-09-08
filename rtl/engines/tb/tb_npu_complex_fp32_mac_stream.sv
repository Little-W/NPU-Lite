module tb_npu_complex_fp32_mac_stream;
  import npu_engine_pkg::*;

  logic clk, reset_n;
  logic task_valid, task_ready, desc_valid, src0_i32, row_scale_enable;
  logic reduce_rows;
  logic [19:0] src0_base, src1_base, row_scale_base, dst_base;
  logic [19:0] row_stride, src1_row_stride;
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
  logic mul0_req_valid, mul0_req_ready, mul0_req_i32;
  logic mul1_req_valid, mul1_req_ready, mul1_req_i32;
  logic mul0_rsp_valid, mul0_rsp_ready, mul1_rsp_valid, mul1_rsp_ready;
  logic [31:0] mul0_req_lhs, mul0_req_rhs, mul0_rsp_result;
  logic [31:0] mul1_req_lhs, mul1_req_rhs, mul1_rsp_result;
  logic [53:0] mul0_req_tag, mul0_rsp_tag, mul1_req_tag, mul1_rsp_tag;
  logic add0_req_valid, add0_req_ready, add0_rsp_valid, add0_rsp_ready;
  logic add1_req_valid, add1_req_ready, add1_rsp_valid, add1_rsp_ready;
  logic [31:0] add0_req_lhs, add0_req_rhs, add0_rsp_result;
  logic [31:0] add1_req_lhs, add1_req_rhs, add1_rsp_result;
  logic [21:0] add0_req_tag, add0_rsp_tag, add1_req_tag, add1_rsp_tag;
  integer index, row, request_count, cycle_count;
  logic [31:0] expected [0:29];

  function automatic logic [31:0] i32_to_fp32(input logic [31:0] value);
    logic sign;
    logic [31:0] magnitude, remainder, halfway;
    logic [23:0] mantissa;
    logic [24:0] rounded;
    integer msb_index, shift_amount, exponent;
    begin
      sign = value[31];
      magnitude = sign ? (~value + 1'b1) : value;
      if (magnitude == 0)
        return 32'd0;
      msb_index = 0;
      for (integer bit_index = 0; bit_index < 32; bit_index++) begin
        if (magnitude[bit_index])
          msb_index = bit_index;
      end
      exponent = 127 + msb_index;
      if (msb_index <= 23) begin
        mantissa = 24'(magnitude << (23 - msb_index));
        return {sign, 8'(exponent), mantissa[22:0]};
      end
      shift_amount = msb_index - 23;
      mantissa = 24'(magnitude >> shift_amount);
      remainder = magnitude & ((32'd1 << shift_amount) - 1'b1);
      halfway = 32'd1 << (shift_amount - 1);
      rounded = {1'b0, mantissa} +
          {24'd0, remainder > halfway ||
                   (remainder == halfway && mantissa[0])};
      if (rounded[24])
        return {sign, 8'(exponent + 1), rounded[23:1]};
      return {sign, 8'(exponent), rounded[22:0]};
    end
  endfunction

  npu_complex_fp32_mac_stream dut (
    .clk_i(clk), .reset_n(reset_n),
    .task_valid_i(task_valid), .task_ready_o(task_ready),
    .desc_valid_i(desc_valid),
    .src0_base_i(src0_base), .src1_base_i(src1_base),
    .row_scale_base_i(row_scale_base),
    .dst_base_i(dst_base), .row_stride_i(row_stride),
    .src1_row_stride_i(src1_row_stride),
    .length_i(length), .rows_i(rows), .src0_i32_i(src0_i32),
    .row_scale_enable_i(row_scale_enable),
    .reduce_rows_i(reduce_rows),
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
    .mul0_req_valid_o(mul0_req_valid), .mul0_req_ready_i(mul0_req_ready),
    .mul0_req_lhs_o(mul0_req_lhs), .mul0_req_rhs_o(mul0_req_rhs),
    .mul0_req_lhs_i32_o(mul0_req_i32), .mul0_req_tag_o(mul0_req_tag),
    .mul0_rsp_valid_i(mul0_rsp_valid), .mul0_rsp_ready_o(mul0_rsp_ready),
    .mul0_rsp_result_i(mul0_rsp_result), .mul0_rsp_tag_i(mul0_rsp_tag),
    .mul1_req_valid_o(mul1_req_valid), .mul1_req_ready_i(mul1_req_ready),
    .mul1_req_lhs_o(mul1_req_lhs), .mul1_req_rhs_o(mul1_req_rhs),
    .mul1_req_lhs_i32_o(mul1_req_i32), .mul1_req_tag_o(mul1_req_tag),
    .mul1_rsp_valid_i(mul1_rsp_valid), .mul1_rsp_ready_o(mul1_rsp_ready),
    .mul1_rsp_result_i(mul1_rsp_result), .mul1_rsp_tag_i(mul1_rsp_tag),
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

  npu_fp32_mul_pipeline #(.TAG_WIDTH(54)) mul_lane0 (
    .clk_i(clk), .reset_n(reset_n), .clear_i(task_valid && task_ready),
    .s_valid_i(mul0_req_valid), .s_ready_o(mul0_req_ready),
    .s_lhs_i(mul0_req_lhs), .s_rhs_i(mul0_req_rhs),
    .s_lhs_i32_i(mul0_req_i32), .s_tag_i(mul0_req_tag),
    .m_valid_o(mul0_rsp_valid), .m_ready_i(mul0_rsp_ready),
    .m_result_o(mul0_rsp_result), .m_tag_o(mul0_rsp_tag)
  );
  npu_fp32_mul_pipeline #(.TAG_WIDTH(54)) mul_lane1 (
    .clk_i(clk), .reset_n(reset_n), .clear_i(task_valid && task_ready),
    .s_valid_i(mul1_req_valid), .s_ready_o(mul1_req_ready),
    .s_lhs_i(mul1_req_lhs), .s_rhs_i(mul1_req_rhs),
    .s_lhs_i32_i(mul1_req_i32), .s_tag_i(mul1_req_tag),
    .m_valid_o(mul1_rsp_valid), .m_ready_i(mul1_rsp_ready),
    .m_result_o(mul1_rsp_result), .m_tag_o(mul1_rsp_tag)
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

  task automatic run_case(input logic use_i32, input logic use_row_scale);
    logic [31:0] lhs_value, scale_value, row_scale_value;
    logic [31:0] accumulator_value, lhs_fp, product;
    begin
      wait (task_ready);
      src0_i32 = use_i32;
      row_scale_enable = use_row_scale;
      reduce_rows = 1'b0;
      src1_row_stride = use_row_scale ? 20'd0 : 20'd64;
      request_count = 0;
      for (row = 0; row < 2; row++) begin
        row_scale_value = row == 0 ? 32'h3f00_0000 : 32'h4000_0000;
        put32('h700 + row * 16, row_scale_value);
        for (index = 0; index < 16; index++) begin
          if (use_i32)
            lhs_value = 32'(row * 41 + index * 7 - 53);
          else
            lhs_value = 32'h3f00_0000 + 32'((row * 16 + index) << 17);
          scale_value = index[0] ? 32'hbf00_0000 : 32'h3e80_0000;
          accumulator_value = 32'h3f80_0000 + 32'((row + index) << 14);
          lhs_fp = use_i32 ? i32_to_fp32(lhs_value) : lhs_value;
          put32('h100 + row * 64 + index * 4, lhs_value);
          put32('h300 + row * 64 + index * 4, scale_value);
          put32('h500 + row * 64 + index * 4, accumulator_value);
          if (index < 15) begin
            product = fp32_mul(lhs_fp, scale_value);
            if (use_row_scale)
              product = fp32_mul(product, row_scale_value);
            expected[row * 15 + index] = fp32_add(
                product, accumulator_value);
          end
        end
      end
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      wait (done_valid);
      if (done_status != NPU_STATUS_SUCCESS || done_fault_addr != 0 ||
          done_progress != 64'd30)
        $fatal(1, "FP32 MAC completion mismatch mode=%0d status=%0d progress=%0d",
               use_i32, done_status, done_progress);
      for (row = 0; row < 2; row++) begin
        for (index = 0; index < 15; index++) begin
          if (get32('h500 + row * 64 + index * 4) !==
              expected[row * 15 + index])
            $fatal(1, "FP32 MAC result mode=%0d row=%0d index=%0d got=%08x expected=%08x",
                   use_i32, row, index,
                   get32('h500 + row * 64 + index * 4),
                   expected[row * 15 + index]);
        end
      end
      if (request_count != (use_row_scale ? 80 : 64))
        $fatal(1, "FP32 MAC request count mismatch scaled=%0d got=%0d",
               use_row_scale, request_count);
      @(posedge clk);
    end
  endtask

  task automatic run_reduce_case;
    logic [31:0] partial_value, scale_value, accumulator_value;
    begin
      wait (task_ready);
      src0_i32 = 1'b1;
      row_scale_enable = 1'b0;
      reduce_rows = 1'b1;
      src0_base = 20'h100;
      src1_base = 20'h300;
      dst_base = 20'h500;
      row_stride = 20'd24;
      src1_row_stride = 20'd24;
      length = 9'd5;
      rows = 6'd3;
      request_count = 0;
      for (index = 0; index < 5; index++) begin
        accumulator_value = index[0] ? 32'hbf80_0000 : 32'h3f80_0000;
        put32('h500 + index * 4, accumulator_value);
        expected[index] = accumulator_value;
      end
      for (row = 0; row < 3; row++) begin
        scale_value = row == 0 ? 32'h3f00_0000 :
                      row == 1 ? 32'h3f80_0000 : 32'h4000_0000;
        for (index = 0; index < 5; index++) begin
          partial_value = 32'(row * 13 + index * 3 - 11);
          put32('h100 + row * 24 + index * 4, partial_value);
          put32('h300 + row * 24 + index * 4, scale_value);
          expected[index] = fp32_add(
              expected[index], fp32_mul(i32_to_fp32(partial_value),
                                        scale_value));
        end
      end
      @(negedge clk);
      task_valid = 1'b1;
      @(negedge clk);
      task_valid = 1'b0;
      wait (done_valid);
      if (done_status != NPU_STATUS_SUCCESS || done_fault_addr != 0 ||
          done_progress != 64'd15)
        $fatal(1, "FP32 reduce MAC completion mismatch status=%0d progress=%0d",
               done_status, done_progress);
      for (index = 0; index < 5; index++) begin
        if (get32('h500 + index * 4) !== expected[index])
          $fatal(1, "FP32 reduce MAC result index=%0d got=%08x expected=%08x",
                 index, get32('h500 + index * 4), expected[index]);
      end
      if (request_count != 36)
        $fatal(1, "FP32 reduce MAC request count mismatch got=%0d",
               request_count);
      @(posedge clk);
    end
  endtask

  always_ff @(posedge clk) begin
    cycle_count <= cycle_count + 1;
    if (req_valid && req_ready)
      request_count <= request_count + 1;
    if (write_intent && (!req_valid || !req_write ||
                         write_intent_addr != req_addr))
      $fatal(1, "write-intent does not match issued write");
    if (mul0_rsp_valid != mul1_rsp_valid ||
        add0_rsp_valid != add1_rsp_valid)
      $fatal(1, "FP32 MAC arithmetic lanes lost lockstep");
  end

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    task_valid = 1'b0;
    done_ready = 1'b1;
    desc_valid = 1'b1;
    src0_i32 = 1'b0;
    row_scale_enable = 1'b0;
    reduce_rows = 1'b0;
    src0_base = 20'h100;
    src1_base = 20'h300;
    row_scale_base = 20'h700;
    dst_base = 20'h500;
    row_stride = 20'd64;
    src1_row_stride = 20'd64;
    length = 9'd15;
    rows = 6'd2;
    request_count = 0;
    cycle_count = 0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    run_case(1'b0, 1'b0);
    run_case(1'b1, 1'b0);
    run_case(1'b1, 1'b1);
    run_reduce_case();
    $display("tb_npu_complex_fp32_mac_stream PASS cycles=%0d", cycle_count);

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
    #300000;
    $fatal(1, "tb_npu_complex_fp32_mac_stream timeout");
  end
endmodule
