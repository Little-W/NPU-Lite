module tb_npu_math_reference;

  import npu_engine_pkg::*;

  integer checks_q;
  integer errors_q;
  logic clk_q;
  logic reset_n;
  logic req_valid;
  logic req_ready;
  logic rsp_valid;
  logic rsp_ready;
  logic [3:0] operation_q;
  logic [31:0] operand_q;
  logic [31:0] result;
  logic alu_req_valid, alu_req_ready;
  logic [1:0] alu_operation;
  logic [31:0] alu_operand0, alu_operand1;
  logic alu_rsp_valid, alu_rsp_ready;
  logic [31:0] alu_rsp_result;
  logic add_s_ready, add_m_valid, add_m_ready;
  logic [31:0] add_m_result;
  logic mul_s_ready, mul_m_valid, mul_m_ready;
  logic [31:0] mul_m_result;
  logic unused_add_tag, unused_mul_tag;
  wire use_mul = alu_operation == 2'd2;

  npu_complex_math_dispatch u_dut (
    .clk_i(clk_q),
    .reset_n(reset_n),
    .req_valid_i(req_valid),
    .req_ready_o(req_ready),
    .operation_i(operation_q),
    .operand0_i(operand_q),
    .operand1_i(32'd0),
    .rsp_valid_o(rsp_valid),
    .rsp_ready_i(rsp_ready),
    .result_o(result),
    .alu_req_valid_o(alu_req_valid),
    .alu_req_ready_i(alu_req_ready),
    .alu_operation_o(alu_operation),
    .alu_operand0_o(alu_operand0),
    .alu_operand1_o(alu_operand1),
    .alu_rsp_valid_i(alu_rsp_valid),
    .alu_rsp_ready_o(alu_rsp_ready),
    .alu_rsp_result_i(alu_rsp_result)
  );

  assign alu_req_ready = use_mul ? mul_s_ready : add_s_ready;
  assign alu_rsp_valid = add_m_valid || mul_m_valid;
  assign alu_rsp_result = mul_m_valid ? mul_m_result : add_m_result;
  assign add_m_ready = alu_rsp_ready;
  assign mul_m_ready = alu_rsp_ready;

  npu_fp32_add_pipeline #(.TAG_WIDTH(1)) add_pipe (
    .clk_i(clk_q), .reset_n(reset_n), .clear_i(1'b0),
    .s_valid_i(alu_req_valid && !use_mul), .s_ready_o(add_s_ready),
    .s_lhs_i(alu_operand0),
    .s_rhs_i(alu_operation == 2'd1
             ? {~alu_operand1[31], alu_operand1[30:0]} : alu_operand1),
    .s_tag_i(1'b0), .m_valid_o(add_m_valid), .m_ready_i(add_m_ready),
    .m_result_o(add_m_result), .m_tag_o(unused_add_tag)
  );
  npu_fp32_mul_pipeline #(.TAG_WIDTH(1)) mul_pipe (
    .clk_i(clk_q), .reset_n(reset_n), .clear_i(1'b0),
    .s_valid_i(alu_req_valid && use_mul), .s_ready_o(mul_s_ready),
    .s_lhs_i(alu_operand0), .s_rhs_i(alu_operand1), .s_lhs_i32_i(1'b0),
    .s_tag_i(1'b0), .m_valid_o(mul_m_valid), .m_ready_i(mul_m_ready),
    .m_result_o(mul_m_result), .m_tag_o(unused_mul_tag)
  );

  always #5 clk_q = ~clk_q;

  task automatic check_bits(
    input string       operation,
    input logic [3:0]  operation_code,
    input logic [31:0] operand,
    input logic [31:0] expected
  );
    integer timeout;
    begin
      while (!req_ready)
        @(posedge clk_q);
      @(negedge clk_q);
      operation_q = operation_code;
      operand_q = operand;
      req_valid = 1'b1;
      @(negedge clk_q);
      req_valid = 1'b0;
      timeout = 0;
      while (!rsp_valid && timeout < 10000) begin
        @(posedge clk_q);
        timeout = timeout + 1;
      end
      if (!rsp_valid)
        $fatal(1, "math timeout operation=%s operand=%08x",
               operation, operand);
      checks_q = checks_q + 1;
      if (result !== expected) begin
        errors_q = errors_q + 1;
        $display(
          "ERROR %s(%08x): RTL=%08x CModel=%08x",
          operation,
          operand,
          result,
          expected
        );
      end
      @(posedge clk_q);
    end
  endtask

  task automatic check_memory_status(
    input logic [2:0] memory_status,
    input logic [7:0] expected_task_status
  );
    logic [7:0] actual_task_status;
    begin
      actual_task_status = memory_status_to_task(memory_status);
      checks_q = checks_q + 1;
      if (actual_task_status !== expected_task_status) begin
        errors_q = errors_q + 1;
        $display(
          "ERROR memory status %0d: actual=%02x expected=%02x",
          memory_status,
          actual_task_status,
          expected_task_status
        );
      end
    end
  endtask

  initial begin
    clk_q = 1'b0;
    reset_n = 1'b0;
    req_valid = 1'b0;
    rsp_ready = 1'b1;
    operation_q = 4'd0;
    operand_q = 32'd0;
    checks_q = 0;
    errors_q = 0;
    repeat (4) @(posedge clk_q);
    reset_n = 1'b1;

    check_memory_status(3'd0, NPU_STATUS_SUCCESS);
    check_memory_status(3'd1, NPU_STATUS_ADDR_FAULT);
    check_memory_status(3'd2, NPU_STATUS_ADDR_FAULT);
    check_memory_status(3'd3, NPU_STATUS_BUS_SLVERR);
    check_memory_status(3'd4, NPU_STATUS_BUS_DECERR);
    check_memory_status(3'd5, NPU_STATUS_BAD_DESC);

    check_bits("exp", 4'd4, 32'hc188_0000, 32'h0000_0000);
    check_bits("exp", 4'd4, 32'hc180_0000, 32'h33f1_aade);
    check_bits("exp", 4'd4, 32'hbf80_0000, 32'h3ebc_5ab2);
    check_bits("exp", 4'd4, 32'h0000_0000, 32'h3f80_0000);
    check_bits("exp", 4'd4, 32'h3f80_0000, 32'h402d_f854);
    check_bits("exp", 4'd4, 32'h4180_0000, 32'h4b07_975f);
    check_bits("exp", 4'd4, 32'h7f80_0000, 32'h4b07_975f);
    check_bits("exp", 4'd4, 32'hff80_0000, 32'h0000_0000);
    check_bits("exp", 4'd4, 32'h7fc1_2345, 32'h0000_0000);
    check_bits(
      "exp staged", 4'd4, 32'h3e80_0000,
      fp32_exp_approx(32'h3e80_0000)
    );
    check_bits(
      "exp staged", 4'd4, 32'h3f00_0000,
      fp32_exp_approx(32'h3f00_0000)
    );
    check_bits(
      "exp staged", 4'd4, 32'h4000_0000,
      fp32_exp_approx(32'h4000_0000)
    );
    check_bits(
      "exp staged", 4'd4, 32'h4080_0000,
      fp32_exp_approx(32'h4080_0000)
    );
    check_bits(
      "exp staged", 4'd4, 32'h4100_0000,
      fp32_exp_approx(32'h4100_0000)
    );
    check_bits(
      "exp staged", 4'd4, 32'hbe80_0000,
      fp32_exp_approx(32'hbe80_0000)
    );
    check_bits(
      "exp staged", 4'd4, 32'hbf00_0000,
      fp32_exp_approx(32'hbf00_0000)
    );
    check_bits(
      "exp staged", 4'd4, 32'hc000_0000,
      fp32_exp_approx(32'hc000_0000)
    );
    check_bits(
      "exp staged", 4'd4, 32'hc080_0000,
      fp32_exp_approx(32'hc080_0000)
    );
    check_bits(
      "exp staged", 4'd4, 32'hc100_0000,
      fp32_exp_approx(32'hc100_0000)
    );

    check_bits("reciprocal", 4'd10, 32'h0000_0000, 32'h7f7f_ffff);
    check_bits("reciprocal", 4'd10, 32'h8000_0000, 32'hff7f_ffff);
    check_bits("reciprocal", 4'd10, 32'h3f80_0000, 32'h3f80_0000);
    check_bits("reciprocal", 4'd10, 32'hbf80_0000, 32'hbf80_0000);
    check_bits("reciprocal", 4'd10, 32'h4040_0000, 32'h3eaa_aaab);
    check_bits("reciprocal", 4'd10, 32'h0080_0000, 32'h7e80_0000);
    check_bits("reciprocal", 4'd10, 32'h0000_0001, 32'h7f7f_ffff);
    check_bits("reciprocal", 4'd10, 32'h7f7f_ffff, 32'h0020_0000);
    check_bits("reciprocal", 4'd10, 32'h7f80_0000, 32'h0000_0000);
    check_bits("reciprocal", 4'd10, 32'hff80_0000, 32'h8000_0000);
    check_bits("reciprocal", 4'd10, 32'h7fc1_2345, 32'h0000_0000);

    check_bits("sigmoid", 4'd0, 32'hc188_0000, 32'h0000_0000);
    check_bits("sigmoid", 4'd0, 32'hc180_0000, 32'h33f1_aadc);
    check_bits("sigmoid", 4'd0, 32'hbf80_0000, 32'h3e89_b2b1);
    check_bits("sigmoid", 4'd0, 32'h0000_0000, 32'h3f00_0000);
    check_bits("sigmoid", 4'd0, 32'h3f80_0000, 32'h3f3b_26a8);
    check_bits("sigmoid", 4'd0, 32'h4180_0000, 32'h3f7f_fffe);
    check_bits("sigmoid", 4'd0, 32'h7f80_0000, 32'h3f80_0000);
    check_bits("sigmoid", 4'd0, 32'hff80_0000, 32'h0000_0000);
    check_bits("sigmoid", 4'd0, 32'h7fc1_2345, 32'h0000_0000);

    check_bits("tanh", 4'd1, 32'hc188_0000, 32'hbf80_0000);
    check_bits("tanh", 4'd1, 32'hc180_0000, 32'hbf80_0000);
    check_bits("tanh", 4'd1, 32'hbf80_0000, 32'hbf42_f7d5);
    check_bits("tanh", 4'd1, 32'hbdcc_cccd, 32'hbdcc_1ebc);
    check_bits("tanh", 4'd1, 32'h8000_0000, 32'h8000_0000);
    check_bits("tanh", 4'd1, 32'h3dcc_cccd, 32'h3dcc_1ebc);
    check_bits("tanh", 4'd1, 32'h3e80_0000, 32'h3e7a_cbf5);
    check_bits("tanh", 4'd1, 32'h3f80_0000, 32'h3f42_f7d5);
    check_bits("tanh", 4'd1, 32'h7f80_0000, 32'h3f80_0000);
    check_bits("tanh", 4'd1, 32'hff80_0000, 32'hbf80_0000);
    check_bits("tanh", 4'd1, 32'h7fc1_2345, 32'h0000_0000);

    check_bits("gelu", 4'd2, 32'hc188_0000, 32'h0000_0000);
    check_bits("gelu", 4'd2, 32'hc180_0000, 32'h0000_0000);
    check_bits("gelu", 4'd2, 32'hc040_0000, 32'hbb6e_6080);
    check_bits("gelu", 4'd2, 32'hbf80_0000, 32'hbe22_9e90);
    check_bits("gelu", 4'd2, 32'h8000_0000, 32'h8000_0000);
    check_bits("gelu", 4'd2, 32'h3f80_0000, 32'h3f57_585c);
    check_bits("gelu", 4'd2, 32'h4040_0000, 32'h403f_c468);
    check_bits("gelu", 4'd2, 32'h7f80_0000, 32'h7f80_0000);
    check_bits("gelu", 4'd2, 32'hff80_0000, 32'h0000_0000);
    check_bits("gelu", 4'd2, 32'h7fc1_2345, 32'h0000_0000);

    check_bits("silu", 4'd3, 32'hc188_0000, 32'h0000_0000);
    check_bits("silu", 4'd3, 32'hc180_0000, 32'hb5f1_aadc);
    check_bits("silu", 4'd3, 32'hbf80_0000, 32'hbe89_b2b1);
    check_bits("silu", 4'd3, 32'h8000_0000, 32'h8000_0000);
    check_bits("silu", 4'd3, 32'h3f80_0000, 32'h3f3b_26a8);
    check_bits("silu", 4'd3, 32'h4180_0000, 32'h417f_fffe);
    check_bits("silu", 4'd3, 32'h7f80_0000, 32'h7f80_0000);
    check_bits("silu", 4'd3, 32'hff80_0000, 32'h0000_0000);
    check_bits("silu", 4'd3, 32'h7fc1_2345, 32'h0000_0000);

    check_bits("rsqrt", 4'd5, 32'h0000_0000, 32'h7f7f_ffff);
    check_bits("rsqrt", 4'd5, 32'h8000_0000, 32'h7f7f_ffff);
    check_bits("rsqrt", 4'd5, 32'hbf80_0000, 32'h7f7f_ffff);
    check_bits("rsqrt", 4'd5, 32'h3dcc_cccd, 32'h404a_62c3);
    check_bits("rsqrt", 4'd5, 32'h3f80_0000, 32'h3f7f_ffff);
    check_bits("rsqrt", 4'd5, 32'h4000_0000, 32'h3f35_04f3);
    check_bits("rsqrt", 4'd5, 32'h0080_0000, 32'h5eff_ffff);
    check_bits("rsqrt", 4'd5, 32'h0000_0001, 32'h64b5_04f3);
    check_bits("rsqrt", 4'd5, 32'h7f7f_ffff, 32'h1f80_0000);
    check_bits("rsqrt", 4'd5, 32'h7f80_0000, 32'h0000_0000);
    check_bits("rsqrt", 4'd5, 32'hff80_0000, 32'h7f7f_ffff);
    check_bits("rsqrt", 4'd5, 32'h7fc1_2345, 32'h0000_0000);

    if (errors_q != 0)
      $fatal(
        1,
        "math reference FAIL checks=%0d errors=%0d",
        checks_q,
        errors_q
      );
    $display("math reference PASS checks=%0d", checks_q);
    $finish;
  end

endmodule
