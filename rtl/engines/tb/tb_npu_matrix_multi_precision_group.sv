`timescale 1ns/1ps

module tb_npu_matrix_multi_precision_group;

  import npu_engine_pkg::*;

  logic clk;
  logic reset_n;
  logic req_valid;
  logic [1:0] dtype;
  logic [63:0] operand_a;
  logic [63:0] operand_b;
  logic rsp_valid;
  logic [1:0] rsp_dtype;
  logic [4:0] rsp_logical_product_count;
  logic [2:0] rsp_result_lane_count;
  logic [63:0] rsp_contribution;
  logic [31:0] rsp_result;

  logic [1:0] adder_dtype;
  logic [63:0] adder_a;
  logic [63:0] adder_b;
  logic [63:0] adder_sum;

  npu_matrix_multi_precision_group dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .req_valid_i(req_valid),
    .dtype_i(dtype),
    .operand_a_i(operand_a),
    .operand_b_i(operand_b),
    .rsp_valid_o(rsp_valid),
    .rsp_dtype_o(rsp_dtype),
    .rsp_logical_product_count_o(rsp_logical_product_count),
    .rsp_result_lane_count_o(rsp_result_lane_count),
    .rsp_contribution_o(rsp_contribution),
    .rsp_result_o(rsp_result)
  );

  npu_matrix_segmented_adder64 u_segmented_adder (
    .dtype_i(adder_dtype),
    .a_i(adder_a),
    .b_i(adder_b),
    .sum_o(adder_sum)
  );

  always #5 clk = ~clk;

  task automatic issue_and_check(
    input logic [1:0] test_dtype,
    input logic [63:0] test_a,
    input logic [63:0] test_b,
    input logic [63:0] expected_contribution,
    input logic [31:0] expected_result,
    input logic [4:0] expected_product_count,
    input logic [2:0] expected_lane_count,
    input string label
  );
    integer timeout;
    begin
      @(negedge clk);
      dtype = test_dtype;
      operand_a = test_a;
      operand_b = test_b;
      req_valid = 1'b1;
      @(negedge clk);
      req_valid = 1'b0;
      timeout = 0;
      while (!rsp_valid && timeout < 20) begin
        @(posedge clk);
        timeout++;
      end
      if (!rsp_valid)
        $fatal(1, "%s response timeout", label);
      if (rsp_dtype != test_dtype)
        $fatal(
          1, "%s dtype=%0d expected=%0d",
          label, rsp_dtype, test_dtype
        );
      if (rsp_logical_product_count != expected_product_count ||
          rsp_result_lane_count != expected_lane_count)
        $fatal(
          1,
          "%s products=%0d lanes=%0d expected=%0d/%0d",
          label,
          rsp_logical_product_count,
          rsp_result_lane_count,
          expected_product_count,
          expected_lane_count
        );
      if (rsp_contribution !== expected_contribution)
        $fatal(
          1, "%s contribution=%h expected=%h",
          label, rsp_contribution, expected_contribution
        );
      if (rsp_result !== expected_result)
        $fatal(
          1, "%s result=%h expected=%h",
          label, rsp_result, expected_result
        );
    end
  endtask

  task automatic check_int16;
    logic [63:0] packed_a;
    logic [63:0] packed_b;
    logic signed [63:0] expected;
    integer a_value;
    integer b_value;
    begin
      for (integer test = 0; test < 24; test++) begin
        a_value = ((test * 7919) % 65536) - 32768;
        b_value = ((test * 3571 + 17) % 65536) - 32768;
        packed_a = 64'd0;
        packed_b = 64'd0;
        packed_a[15:0] = a_value[15:0];
        packed_b[15:0] = b_value[15:0];
        expected = a_value * b_value;
        issue_and_check(
          NPU_DTYPE_INT16,
          packed_a,
          packed_b,
          expected,
          expected[31:0],
          5'd1,
          3'd1,
          "INT16 element reference"
        );
      end
      $display("MULTI_PRECISION INT16 reference PASS");
    end
  endtask

  task automatic check_int8;
    logic [63:0] packed_a;
    logic [63:0] packed_b;
    logic [63:0] expected_contribution;
    logic [31:0] expected_result;
    integer a_value [0:3];
    integer b_value [0:3];
    integer lane_sum [0:1];
    begin
      for (integer test = 0; test < 24; test++) begin
        packed_a = 64'd0;
        packed_b = 64'd0;
        lane_sum[0] = 0;
        lane_sum[1] = 0;
        for (integer lane = 0; lane < 4; lane++) begin
          a_value[lane] =
            ((test * 29 + lane * 47 + 3) % 256) - 128;
          b_value[lane] =
            ((test * 61 + lane * 19 + 11) % 256) - 128;
          packed_a[lane * 8 +: 8] = a_value[lane][7:0];
          packed_b[lane * 8 +: 8] = b_value[lane][7:0];
          lane_sum[lane / 2] += a_value[lane] * b_value[lane];
        end
        expected_contribution = {
          lane_sum[1][31:0],
          lane_sum[0][31:0]
        };
        expected_result = {
          lane_sum[1][15:0],
          lane_sum[0][15:0]
        };
        issue_and_check(
          NPU_DTYPE_INT8,
          packed_a,
          packed_b,
          expected_contribution,
          expected_result,
          5'd4,
          3'd2,
          "INT8 element reference"
        );
      end
      $display("MULTI_PRECISION INT8 reference and lane order PASS");
    end
  endtask

  task automatic check_int4;
    logic [63:0] packed_a;
    logic [63:0] packed_b;
    logic [63:0] expected_contribution;
    logic [31:0] expected_result;
    integer a_value;
    integer b_value;
    integer lane_sum [0:3];
    begin
      for (integer test = 0; test < 24; test++) begin
        packed_a = 64'd0;
        packed_b = 64'd0;
        expected_contribution = 64'd0;
        expected_result = 32'd0;
        for (integer lane = 0; lane < 4; lane++)
          lane_sum[lane] = 0;
        for (integer element = 0; element < 16; element++) begin
          a_value =
            ((test * 5 + element * 3 + 1) % 16) - 8;
          b_value =
            ((test * 7 + element * 5 + 2) % 16) - 8;
          packed_a[element * 4 +: 4] = a_value[3:0];
          packed_b[element * 4 +: 4] = b_value[3:0];
          lane_sum[element / 4] += a_value * b_value;
        end
        for (integer lane = 0; lane < 4; lane++) begin
          expected_contribution[lane * 16 +: 16] =
            lane_sum[lane][15:0];
          expected_result[lane * 8 +: 8] =
            lane_sum[lane][7:0];
        end
        issue_and_check(
          NPU_DTYPE_INT4,
          packed_a,
          packed_b,
          expected_contribution,
          expected_result,
          5'd16,
          3'd4,
          "INT4 element reference"
        );
      end
      $display("MULTI_PRECISION INT4 reference and lane order PASS");
    end
  endtask

  task automatic check_segmented_carry_isolation;
    begin
      adder_dtype = NPU_DTYPE_INT16;
      adder_a = 64'h0000_0000_ffff_ffff;
      adder_b = 64'h0000_0000_0000_0001;
      #1;
      if (adder_sum !== 64'h0000_0001_0000_0000)
        $fatal(1, "INT16 full-width addition failed");

      adder_dtype = NPU_DTYPE_INT8;
      adder_a = {32'h7fff_ffff, 32'hffff_ffff};
      adder_b = {32'h0000_0001, 32'h0000_0001};
      #1;
      if (adder_sum !== {32'h8000_0000, 32'h0000_0000})
        $fatal(1, "INT8 segmented carry crossed a 32-bit lane");

      adder_dtype = NPU_DTYPE_INT4;
      adder_a = {16'h7fff, 16'hffff, 16'h1234, 16'hffff};
      adder_b = {16'h0001, 16'h0002, 16'h0001, 16'h0001};
      #1;
      if (adder_sum !== {16'h8000, 16'h0001, 16'h1235, 16'h0000})
        $fatal(1, "INT4 segmented carry crossed a 16-bit lane");

      $display("MULTI_PRECISION segmented carry isolation PASS");
    end
  endtask

  initial begin
    clk = 1'b0;
    reset_n = 1'b0;
    req_valid = 1'b0;
    dtype = NPU_DTYPE_INT16;
    operand_a = 64'd0;
    operand_b = 64'd0;
    adder_dtype = NPU_DTYPE_INT16;
    adder_a = 64'd0;
    adder_b = 64'd0;
    repeat (4) @(posedge clk);
    reset_n = 1'b1;

    check_int16();
    check_int8();
    check_int4();
    check_segmented_carry_isolation();

    $display("tb_npu_matrix_multi_precision_group PASS");
    $finish;
  end

endmodule
