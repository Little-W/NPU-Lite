`timescale 1ns/1ps

module tb_npu_matrix_mqr4_scale_mul;
  logic clk_i = 0;
  logic reset_n = 0;
  logic start_i = 0;
  logic signed [127:0] value_i;
  logic [30:0] multiplier_i;
  logic ready_o;
  logic result_valid_o;
  logic signed [127:0] result_o;
  logic overflow_o;
  integer cases = 0;

  npu_matrix_mqr4_scale_mul dut (.*);
  always #5 clk_i = ~clk_i;

  task automatic check_product(
    input logic signed [127:0] value,
    input logic [30:0] multiplier
  );
    logic sign;
    logic [127:0] magnitude;
    logic [158:0] product;
    logic expected_overflow;
    logic signed [127:0] expected_result;
    integer wait_cycles;
    begin
      sign = value[127];
      magnitude = sign ? (~value + 1'b1) : value;
      product = magnitude * multiplier;
      expected_overflow = sign
        ? product > {31'd0,1'b1,127'd0}
        : product > {32'd0,{127{1'b1}}};
      expected_result = sign ? -$signed(product[127:0])
                             : $signed(product[127:0]);
      while (!ready_o) @(posedge clk_i);
      value_i = value;
      multiplier_i = multiplier;
      start_i = 1'b1;
      @(posedge clk_i);
      start_i = 1'b0;
      wait_cycles = 0;
      while (!result_valid_o) begin
        @(posedge clk_i);
        wait_cycles = wait_cycles + 1;
        if (wait_cycles > 20) $fatal(1, "scale multiply timeout");
      end
      if (wait_cycles != 16)
        $fatal(1, "unexpected radix-4 latency %0d", wait_cycles);
      if (result_o !== expected_result || overflow_o !== expected_overflow)
        $fatal(1, "scale mismatch value=%h multiplier=%h got=%h/%b expected=%h/%b",
               value, multiplier, result_o, overflow_o,
               expected_result, expected_overflow);
      cases = cases + 1;
      @(posedge clk_i);
    end
  endtask

  initial begin
    value_i = 0;
    multiplier_i = 0;
    repeat (3) @(posedge clk_i);
    reset_n = 1'b1;
    check_product(128'sd0, 31'd1);
    check_product(128'sd1, 31'h7fffffff);
    check_product(-128'sd1, 31'h7fffffff);
    check_product(128'sh0000000000000000123456789abcdef0, 31'h55555555);
    check_product(-128'sh0000000000000000123456789abcdef0, 31'h2aaaaaaa);
    check_product(128'sh00000000000000007fffffffffffffff, 31'h7fffffff);
    check_product(128'sh7fffffffffffffffffffffffffffffff, 31'd1);
    check_product(-128'sh7fffffffffffffffffffffffffffffff, 31'd2);
    check_product(128'sh40000000000000000000000000000000, 31'd4);
    check_product(-128'sh40000000000000000000000000000000, 31'd4);
    for (integer index=0; index<100; index=index+1) begin
      check_product($signed({$urandom,$urandom,$urandom,$urandom}) >>> 35,
                    $urandom & 31'h7fffffff);
    end
    $display("TB_NPU_MATRIX_MQR4_SCALE_MUL_PASS cases=%0d", cases);
    $finish;
  end
endmodule
