`timescale 1ns/1ps

module tb_npu_matrix_group_requant_scale_mul;
  logic clk_i = 0;
  logic reset_n = 0;
  logic start_i = 0;
  logic narrow_i;
  logic signed [63:0] value_i;
  logic [30:0] multiplier_i;
  logic ready_o;
  logic result_valid_o;
  logic signed [94:0] result_o;
  logic overflow_o;
  integer cases = 0;

  npu_matrix_group_requant_scale_mul dut (.*);
  always #5 clk_i = ~clk_i;

  task automatic check_product(
    input logic narrow,
    input logic signed [63:0] value,
    input logic [30:0] multiplier
  );
    logic sign;
    logic [63:0] magnitude;
    logic [94:0] product;
    logic signed [94:0] expected_result;
    integer wait_cycles;
    begin
      sign = value[63];
      magnitude = sign ? (~value + 1'b1) : value;
      product = magnitude * multiplier;
      expected_result = sign ? -$signed(product) : $signed(product);
      while (!ready_o) @(posedge clk_i);
      @(negedge clk_i);
      narrow_i = narrow;
      value_i = value;
      multiplier_i = multiplier;
      start_i = 1'b1;
      @(posedge clk_i);
      @(negedge clk_i);
      start_i = 1'b0;
      wait_cycles = 0;
      while (!result_valid_o) begin
        @(posedge clk_i);
        wait_cycles = wait_cycles + 1;
        if (wait_cycles > 28) $fatal(1, "scale multiply timeout");
      end
      /* The current pipelined implementation has one fixed latency for both
       * input widths; narrow_i only validates the signed-32 input contract. */
      if (wait_cycles != 4)
        $fatal(1, "unexpected scale latency %0d narrow=%0d",
               wait_cycles,narrow);
      if (result_o !== expected_result || overflow_o)
        $fatal(1, "scale mismatch narrow=%0d value=%h multiplier=%h got=%h/%b expected=%h",
               narrow,value,multiplier,result_o,overflow_o,expected_result);
      cases = cases + 1;
      @(posedge clk_i);
    end
  endtask

  task automatic check_reject(
    input logic narrow,
    input logic signed [63:0] value,
    input logic [30:0] multiplier
  );
    begin
      while (!ready_o) @(posedge clk_i);
      @(negedge clk_i);
      narrow_i = narrow;
      value_i = value;
      multiplier_i = multiplier;
      start_i = 1'b1;
      @(posedge clk_i);
      @(negedge clk_i);
      start_i = 1'b0;
      if (!result_valid_o || !overflow_o || result_o != 0)
        $fatal(1,"invalid scale contract was accepted");
      cases = cases + 1;
      @(posedge clk_i);
    end
  endtask

  initial begin
    narrow_i = 0;
    value_i = 0;
    multiplier_i = 0;
    repeat (3) @(posedge clk_i);
    reset_n = 1'b1;
    check_product(1, 64'sd0, 31'h4000_0000);
    check_product(1, 64'sd1, 31'h7fff_ff80);
    check_product(1, -64'sd1, 31'h7fff_ff80);
    check_product(1, 64'sd2147483647, 31'h5555_5500);
    check_product(1, -64'sd2147483648, 31'h6aaa_aa80);
    check_product(0, 64'sh0123_4567_89ab_cdef, 31'h5555_5500);
    check_product(0, -64'sh0123_4567_89ab_cdef, 31'h6aaa_aa80);
    check_product(0, 64'sh7fff_ffff_ffff_ffff, 31'h7fff_ff80);
    check_product(0, -64'sh7fff_ffff_ffff_ffff, 31'h4000_0000);
    check_product(0, -64'sh8000_0000_0000_0000, 31'h7fff_ff80);
    for (integer index=0; index<500; index=index+1)
      check_product(1,$signed($urandom),
                    31'h4000_0000|($urandom&31'h3fff_ff80));
    for (integer index=0; index<500; index=index+1)
      check_product(0,$signed({$urandom,$urandom}),
                    31'h4000_0000|($urandom&31'h3fff_ff80));
    check_reject(0,64'sd1,31'h3fff_ff80);
    check_reject(0,64'sd1,31'h4000_0001);
    check_reject(1,64'sh0000_0001_0000_0000,31'h4000_0000);
    $display("TB_NPU_MATRIX_GROUP_REQUANT_SCALE_MUL_PASS cases=%0d",cases);
    $finish;
  end
endmodule
