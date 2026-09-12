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
  logic [7:0] bank_start;
  logic signed [127:0] bank_value [0:7];
  logic [30:0] bank_multiplier [0:7];
  logic [7:0] bank_ready, bank_valid, bank_overflow;
  logic signed [127:0] bank_result [0:7];
  integer cases = 0;

  npu_matrix_mqr4_scale_mul dut (.*);
  generate
    for (genvar lane=0; lane<8; lane++) begin : g_bank
      npu_matrix_mqr4_scale_mul lane_dut (
        .clk_i(clk_i), .reset_n(reset_n), .start_i(bank_start[lane]),
        .value_i(bank_value[lane]),
        .multiplier_i(bank_multiplier[lane]),
        .ready_o(bank_ready[lane]), .result_valid_o(bank_valid[lane]),
        .result_o(bank_result[lane]), .overflow_o(bank_overflow[lane])
      );
    end
  endgenerate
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
      if (wait_cycles != 12)
        $fatal(1, "unexpected M24 radix-4 latency %0d", wait_cycles);
      if (result_o !== expected_result || overflow_o !== expected_overflow)
        $fatal(1, "scale mismatch value=%h multiplier=%h got=%h/%b expected=%h/%b",
               value, multiplier, result_o, overflow_o,
               expected_result, expected_overflow);
      cases = cases + 1;
      @(posedge clk_i);
    end
  endtask

  task automatic check_rejected_multiplier(input logic [30:0] multiplier);
    begin
      while (!ready_o) @(posedge clk_i);
      @(negedge clk_i);
      value_i = 128'sd7;
      multiplier_i = multiplier;
      start_i = 1'b1;
      @(posedge clk_i);
      @(negedge clk_i);
      start_i = 1'b0;
      if (!result_valid_o || !overflow_o || result_o !== 128'sd0)
        $fatal(1, "invalid M24 contract was not rejected multiplier=%h",
               multiplier);
      cases = cases + 1;
      @(posedge clk_i);
    end
  endtask

  task automatic check_parallel_batch(input integer active_lanes);
    logic sign;
    logic [127:0] magnitude;
    logic [158:0] product;
    logic expected_overflow [0:7];
    logic signed [127:0] expected_result [0:7];
    integer wait_cycles;
    begin
      while ((bank_ready & ((1 << active_lanes)-1)) !=
             ((1 << active_lanes)-1)) @(posedge clk_i);
      @(negedge clk_i);
      bank_start = '0;
      for (integer lane=0; lane<active_lanes; lane++) begin
        bank_value[lane] = $signed({$urandom,$urandom,$urandom,$urandom}) >>>
                           ($urandom % 48);
        bank_multiplier[lane] = 31'h4000_0000 |
                                (($urandom & 31'h007f_ffff) << 7);
        sign = bank_value[lane][127];
        magnitude = sign ? (~bank_value[lane]+1'b1) : bank_value[lane];
        product = magnitude * bank_multiplier[lane];
        expected_overflow[lane] = sign
          ? product > {31'd0,1'b1,127'd0}
          : product > {32'd0,{127{1'b1}}};
        expected_result[lane] = sign ? -$signed(product[127:0])
                                     : $signed(product[127:0]);
        bank_start[lane] = 1'b1;
      end
      @(posedge clk_i);
      @(negedge clk_i);
      bank_start = '0;
      wait_cycles = 0;
      while ((bank_valid & ((1 << active_lanes)-1)) !=
             ((1 << active_lanes)-1)) begin
        @(posedge clk_i);
        wait_cycles++;
        if (wait_cycles > 20) $fatal(1,"parallel scale batch timeout");
      end
      if (wait_cycles != 13)
        $fatal(1,"parallel scale batch latency=%0d lanes=%0d",
               wait_cycles,active_lanes);
      for (integer lane=0; lane<active_lanes; lane++) begin
        if (bank_result[lane] !== expected_result[lane] ||
            bank_overflow[lane] !== expected_overflow[lane])
          $fatal(1,"parallel lane=%0d mismatch",lane);
        cases++;
      end
      @(posedge clk_i);
    end
  endtask

  initial begin
    value_i = 0;
    multiplier_i = 0;
    bank_start = '0;
    for (integer lane=0; lane<8; lane++) begin
      bank_value[lane] = '0;
      bank_multiplier[lane] = '0;
    end
    repeat (3) @(posedge clk_i);
    reset_n = 1'b1;
    check_product(128'sd0, 31'h40000000);
    check_product(128'sd1, 31'h7fffff80);
    check_product(-128'sd1, 31'h7fffff80);
    check_product(128'sh0000000000000000123456789abcdef0, 31'h55555500);
    check_product(-128'sh0000000000000000123456789abcdef0, 31'h6aaaaa80);
    check_product(128'sh00000000000000007fffffffffffffff, 31'h7fffff80);
    check_product(128'sh7fffffffffffffffffffffffffffffff, 31'h40000000);
    check_product(-128'sh7fffffffffffffffffffffffffffffff, 31'h40000000);
    check_product(128'sh40000000000000000000000000000000, 31'h40000000);
    check_product(-128'sh40000000000000000000000000000000, 31'h40000000);
    check_rejected_multiplier(31'h3fffff80);
    check_rejected_multiplier(31'h40000001);
    for (integer index=0; index<100; index=index+1) begin
      check_product($signed({$urandom,$urandom,$urandom,$urandom}) >>> 35,
                    31'h4000_0000 |
                    (($urandom & 31'h007f_ffff) << 7));
    end
    /* Exercise every tail width and eight simultaneous random streams. */
    for (integer lanes=1; lanes<=8; lanes++)
      check_parallel_batch(lanes);
    for (integer index=0; index<100; index++)
      check_parallel_batch(8);
    $display("TB_NPU_MATRIX_MQR4_SCALE_MUL_PASS cases=%0d", cases);
    $finish;
  end
endmodule
