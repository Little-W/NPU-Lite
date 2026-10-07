`timescale 1ns/1ps

module tb_npu_matrix_outer_pe_w4a8_seed;
  import npu_engine_pkg::*;

  logic clk = 1'b0;
  logic reset_n = 1'b0;
  logic accum_clear = 1'b0;
  logic accum_load = 1'b0;
  logic output_shift = 1'b0;
  logic step_valid = 1'b0;
  logic [5:0] context_id = 6'd0;
  logic signed [47:0] seed_in = 48'sd0;
  logic signed [47:0] shift_in = 48'sd0;
  logic [63:0] operand_a = 64'h0101_0101_0101_0101;
  logic [63:0] operand_b = 64'h1111_1111_1111_1111;
  logic [1:0] dtype = NPU_DTYPE_INT8;
  logic signed [47:0] result0;
  logic signed [47:0] result1;
  logic signed [47:0] result2;
  logic signed [47:0] result3;
  logic signed [23:0] unused_int8_result;
  logic signed [47:0] unused_int16_result;
  logic pipeline_pending;
  integer cycle;
  integer context_bank;

  npu_matrix_outer_pe #(
    .PIPELINED_PRODUCT(1'b1),
    .W4A8_ONLY(1'b1),
    .ACCUM_CONTEXTS(64)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .accum_clear_i(accum_clear),
    .accum_load_i(accum_load),
    .accum_control_context_i(context_id),
    .accum_read_context_i(6'd0),
    .accum_read_alt_context_i(6'd16),
    .accum_read_third_context_i(6'd32),
    .accum_read_fourth_context_i(6'd48),
    .accum_load_value_i(seed_in),
    .output_shift_i(output_shift),
    .output_shift_value_i(shift_in),
    .step_valid_i(step_valid),
    .dtype_i(dtype),
    .w4a8_i(1'b0),
    .w6a8_i(1'b0),
    .operand_a_i(operand_a),
    .operand_b_i(operand_b),
    .accum_o(result0),
    .accum_alt_o(result1),
    .accum_third_o(result2),
    .accum_fourth_o(result3),
    .int8_accum_o(unused_int8_result),
    .int16_accum_o(unused_int16_result),
    .pipeline_pending_o(pipeline_pending)
  );

  always #5 clk = ~clk;

  task automatic tick(input integer count);
    repeat (count) @(posedge clk);
    #1;
  endtask

  initial begin
    tick(2);
    reset_n = 1'b1;
    tick(2);

    accum_clear = 1'b1;
    tick(1);
    accum_clear = 1'b0;
    tick(1);

    // The Direct Array supplies INT32 C values sign-extended to this port.
    // Verify negative and near-positive-limit seeds survive the 32-bit store.
    seed_in = -48'sd1_234_567;
    accum_load = 1'b1;
    tick(1);
    accum_load = 1'b0;
    tick(1);
    step_valid = 1'b1;
    tick(1);
    step_valid = 1'b0;
    tick(3);
    if (result0 !== -48'sd1_234_559)
      $fatal(1, "negative seed/W4A8 result mismatch: got %0d", $signed(result0));

    context_id = 6'd16;
    seed_in = 48'sd2_147_483_000;
    accum_load = 1'b1;
    tick(1);
    accum_load = 1'b0;
    tick(1);
    step_valid = 1'b1;
    tick(1);
    step_valid = 1'b0;
    tick(3);
    if (result1 !== 48'sd2_147_483_008)
      $fatal(1, "bank-1 seed/W4A8 result mismatch: got %0d", $signed(result1));

    // The command K field is 13 bits. Exercise its maximum value with the
    // largest positive signed W4xA8 product (−128 × −8 = 1024) in both
    // packed accumulator lanes. Rotate through all four physical banks so
    // each context follows the PE's legal synchronous-RAM read/write cadence.
    seed_in = 48'sd0;
    for (context_bank = 0; context_bank < 4; context_bank++) begin
      context_id = {context_bank[1:0], 4'b0000};
      accum_load = 1'b1;
      tick(1);
      accum_load = 1'b0;
      tick(1);
    end
    operand_a = 64'h8080_8080_8080_8080;
    operand_b = 64'h8888_8888_8888_8888;
    step_valid = 1'b1;
    for (cycle = 0; cycle < 8192; cycle++) begin
      context_bank = cycle % 4;
      context_id = {context_bank[1:0], 4'b0000};
      if (cycle >= 8188)
        // Each context's final step has three valid terms in each lane.
        operand_a = 64'h0080_8080_0080_8080;
      else
        operand_a = 64'h8080_8080_8080_8080;
      tick(1);
    end
    step_valid = 1'b0;
    tick(4);
    if (result0 !== 48'sd16_775_168 || result1 !== 48'sd16_775_168 ||
        result2 !== 48'sd16_775_168 || result3 !== 48'sd16_775_168)
      $fatal(1, "K=8191 positive-bound mismatch: %0d %0d %0d %0d",
        $signed(result0), $signed(result1), $signed(result2), $signed(result3));

    for (context_bank = 0; context_bank < 4; context_bank++) begin
      context_id = {context_bank[1:0], 4'b0000};
      accum_load = 1'b1;
      tick(1);
      accum_load = 1'b0;
      tick(1);
    end
    operand_a = 64'h7f7f_7f7f_7f7f_7f7f;
    step_valid = 1'b1;
    for (cycle = 0; cycle < 8192; cycle++) begin
      context_bank = cycle % 4;
      context_id = {context_bank[1:0], 4'b0000};
      if (cycle >= 8188)
        operand_a = 64'h007f_7f7f_007f_7f7f;
      else
        operand_a = 64'h7f7f_7f7f_7f7f_7f7f;
      tick(1);
    end
    step_valid = 1'b0;
    tick(4);
    if (result0 !== -48'sd16_644_112 || result1 !== -48'sd16_644_112 ||
        result2 !== -48'sd16_644_112 || result3 !== -48'sd16_644_112)
      $fatal(1, "K=8191 negative-bound mismatch: %0d %0d %0d %0d",
        $signed(result0), $signed(result1), $signed(result2), $signed(result3));

    // Compact context state must retain the complete INT32 seed while the
    // W4A8 dot-product term is accumulated in the same signed state. Exercise
    // both INT32 endpoints with positive and negative legal PE contributions.
    for (context_bank = 0; context_bank < 4; context_bank++) begin
      context_id = {context_bank[1:0], 4'b0000};
      seed_in = context_bank[0] ? -48'sd2_147_483_648 : 48'sd2_147_483_647;
      accum_load = 1'b1;
      tick(1);
      accum_load = 1'b0;
      tick(1);
    end
    operand_a = 64'h8080_8080_8080_8080;
    operand_b = 64'h8888_8888_8888_8888;
    step_valid = 1'b1;
    for (cycle = 0; cycle < 8192; cycle++) begin
      context_bank = cycle % 4;
      context_id = {context_bank[1:0], 4'b0000};
      if (cycle >= 8188)
        operand_a = 64'h0080_8080_0080_8080;
      else
        operand_a = 64'h8080_8080_8080_8080;
      tick(1);
    end
    step_valid = 1'b0;
    tick(4);
    if (result0 !== 48'sd2_164_258_815 || result1 !== -48'sd2_130_708_480 ||
        result2 !== 48'sd2_164_258_815 || result3 !== -48'sd2_130_708_480)
      $fatal(1, "INT32 seed plus positive W4A8 bound mismatch: %0d %0d %0d %0d",
        $signed(result0), $signed(result1), $signed(result2), $signed(result3));

    for (context_bank = 0; context_bank < 4; context_bank++) begin
      context_id = {context_bank[1:0], 4'b0000};
      seed_in = context_bank[0] ? -48'sd2_147_483_648 : 48'sd2_147_483_647;
      accum_load = 1'b1;
      tick(1);
      accum_load = 1'b0;
      tick(1);
    end
    operand_a = 64'h7f7f_7f7f_7f7f_7f7f;
    step_valid = 1'b1;
    for (cycle = 0; cycle < 8192; cycle++) begin
      context_bank = cycle % 4;
      context_id = {context_bank[1:0], 4'b0000};
      if (cycle >= 8188)
        operand_a = 64'h007f_7f7f_007f_7f7f;
      else
        operand_a = 64'h7f7f_7f7f_7f7f_7f7f;
      tick(1);
    end
    step_valid = 1'b0;
    tick(4);
    if (result0 !== 48'sd2_130_839_535 || result1 !== -48'sd2_164_127_760 ||
        result2 !== 48'sd2_130_839_535 || result3 !== -48'sd2_164_127_760)
      $fatal(1, "INT32 seed plus negative W4A8 bound mismatch: %0d %0d %0d %0d",
        $signed(result0), $signed(result1), $signed(result2), $signed(result3));

    $display("TB_NPU_MATRIX_OUTER_PE_W4A8_SEED_PASS");
    $finish;
  end
endmodule
