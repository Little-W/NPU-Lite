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

    $display("TB_NPU_MATRIX_OUTER_PE_W4A8_SEED_PASS");
    $finish;
  end
endmodule
