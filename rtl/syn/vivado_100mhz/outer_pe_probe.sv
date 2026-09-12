// Standalone probe with the Direct path's INT32 seed and disabled output shift.
// Context-dependent synthesis counts are measurements, not array lower bounds.
module npu_outer_pe_probe (
  input logic clk_i, reset_n, clear_i, load_i, step_i,
  input logic [31:0] initial_i, operand_a_i, operand_b_i,
  input logic [1:0] dtype_i,
  output logic [47:0] accum_o,
  output logic pending_o
);
  wire [23:0] unused_int8_accum;
  wire [47:0] unused_int16_accum;
  wire [47:0] unused_alt_accum;
  npu_matrix_outer_pe #(.PIPELINED_PRODUCT(1'b1)) u_pe (
    .clk_i(clk_i), .reset_n(reset_n), .accum_clear_i(clear_i),
    .accum_load_i(load_i), .accum_control_context_i(1'b0),
    .accum_read_context_i(1'b0),
    .accum_read_alt_context_i(1'b0),
    .accum_read_third_context_i(1'b0),
    .accum_read_fourth_context_i(1'b0),
    .accum_load_value_i({{16{initial_i[31]}},initial_i}),
    .output_shift_i(1'b0), .output_shift_value_i(48'd0), .step_valid_i(step_i),
    .dtype_i(dtype_i), .w4a8_i(1'b0), .w6a8_i(1'b0),
    .operand_a_i(operand_a_i), .operand_b_i(operand_b_i),
    .accum_o(accum_o), .accum_alt_o(unused_alt_accum),
    .accum_third_o(), .accum_fourth_o(),
    .int8_accum_o(unused_int8_accum), .int16_accum_o(unused_int16_accum), .pipeline_pending_o(pending_o)
  );
endmodule
