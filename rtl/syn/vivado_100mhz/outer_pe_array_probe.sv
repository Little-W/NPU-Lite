module npu_outer_pe_array_probe (
  input  logic         clk_i,
  input  logic         reset_n,
  input  logic         accum_clear_i,
  input  logic         accum_load_valid_i,
  input  logic         accum_load_pair_i,
  input  logic [255:0] accum_load_data_i,
  input  logic         step_valid_i,
  input  logic [1:0]   dtype_i,
  input  logic [3:0]   row_enable_i,
  input  logic [3:0]   col_enable_i,
  input  logic [255:0] row_operands_i,
  input  logic [255:0] col_operands_i,
  input  logic         output_pair_select_i,
  output logic [191:0] row_col0_accums_o,
  output logic [191:0] row_col1_accums_o,
  output logic         pipeline_pending_o
);

  npu_matrix_outer_pe_array #(
    .PE_ROWS(4),
    .PE_COLS(4),
    .PIPELINED_PRODUCT(1'b1),
    .ENABLE_OUTPUT_SHIFT(1'b0),
    .PERF_COUNTERS_ENABLE(1'b0)
  ) u_array (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .accum_clear_i(accum_clear_i),
    .accum_load_valid_i(accum_load_valid_i),
    .accum_load_pair_i(accum_load_pair_i),
    .accum_load_data_i(accum_load_data_i),
    .output_shift_i(1'b0),
    .output_pair_select_i(output_pair_select_i),
    .step_valid_i(step_valid_i),
    .window_close_i(1'b0),
    .dtype_i(dtype_i),
    .row_enable_i(row_enable_i),
    .col_enable_i(col_enable_i),
    .row_operands_i(row_operands_i),
    .col_operands_i(col_operands_i),
    .accums_o(),
    .row_col0_accums_o(row_col0_accums_o),
    .row_col1_accums_o(row_col1_accums_o),
    .int8_accums_o(),
    .int16_accums_o(),
    .pipeline_pending_o(pipeline_pending_o),
    .compute_window_cycles_o(),
    .active_step_cycles_o(),
    .active_pe_slots_o(),
    .available_pe_slots_o(),
    .active_pe_count_o()
  );

endmodule
