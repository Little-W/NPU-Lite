/*
 * Datapath for the packed direct 16x16 Matrix Array path.
 *
 * One panel response writes all A and B operand registers together.  The PE
 * array samples the previous register contents at the same active edge, so a
 * response for K(i+1) can refill this bank while the array executes K(i).
 */
module npu_matrix_direct_array_datapath (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          accum_clear_i,
  input  logic          accum_load_valid_i,
  input  logic [2:0]    accum_load_pair_i,
  input  logic [16*64-1:0] accum_load_data_i,
  input  logic          output_shift_i,
  input  logic [2:0]    output_pair_select_i,
  input  logic          compute_step_i,
  input  logic [1:0]    dtype_i,
  input  logic          operand_load_valid_i,
  input  logic [24*64-1:0] operand_panel_data_i,
  output logic [16*32-1:0] output_low_o,
  output logic [16*32-1:0] output_high_o,
  output logic          compute_pipeline_pending_o,
  output logic [63:0]   compute_window_cycles_o,
  output logic [63:0]   active_step_cycles_o,
  output logic [63:0]   active_pe_slots_o,
  output logic [63:0]   available_pe_slots_o
);

  import npu_engine_pkg::*;

  logic [15:0] a_q [0:15][0:3];
  logic [15:0] b_q [0:3][0:15];
  logic [16*32-1:0] row_operands;
  logic [16*32-1:0] col_operands;
  logic [16*48-1:0] row_col0_accums;
  logic [16*48-1:0] row_col1_accums;
  logic [15:0] row_enable;
  logic [15:0] col_enable;
  logic pipeline_pending;

  assign row_enable = 16'hffff;
  assign col_enable = 16'hffff;

  always_ff @(posedge clk_i) begin
    if (operand_load_valid_i) begin
      if (dtype_i == NPU_DTYPE_INT8) begin
        for (integer row = 0; row < 16; row++) begin
          for (integer lane = 0; lane < 4; lane++) begin
            a_q[row][lane] <= {{8{
              operand_panel_data_i[row*64 + lane*8 + 7]}},
              operand_panel_data_i[row*64 + lane*8 +: 8]};
          end
        end
        for (integer k = 0; k < 4; k++) begin
          for (integer col = 0; col < 16; col++) begin
            b_q[k][col] <= {{8{
              operand_panel_data_i[(16 + k*2 + col/8)*64 +
                                   (col%8)*8 + 7]}},
              operand_panel_data_i[(16 + k*2 + col/8)*64 +
                                   (col%8)*8 +: 8]};
          end
        end
      end else if (dtype_i == NPU_DTYPE_INT16) begin
        for (integer row = 0; row < 16; row++) begin
          a_q[row][0] <= operand_panel_data_i[row*64 +: 16];
          for (integer lane = 1; lane < 4; lane++)
            a_q[row][lane] <= 16'd0;
        end
        for (integer col = 0; col < 16; col++) begin
          b_q[0][col] <=
            operand_panel_data_i[(16 + col/4)*64 + (col%4)*16 +: 16];
        end
        for (integer k = 1; k < 4; k++) begin
          for (integer col = 0; col < 16; col++)
            b_q[k][col] <= 16'd0;
        end
      end
    end
  end

  always @* begin
    row_operands = '0;
    col_operands = '0;
    for (integer row = 0; row < 16; row++) begin
      if (dtype_i == NPU_DTYPE_INT16) begin
        row_operands[row*32 +: 32] = {16'd0, a_q[row][0]};
      end else begin
        row_operands[row*32 +: 32] = {
          a_q[row][3][7:0], a_q[row][2][7:0],
          a_q[row][1][7:0], a_q[row][0][7:0]
        };
      end
    end
    for (integer col = 0; col < 16; col++) begin
      if (dtype_i == NPU_DTYPE_INT16) begin
        col_operands[col*32 +: 32] = {16'd0, b_q[0][col]};
      end else begin
        col_operands[col*32 +: 32] = {
          b_q[3][col][7:0], b_q[2][col][7:0],
          b_q[1][col][7:0], b_q[0][col][7:0]
        };
      end
    end
  end

  /* These optional statistics are retained for the standalone PE-array test.
   * The synthesized Direct datapath does not export them. */
  /* verilator lint_off PINCONNECTEMPTY */
  npu_matrix_outer_pe_array #(
    .PE_ROWS(16),
    .PE_COLS(16),
    .PIPELINED_PRODUCT(1'b1),
    /*
     * Results remain in their owning PE until the tile has been written.
     * The result readout selects the required two-column pair instead of
     * moving all 256 accumulator registers after every store.  This removes
     * the 48-bit transfer mux from each PE; only the sixteen result rows
     * need a pair selector during the output phase.
     */
    .ENABLE_OUTPUT_SHIFT(1'b0),
    .PERF_COUNTERS_ENABLE(1'b0)
  ) u_pe_array (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .accum_clear_i(accum_clear_i),
    .accum_load_valid_i(accum_load_valid_i),
    .accum_load_pair_i(accum_load_pair_i),
    .accum_load_data_i(accum_load_data_i),
    .output_shift_i(output_shift_i),
    .output_pair_select_i(output_pair_select_i),
    .step_valid_i(compute_step_i),
    .window_close_i(1'b0),
    .dtype_i(dtype_i),
    .row_enable_i(row_enable),
    .col_enable_i(col_enable),
    .row_operands_i(row_operands),
    .col_operands_i(col_operands),
    .accums_o(),
    .row_col0_accums_o(row_col0_accums),
    .row_col1_accums_o(row_col1_accums),
    .int8_accums_o(),
    .int16_accums_o(),
    .pipeline_pending_o(pipeline_pending),
    .compute_window_cycles_o(compute_window_cycles_o),
    .active_step_cycles_o(active_step_cycles_o),
    .active_pe_slots_o(active_pe_slots_o),
    .available_pe_slots_o(available_pe_slots_o),
    .active_pe_count_o()
  );
  /* verilator lint_on PINCONNECTEMPTY */

  always @* begin
    output_low_o = '0;
    output_high_o = '0;
    for (integer row = 0; row < 16; row++) begin
      /* A signed 48-bit value fits in INT32 exactly when bits [47:31]
       * are all copies of its sign bit.  Reduction checks implement that
       * test directly, avoiding a pair of wide signed constant compares on
       * every result lane. */
      if (row_col0_accums[row*48 + 47]) begin
        if (&row_col0_accums[row*48 + 47 -: 17])
          output_low_o[row*32 +: 32] =
            row_col0_accums[row*48 +: 32];
        else
          output_low_o[row*32 +: 32] = 32'h8000_0000;
      end else begin
        if (~|row_col0_accums[row*48 + 47 -: 17])
          output_low_o[row*32 +: 32] =
            row_col0_accums[row*48 +: 32];
        else
          output_low_o[row*32 +: 32] = 32'h7fff_ffff;
      end
      if (row_col1_accums[row*48 + 47]) begin
        if (&row_col1_accums[row*48 + 47 -: 17])
          output_high_o[row*32 +: 32] =
            row_col1_accums[row*48 +: 32];
        else
          output_high_o[row*32 +: 32] = 32'h8000_0000;
      end else begin
        if (~|row_col1_accums[row*48 + 47 -: 17])
          output_high_o[row*32 +: 32] =
            row_col1_accums[row*48 +: 32];
        else
          output_high_o[row*32 +: 32] = 32'h7fff_ffff;
      end
    end
  end

  assign compute_pipeline_pending_o = pipeline_pending;

endmodule
