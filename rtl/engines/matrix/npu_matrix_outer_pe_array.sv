module npu_matrix_outer_pe_array #(
  parameter int unsigned PE_ROWS = 16,
  parameter int unsigned PE_COLS = 16,
  parameter bit PIPELINED_PRODUCT = 1'b0,
  parameter bit ENABLE_OUTPUT_SHIFT = 1'b1,
  /* Standalone array tests expose cycle and slot counters.  The production
   * Direct datapath has no software-visible counter port, so it turns this
   * logic off at elaboration rather than retaining a 256-input population
   * count and four 64-bit adders solely for an unused observation signal. */
  parameter bit PERF_COUNTERS_ENABLE = 1'b1,
  localparam int unsigned PE_COUNT = PE_ROWS * PE_COLS,
  localparam int unsigned PE_COUNT_W =
    (PE_COUNT <= 1) ? 1 : $clog2(PE_COUNT + 1),
  localparam int unsigned OUTPUT_PAIR_W =
    (PE_COLS <= 2) ? 1 : $clog2(PE_COLS / 2)
) (
  input  logic                         clk_i,
  input  logic                         reset_n,
  input  logic                         accum_clear_i,
  input  logic                         accum_load_valid_i,
  input  logic [OUTPUT_PAIR_W-1:0]     accum_load_pair_i,
  input  logic [PE_ROWS*64-1:0]        accum_load_data_i,
  input  logic                         output_shift_i,
  input  logic [OUTPUT_PAIR_W-1:0]     output_pair_select_i,
  input  logic                         step_valid_i,
  /* Kept in the stable array interface; the direct controller drains the
   * product pipeline explicitly and no longer needs an in-array close pulse. */
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic                         window_close_i,
  /* verilator lint_on UNUSEDSIGNAL */
  input  logic [1:0]                   dtype_i,
  input  logic [PE_ROWS-1:0]           row_enable_i,
  input  logic [PE_COLS-1:0]           col_enable_i,
  input  logic [PE_ROWS*64-1:0]        row_operands_i,
  input  logic [PE_COLS*64-1:0]        col_operands_i,
  output logic [PE_COUNT*48-1:0]       accums_o,
  /* The direct-store path consumes shifted columns 0 and 1.  Exporting
   * those columns removes its wide, variable packed-array selection. */
  output logic [PE_ROWS*48-1:0]        row_col0_accums_o,
  output logic [PE_ROWS*48-1:0]        row_col1_accums_o,
  output logic [PE_COUNT*24-1:0]       int8_accums_o,
  output logic [PE_COUNT*48-1:0]       int16_accums_o,
  output logic                          pipeline_pending_o,
  output logic [63:0]                  compute_window_cycles_o,
  output logic [63:0]                  active_step_cycles_o,
  output logic [63:0]                  active_pe_slots_o,
  output logic [63:0]                  available_pe_slots_o,
  output logic [PE_COUNT_W-1:0]        active_pe_count_o
);

  import npu_engine_pkg::*;

  logic [PE_COUNT-1:0] pipeline_pending;
  logic [PE_COUNT*48-1:0] pe_accums;
  /* One registered dtype copy per PE row limits the control fanout of the
   * task descriptor before it reaches product-sign and accumulation logic. */
  logic [1:0] row_dtype_q [0:PE_ROWS-1];
  wire unused_optional_observation = ^{output_pair_select_i, window_close_i};

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      for (integer row = 0; row < PE_ROWS; row++)
        row_dtype_q[row] <= NPU_DTYPE_INT8;
    end else if (accum_clear_i) begin
      for (integer row = 0; row < PE_ROWS; row++)
        row_dtype_q[row] <= dtype_i;
    end
  end

  for (genvar row = 0; row < PE_ROWS; row++) begin : g_row
    for (genvar col = 0; col < PE_COLS; col++) begin : g_col
      localparam int unsigned PE_INDEX = row * PE_COLS + col;
      logic signed [47:0] accum;
      logic signed [23:0] int8_accum;
      logic signed [47:0] int16_accum;
      logic signed [47:0] output_shift_value;
      logic signed [31:0] accum_load_value32;
      logic signed [47:0] accum_load_value;
      wire accum_load_this_pe =
        accum_load_valid_i &&
        accum_load_pair_i == OUTPUT_PAIR_W'(col / 2);
      if ((col % 2) == 0) begin : g_load_low
        assign accum_load_value32 = $signed(
          accum_load_data_i[row * 64 +: 32]
        );
      end else begin : g_load_high
        assign accum_load_value32 = $signed(
          accum_load_data_i[row * 64 + 32 +: 32]
        );
      end
      assign accum_load_value = {
        {16{accum_load_value32[31]}}, accum_load_value32
      };
      if ((col + 2) < PE_COLS) begin : g_shift_source
        assign output_shift_value = pe_accums[
          (row * PE_COLS + col + 2) * 48 +: 48
        ];
      end else begin : g_shift_zero
        assign output_shift_value = '0;
      end

      npu_matrix_outer_pe #(
        .PIPELINED_PRODUCT(PIPELINED_PRODUCT)
      ) u_pe (
        .clk_i(clk_i),
        .reset_n(reset_n),
        .accum_clear_i(accum_clear_i),
        .accum_load_i(accum_load_this_pe),
        .accum_load_value_i(accum_load_value),
        .output_shift_i(ENABLE_OUTPUT_SHIFT && output_shift_i),
        .output_shift_value_i(output_shift_value),
        .step_valid_i(
          step_valid_i && row_enable_i[row] && col_enable_i[col]
        ),
        .dtype_i(row_dtype_q[row]),
        .operand_a_i(row_operands_i[row * 64 +: 64]),
        .operand_b_i(col_operands_i[col * 64 +: 64]),
        .accum_o(accum),
        .int8_accum_o(int8_accum),
        .int16_accum_o(int16_accum),
        .pipeline_pending_o(pipeline_pending[PE_INDEX])
      );

      assign pe_accums[PE_INDEX * 48 +: 48] = accum;
      assign accums_o[PE_INDEX * 48 +: 48] = accum;
      assign int8_accums_o[PE_INDEX * 24 +: 24] = int8_accum;
      assign int16_accums_o[PE_INDEX * 48 +: 48] = int16_accum;
    end
  end

  /*
   * The direct array writes one result pair at a time.  In its normal mode
   * the whole PE grid shifts by two columns after the last row store, so the
   * result ports are fixed wires from columns 0 and 1.  Keeping this common
   * case static avoids a 16-to-1, 48-bit selector for every output row.
   * Users that disable shifting retain the selectable result interface.
   */
  generate
    if (ENABLE_OUTPUT_SHIFT) begin : g_fixed_result_columns
      for (genvar row = 0; row < PE_ROWS; row++) begin : g_fixed_row
        assign row_col0_accums_o[row * 48 +: 48] = pe_accums[
          (row * PE_COLS) * 48 +: 48
        ];
        if (PE_COLS > 1) begin : g_fixed_col1
          assign row_col1_accums_o[row * 48 +: 48] = pe_accums[
            (row * PE_COLS + 1) * 48 +: 48
          ];
        end else begin : g_fixed_col1_zero
          assign row_col1_accums_o[row * 48 +: 48] = '0;
        end
      end
    end else begin : g_selected_result_columns
      always @* begin
        integer selected_col;
        row_col0_accums_o = '0;
        row_col1_accums_o = '0;
        selected_col = {{(31-OUTPUT_PAIR_W){1'b0}},
                        output_pair_select_i, 1'b0};
        for (integer row = 0; row < PE_ROWS; row++) begin
          row_col0_accums_o[row * 48 +: 48] = pe_accums[
            (row * PE_COLS + selected_col) * 48 +: 48
          ];
          if (selected_col + 1 < PE_COLS) begin
            row_col1_accums_o[row * 48 +: 48] = pe_accums[
              (row * PE_COLS + selected_col + 1) * 48 +: 48
            ];
          end
        end
      end
    end
  endgenerate

  assign pipeline_pending_o = |pipeline_pending;

  generate
    if (PERF_COUNTERS_ENABLE) begin : g_perf_counters
      logic window_active_q;
      logic [PE_COUNT_W-1:0] active_pe_count_comb;

      always_comb begin
        active_pe_count_comb = '0;
        for (integer row = 0; row < PE_ROWS; row++) begin
          for (integer col = 0; col < PE_COLS; col++) begin
            if (row_enable_i[row] && col_enable_i[col])
              active_pe_count_comb = active_pe_count_comb + 1'b1;
          end
        end
      end

      assign active_pe_count_o = active_pe_count_comb;

      always_ff @(posedge clk_i or negedge reset_n) begin
        if (!reset_n) begin
          window_active_q <= 1'b0;
          compute_window_cycles_o <= '0;
          active_step_cycles_o <= '0;
          active_pe_slots_o <= '0;
          available_pe_slots_o <= '0;
        end else if (accum_clear_i) begin
          window_active_q <= 1'b0;
          compute_window_cycles_o <= '0;
          active_step_cycles_o <= '0;
          active_pe_slots_o <= '0;
          available_pe_slots_o <= '0;
        end else begin
          if (step_valid_i) begin
            window_active_q <= !window_close_i;
            compute_window_cycles_o <= compute_window_cycles_o + 1'b1;
            active_step_cycles_o <= active_step_cycles_o + 1'b1;
            active_pe_slots_o <= active_pe_slots_o +
              64'(active_pe_count_comb);
            available_pe_slots_o <= available_pe_slots_o + 64'(PE_COUNT);
          end else if (window_close_i && window_active_q) begin
            window_active_q <= 1'b0;
          end
        end
      end
    end else begin : g_no_perf_counters
      assign compute_window_cycles_o = '0;
      assign active_step_cycles_o = '0;
      assign active_pe_slots_o = '0;
      assign available_pe_slots_o = '0;
      assign active_pe_count_o = '0;
    end
  endgenerate

endmodule
