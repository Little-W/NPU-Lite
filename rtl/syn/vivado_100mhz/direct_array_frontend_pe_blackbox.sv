(* black_box *)
module npu_matrix_outer_pe_array #(
  parameter int unsigned PE_ROWS = 16,
  parameter int unsigned PE_COLS = 16,
  parameter bit PIPELINED_PRODUCT = 1'b0,
  parameter bit ENABLE_OUTPUT_SHIFT = 1'b1,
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
  input  logic                         window_close_i,
  input  logic [1:0]                   dtype_i,
  input  logic [PE_ROWS-1:0]           row_enable_i,
  input  logic [PE_COLS-1:0]           col_enable_i,
  input  logic [PE_ROWS*32-1:0]        row_operands_i,
  input  logic [PE_COLS*32-1:0]        col_operands_i,
  output logic [PE_COUNT*48-1:0]       accums_o,
  output logic [PE_ROWS*48-1:0]        row_col0_accums_o,
  output logic [PE_ROWS*48-1:0]        row_col1_accums_o,
  output logic [PE_COUNT*24-1:0]       int8_accums_o,
  output logic [PE_COUNT*48-1:0]       int16_accums_o,
  output logic                         pipeline_pending_o,
  output logic [63:0]                  compute_window_cycles_o,
  output logic [63:0]                  active_step_cycles_o,
  output logic [63:0]                  active_pe_slots_o,
  output logic [63:0]                  available_pe_slots_o,
  output logic [PE_COUNT_W-1:0]        active_pe_count_o
);
endmodule
