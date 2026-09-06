`timescale 1ns/1ps

module tb_npu_matrix_outer_pe_array #(
  parameter int PE_ROWS = 16,
  parameter int PE_COLS = 16
);
  import npu_engine_pkg::*;

  localparam int PE_COUNT = PE_ROWS * PE_COLS;

  logic clk;
  logic reset_n;
  logic accum_clear;
  logic step_valid;
  logic window_close;
  logic [1:0] dtype;
  logic [PE_ROWS-1:0] row_enable;
  logic [PE_COLS-1:0] col_enable;
  logic [PE_ROWS*64-1:0] row_operands;
  logic [PE_COLS*64-1:0] col_operands;
  logic [PE_COUNT*48-1:0] accums;
  logic [PE_ROWS*48-1:0] row_col0_accums;
  logic [PE_ROWS*48-1:0] row_col1_accums;
  logic [PE_COUNT*24-1:0] int8_accums;
  logic [PE_COUNT*48-1:0] int16_accums;
  logic pipeline_pending;
  logic [63:0] compute_window_cycles;
  logic [63:0] active_step_cycles;
  logic [63:0] active_pe_slots;
  logic [63:0] available_pe_slots;
  logic [$clog2(PE_COUNT+1)-1:0] active_pe_count;

  integer expected_int8 [0:PE_ROWS-1][0:PE_COLS-1];
  longint expected_int16 [0:PE_ROWS-1][0:PE_COLS-1];

  npu_matrix_outer_pe_array #(
    .PE_ROWS(PE_ROWS),
    .PE_COLS(PE_COLS)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .accum_clear_i(accum_clear),
    .accum_load_valid_i(1'b0),
    .accum_load_pair_i('0),
    .accum_load_data_i('0),
    .output_shift_i(1'b0),
    .output_pair_select_i('0),
    .step_valid_i(step_valid),
    .window_close_i(window_close),
    .dtype_i(dtype),
    .row_enable_i(row_enable),
    .col_enable_i(col_enable),
    .row_operands_i(row_operands),
    .col_operands_i(col_operands),
    .accums_o(accums),
    .row_col0_accums_o(row_col0_accums),
    .row_col1_accums_o(row_col1_accums),
    .int8_accums_o(int8_accums),
    .int16_accums_o(int16_accums),
    .pipeline_pending_o(pipeline_pending),
    .compute_window_cycles_o(compute_window_cycles),
    .active_step_cycles_o(active_step_cycles),
    .active_pe_slots_o(active_pe_slots),
    .available_pe_slots_o(available_pe_slots),
    .active_pe_count_o(active_pe_count)
  );

  always #5 clk = ~clk;

  task automatic clear_array;
    begin
      accum_clear = 1'b1;
      step_valid = 1'b0;
      window_close = 1'b0;
      @(posedge clk);
      #1;
      accum_clear = 1'b0;
    end
  endtask

  task automatic issue_int8_step(input integer step_index);
    integer row;
    integer col;
    integer lane;
    integer a_value;
    integer b_value;
    begin
      row_operands = '0;
      col_operands = '0;
      for (row = 0; row < PE_ROWS; row++) begin
        for (lane = 0; lane < 4; lane++) begin
          a_value = ((row * 5 + lane * 3 + step_index * 7) % 31) - 15;
          row_operands[row * 64 + lane * 8 +: 8] = a_value[7:0];
        end
      end
      for (col = 0; col < PE_COLS; col++) begin
        for (lane = 0; lane < 4; lane++) begin
          b_value = ((col * 11 - lane * 5 + step_index * 9) % 29) - 14;
          col_operands[col * 64 + lane * 8 +: 8] = b_value[7:0];
        end
      end
      for (row = 0; row < PE_ROWS; row++) begin
        for (col = 0; col < PE_COLS; col++) begin
          for (lane = 0; lane < 4; lane++) begin
            a_value = ((row * 5 + lane * 3 + step_index * 7) % 31) - 15;
            b_value = ((col * 11 - lane * 5 + step_index * 9) % 29) - 14;
            expected_int8[row][col] = expected_int8[row][col] +
              a_value * b_value;
          end
        end
      end
      step_valid = 1'b1;
      @(posedge clk);
      #1;
      step_valid = 1'b0;
    end
  endtask

  task automatic issue_int4_step(input integer step_index);
    integer row;
    integer col;
    integer lane;
    integer a_value;
    integer b_value;
    begin
      row_operands = '0;
      col_operands = '0;
      for (row = 0; row < PE_ROWS; row++) begin
        for (lane = 0; lane < 16; lane++) begin
          a_value = ((row * 5 + lane * 3 + step_index * 7) % 16) - 8;
          row_operands[row * 64 + lane * 4 +: 4] = a_value[3:0];
        end
      end
      for (col = 0; col < PE_COLS; col++) begin
        for (lane = 0; lane < 16; lane++) begin
          b_value = ((col * 11 + lane * 5 + step_index * 9) % 16) - 8;
          col_operands[col * 64 + lane * 4 +: 4] = b_value[3:0];
        end
      end
      for (row = 0; row < PE_ROWS; row++) begin
        for (col = 0; col < PE_COLS; col++) begin
          for (lane = 0; lane < 16; lane++) begin
            a_value = ((row * 5 + lane * 3 + step_index * 7) % 16) - 8;
            b_value = ((col * 11 + lane * 5 + step_index * 9) % 16) - 8;
            expected_int8[row][col] = expected_int8[row][col] +
              a_value * b_value;
          end
        end
      end
      step_valid = 1'b1;
      @(posedge clk);
      #1;
      step_valid = 1'b0;
    end
  endtask

  task automatic issue_int16_step(input integer step_index);
    integer row;
    integer col;
    integer a_value;
    integer b_value;
    begin
      row_operands = '0;
      col_operands = '0;
      for (row = 0; row < PE_ROWS; row++) begin
        a_value = ((row * 29 + step_index * 17) % 511) - 255;
        row_operands[row * 64 +: 16] = a_value[15:0];
      end
      for (col = 0; col < PE_COLS; col++) begin
        b_value = ((col * 37 - step_index * 13) % 509) - 254;
        col_operands[col * 64 +: 16] = b_value[15:0];
      end
      for (row = 0; row < PE_ROWS; row++) begin
        for (col = 0; col < PE_COLS; col++) begin
          a_value = ((row * 29 + step_index * 17) % 511) - 255;
          b_value = ((col * 37 - step_index * 13) % 509) - 254;
          expected_int16[row][col] = expected_int16[row][col] +
            a_value * b_value;
        end
      end
      step_valid = 1'b1;
      @(posedge clk);
      #1;
      step_valid = 1'b0;
    end
  endtask

  initial begin
    integer row;
    integer col;
    integer step_index;
    integer pe_index;
    integer signed observed_int8;
    longint signed observed_int16;

    clk = 1'b0;
    reset_n = 1'b0;
    accum_clear = 1'b0;
    step_valid = 1'b0;
    window_close = 1'b0;
    dtype = NPU_DTYPE_INT8;
    row_enable = '1;
    col_enable = '1;
    row_operands = '0;
    col_operands = '0;
    for (row = 0; row < PE_ROWS; row++) begin
      for (col = 0; col < PE_COLS; col++) begin
        expected_int8[row][col] = 0;
        expected_int16[row][col] = 0;
      end
    end
    repeat (3) @(posedge clk);
    reset_n = 1'b1;

    dtype = NPU_DTYPE_INT4;
    clear_array();
    row_enable = '1;
    col_enable = '1;
    for (row = 0; row < PE_ROWS; row++) begin
      for (col = 0; col < PE_COLS; col++)
        expected_int8[row][col] = 0;
    end
    for (step_index = 0; step_index < 32; step_index++)
      issue_int4_step(step_index);
    window_close = 1'b1;
    @(posedge clk);
    #1;
    window_close = 1'b0;
    if (compute_window_cycles != 32 || active_step_cycles != 32 ||
        active_pe_slots != 32 * PE_COUNT ||
        available_pe_slots != 32 * PE_COUNT)
      $fatal(1, "INT4 utilization counters mismatch");
    for (row = 0; row < PE_ROWS; row++) begin
      for (col = 0; col < PE_COLS; col++) begin
        pe_index = row * PE_COLS + col;
        observed_int8 = $signed({
          {8{accums[pe_index * 48 + 23]}},
          accums[pe_index * 48 +: 24]
        });
        if (observed_int8 !== expected_int8[row][col])
          $fatal(1, "INT4 PE %0d mismatch got %0d expected %0d",
                 pe_index, observed_int8, expected_int8[row][col]);
      end
    end

    dtype = NPU_DTYPE_INT8;
    clear_array();
    row_enable = '1;
    col_enable = '1;
    for (row = 0; row < PE_ROWS; row++) begin
      for (col = 0; col < PE_COLS; col++)
        expected_int8[row][col] = 0;
    end
    for (step_index = 0; step_index < 64; step_index++)
      issue_int8_step(step_index);
    window_close = 1'b1;
    @(posedge clk);
    #1;
    window_close = 1'b0;

    if (compute_window_cycles != 64 || active_step_cycles != 64 ||
        active_pe_slots != 64 * PE_COUNT ||
        available_pe_slots != 64 * PE_COUNT)
      $fatal(1, "INT8 utilization counters mismatch");
    for (row = 0; row < PE_ROWS; row++) begin
      for (col = 0; col < PE_COLS; col++) begin
        pe_index = row * PE_COLS + col;
        observed_int8 = $signed({
          {8{accums[pe_index * 48 + 23]}},
          accums[pe_index * 48 +: 24]
        });
        if (observed_int8 !== expected_int8[row][col] ||
            int8_accums[pe_index * 24 +: 24] !==
            accums[pe_index * 48 +: 24])
          $fatal(1, "INT8 PE %0d mismatch got %0d expected %0d",
                 pe_index, observed_int8, expected_int8[row][col]);
      end
    end
    for (row = 0; row < PE_ROWS; row++) begin
      if (row_col0_accums[row * 48 +: 48] !==
            accums[(row * PE_COLS) * 48 +: 48] ||
          row_col1_accums[row * 48 +: 48] !==
            accums[(row * PE_COLS + 1) * 48 +: 48])
        $fatal(1, "INT8 leading-column export mismatch row=%0d", row);
    end

    dtype = NPU_DTYPE_INT16;
    clear_array();
    row_enable = '1;
    col_enable = '1;
    for (row = 0; row < PE_ROWS; row++) begin
      for (col = 0; col < PE_COLS; col++)
        expected_int16[row][col] = 0;
    end
    for (step_index = 0; step_index < 32; step_index++)
      issue_int16_step(step_index);
    window_close = 1'b1;
    @(posedge clk);
    #1;
    window_close = 1'b0;

    if (compute_window_cycles != 32 || active_step_cycles != 32 ||
        active_pe_slots != 32 * PE_COUNT ||
        available_pe_slots != 32 * PE_COUNT)
      $fatal(1, "INT16 utilization counters mismatch");
    for (row = 0; row < PE_ROWS; row++) begin
      for (col = 0; col < PE_COLS; col++) begin
        pe_index = row * PE_COLS + col;
        observed_int16 = $signed({
          {16{accums[pe_index * 48 + 47]}},
          accums[pe_index * 48 +: 48]
        });
        if (observed_int16 !== expected_int16[row][col] ||
            int16_accums[pe_index * 48 +: 48] !==
            accums[pe_index * 48 +: 48])
          $fatal(1, "INT16 PE %0d mismatch got %0d expected %0d",
                 pe_index, observed_int16, expected_int16[row][col]);
      end
    end

    for (row = 0; row < PE_ROWS; row++) begin
      if (row_col0_accums[row * 48 +: 48] !==
            accums[(row * PE_COLS) * 48 +: 48] ||
          row_col1_accums[row * 48 +: 48] !==
            accums[(row * PE_COLS + 1) * 48 +: 48])
        $fatal(1, "INT16 leading-column export mismatch row=%0d", row);
    end

    dtype = NPU_DTYPE_INT8;
    clear_array();
    row_enable = '1;
    col_enable = '1;
    row_enable[PE_ROWS-1] = 1'b0;
    col_enable[PE_COLS-1] = 1'b0;
    for (row = 0; row < PE_ROWS; row++) begin
      for (col = 0; col < PE_COLS; col++)
        expected_int8[row][col] = 0;
    end
    issue_int8_step(3);
    window_close = 1'b1;
    @(posedge clk);
    #1;
    window_close = 1'b0;
    if (int'(active_pe_count) != (PE_ROWS-1) * (PE_COLS-1) ||
        active_pe_slots != (64'(PE_ROWS) - 64'd1) *
                           (64'(PE_COLS) - 64'd1) ||
        available_pe_slots != 64'(PE_COUNT))
      $fatal(1, "tail spatial utilization counters mismatch");
    if (pipeline_pending)
      $fatal(1, "Non-pipelined PE array reported a pending product");

    $display(
      "tb_npu_matrix_outer_pe_array PASS pe_count=%0d int8_time_pct=100 int16_time_pct=100 full_spatial_pct=100 tail_spatial_slots=%0d/%0d",
      PE_COUNT, active_pe_slots, available_pe_slots
    );
    $finish;
  end

  initial begin
    #200000;
    $fatal(1, "tb_npu_matrix_outer_pe_array timeout");
  end
endmodule
