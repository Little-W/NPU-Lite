`timescale 1ns/1ps

/* verilator lint_off UNUSEDSIGNAL */
/* verilator lint_off BLKSEQ */
module tb_dip_systolic_utilization #(
  parameter int unsigned STREAM_ROWS = 256
);

  localparam int unsigned ARRAY_N = 16;
  localparam logic [1:0] MODE_INT16 = 2'd0;

  logic clk;
  logic reset_n;
  logic weight_valid;
  logic [ARRAY_N * 16 - 1:0] weight_row;
  logic data_valid;
  logic [ARRAY_N * 16 - 1:0] data_row;
  logic data_ready;
  logic result_valid;
  logic [ARRAY_N * 32 - 1:0] result_row;
  logic [ARRAY_N * 2 * 64 - 1:0] result_accum_row;

  integer accepted_rows;
  integer received_rows;
  integer measured_cycles;
  integer active_pe_slots;
  integer capacity_pe_slots;
  integer utilization_x100;
  integer preload_reuse_cycles;
  integer preload_reuse_active_pe_slots;
  integer preload_reuse_capacity_pe_slots;
  integer preload_reuse_utilization_x100;
  logic measuring;
  logic preload_reuse_measuring;

  dip_systolic_array #(
    .ARRAY_N(ARRAY_N)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .mode_i(MODE_INT16),
    .weight_valid_i(weight_valid),
    .weight_row_i(weight_row),
    .data_valid_i(data_valid),
    .data_row_i(data_row),
    .data_ready_o(data_ready),
    .result_valid_o(result_valid),
    .result_row_o(result_row),
    .result_accum_row_o(result_accum_row)
  );

  always #5 clk = ~clk;

  task automatic set_weight_row(input integer row_index);
    begin
      for (int col = 0; col < ARRAY_N; col++)
        weight_row[col * 16 +: 16] = 16'(row_index * 3 + col + 1);
    end
  endtask

  task automatic set_data_row(input integer row_index);
    begin
      for (int col = 0; col < ARRAY_N; col++)
        data_row[col * 16 +: 16] = 16'(row_index * 5 - col - 7);
    end
  endtask

  always @(posedge clk) begin
    // Count a complete fixed-weight stream: one 16-cycle weight preload,
    // followed by a 256-row input group that reuses those weights.  This is the
    // relevant array-level figure for a row group whose B tile remains in
    // the PE weight registers.
    if (weight_valid && !preload_reuse_measuring)
      preload_reuse_measuring = 1'b1;

    if (preload_reuse_measuring) begin
      preload_reuse_cycles = preload_reuse_cycles + 1;
      preload_reuse_active_pe_slots = preload_reuse_active_pe_slots +
        ($countones(dut.mul_en) * ARRAY_N);
      preload_reuse_capacity_pe_slots = preload_reuse_capacity_pe_slots +
        ARRAY_N * ARRAY_N;
    end

    if (measuring) begin
      measured_cycles = measured_cycles + 1;
      active_pe_slots = active_pe_slots +
                        ($countones(dut.mul_en) * ARRAY_N);
      capacity_pe_slots = capacity_pe_slots + ARRAY_N * ARRAY_N;
    end

    if (result_valid) begin
      received_rows = received_rows + 1;
      if (received_rows == STREAM_ROWS) begin
        measuring = 1'b0;
        utilization_x100 = (active_pe_slots * 10000) / capacity_pe_slots;
        preload_reuse_measuring = 1'b0;
        preload_reuse_utilization_x100 =
          (preload_reuse_active_pe_slots * 10000) /
          preload_reuse_capacity_pe_slots;
      end
    end
  end

  initial begin
    integer timeout;

    clk = 1'b0;
    reset_n = 1'b0;
    weight_valid = 1'b0;
    weight_row = '0;
    data_valid = 1'b0;
    data_row = '0;
    accepted_rows = 0;
    received_rows = 0;
    measured_cycles = 0;
    active_pe_slots = 0;
    capacity_pe_slots = 0;
    utilization_x100 = 0;
    preload_reuse_cycles = 0;
    preload_reuse_active_pe_slots = 0;
    preload_reuse_capacity_pe_slots = 0;
    preload_reuse_utilization_x100 = 0;
    measuring = 1'b0;
    preload_reuse_measuring = 1'b0;

    repeat (4) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b1;

    for (int row = 0; row < ARRAY_N; row++) begin
      @(negedge clk);
      set_weight_row(row);
      weight_valid = 1'b1;
      @(posedge clk);
    end
    @(negedge clk);
    weight_valid = 1'b0;

    while (accepted_rows < STREAM_ROWS) begin
      @(negedge clk);
      set_data_row(accepted_rows);
      data_valid = 1'b1;
      do @(posedge clk); while (!data_ready);
      if (!measuring)
        measuring = 1'b1;
      accepted_rows = accepted_rows + 1;
    end
    @(negedge clk);
    data_valid = 1'b0;
    data_row = '0;

    timeout = 0;
    while (received_rows < STREAM_ROWS && timeout < 400) begin
      @(posedge clk);
      timeout = timeout + 1;
    end

    if (received_rows != STREAM_ROWS)
      $fatal(1, "received %0d rows, expected %0d",
             received_rows, STREAM_ROWS);
    if (utilization_x100 < 8500)
      $fatal(1, "PE utilization %0d.%02d%% is below 85.00%%",
             utilization_x100 / 100, utilization_x100 % 100);
    if (preload_reuse_utilization_x100 < 8500)
      $fatal(1,
             "PE preload-and-reuse utilization %0d.%02d%% is below 85.00%%",
             preload_reuse_utilization_x100 / 100,
             preload_reuse_utilization_x100 % 100);

    $display(
      "tb_dip_systolic_utilization: PASS rows=%0d stream_cycles=%0d stream_active_pe_slots=%0d stream_capacity_pe_slots=%0d stream_utilization=%0d.%02d%% preload_reuse_cycles=%0d preload_reuse_active_pe_slots=%0d preload_reuse_capacity_pe_slots=%0d preload_reuse_utilization=%0d.%02d%%",
      STREAM_ROWS, measured_cycles, active_pe_slots, capacity_pe_slots,
      utilization_x100 / 100, utilization_x100 % 100,
      preload_reuse_cycles, preload_reuse_active_pe_slots,
      preload_reuse_capacity_pe_slots,
      preload_reuse_utilization_x100 / 100,
      preload_reuse_utilization_x100 % 100
    );
    $finish;
  end

endmodule
/* verilator lint_on BLKSEQ */
/* verilator lint_on UNUSEDSIGNAL */
