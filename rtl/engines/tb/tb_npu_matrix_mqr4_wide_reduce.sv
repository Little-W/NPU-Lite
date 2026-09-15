`timescale 1ns/1ps

module tb_npu_matrix_mqr4_wide_reduce;
  logic clk;
  logic reset_n;
  logic start;
  logic summary_valid;
  logic [7:0] summary_shift;
  logic [127:0] summary_max;
  logic finish;
  logic summary_ready;
  logic result_valid;
  logic result_ready;
  logic [7:0] global_shift;
  logic [127:0] global_max;
  logic [7:0] output_shift;
  logic [31:0] output_scale_bits;
  logic overflow;
  logic signed [15:0] final_code;
  logic final_saturated;
  logic final_overflow;
  logic final_ready, final_valid;

  npu_matrix_mqr4_summary_reduce u_reduce (
    .clk_i(clk), .reset_n(reset_n), .start_i(start),
    .summary_valid_i(summary_valid), .summary_row_shift_i(summary_shift),
    .summary_max_abs_i(summary_max), .finish_i(finish),
    .summary_ready_o(summary_ready), .result_valid_o(result_valid),
    .result_ready_i(result_ready), .global_row_shift_o(global_shift),
    .global_max_abs_o(global_max), .output_shift_o(output_shift),
    .output_scale_bits_o(output_scale_bits), .overflow_o(overflow)
  );
  npu_matrix_mqr4_final_rne u_final (
    /* The controller aligns the signed64 wide value before the activation
     * scale multiply, so FINAL RNE receives the already aligned product. */
    .clk_i(clk), .reset_n(reset_n), .start_i(start),
    .raw_i(-95'sd208), .output_shift_i(8'd3),
    .ready_o(final_ready), .result_valid_o(final_valid),
    .code_o(final_code), .saturated_o(final_saturated),
    .overflow_o(final_overflow)
  );

  always #5 clk = ~clk;

  integer watchdog_cycles;
  always @(posedge clk) begin
    watchdog_cycles = watchdog_cycles + 1;
    if (watchdog_cycles > 100) begin
      $fatal(1, "MQR4 reducer test timed out active=%0b ready=%0b valid=%0b",
             u_reduce.active_q, summary_ready, result_valid);
    end
  end

  task automatic send_summary(input logic [7:0] shift,
                              input logic [127:0] maximum);
    begin
      while (!summary_ready) @(posedge clk);
      @(negedge clk);
      summary_shift = shift;
      summary_max = maximum;
      summary_valid = 1'b1;
      @(posedge clk);
      @(negedge clk);
      summary_valid = 1'b0;
    end
  endtask

  initial begin
    clk = 1'b0;
    watchdog_cycles = 0;
    reset_n = 1'b0;
    start = 1'b0;
    summary_valid = 1'b0;
    summary_shift = '0;
    summary_max = '0;
    finish = 1'b0;
    result_ready = 1'b0;
    repeat (2) @(posedge clk);
    reset_n = 1'b1;
    @(posedge clk);
    start = 1'b1;
    @(posedge clk);
    start = 1'b0;
    send_summary(8'd2, 128'd100);
    send_summary(8'd4, 128'd30);
    send_summary(8'd3, 128'd300);
    @(negedge clk);
    finish = 1'b1;
    repeat (2) @(posedge clk);
    @(negedge clk);
    finish = 1'b0;
    wait (result_valid);
    if (overflow || global_shift != 8'd4 || global_max != 128'd600 ||
        output_shift != 8'd0 || output_scale_bits != 32'h3d80_0000)
      $fatal(1, "summary reduce mismatch overflow=%0b shift=%0d max=%0d out_shift=%0d scale=%08x",
             overflow, global_shift, global_max, output_shift, output_scale_bits);
    /* abs(-52)<<2 = 208; 208/8 = 26, exactly representable. */
    if (!final_ready || final_overflow || final_saturated ||
        final_code != -16'sd26)
      $fatal(1, "final RNE mismatch code=%0d sat=%0b overflow=%0b",
             final_code, final_saturated, final_overflow);
    @(negedge clk);
    result_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    result_ready = 1'b0;
    start = 1'b1;
    @(posedge clk);
    @(negedge clk);
    start = 1'b0;
    send_summary(8'd4, 128'd100);
    @(negedge clk);
    finish = 1'b1;
    @(posedge clk);
    @(negedge clk);
    finish = 1'b0;
    wait (result_valid);
    /* A maximum already fitting INT16 must not lose an extra bit. */
    if (overflow || global_shift != 8'd4 || global_max != 128'd100 ||
        output_shift != 8'd0 || output_scale_bits != 32'h3d80_0000)
      $fatal(1, "zero-shift reduce mismatch overflow=%0b shift=%0d max=%0d out_shift=%0d scale=%08x",
             overflow, global_shift, global_max, output_shift,
             output_scale_bits);
    $display("PASS: MQR4 wide summary/reduce/final-RNE");
    $finish;
  end
endmodule
