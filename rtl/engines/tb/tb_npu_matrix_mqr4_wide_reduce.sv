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
  logic final_start;
  logic signed [94:0] final_raw;
  logic [7:0] final_shift;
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
    .clk_i(clk), .reset_n(reset_n), .start_i(final_start),
    .raw_i(final_raw), .output_shift_i(final_shift),
    .ready_o(final_ready), .result_valid_o(final_valid),
    .code_o(final_code), .saturated_o(final_saturated),
    .overflow_o(final_overflow)
  );

  always #5 clk = ~clk;

  integer watchdog_cycles;
  logic signed [94:0] max_signed95, min_signed95;
  logic signed [94:0] random_signed95;
  always @(posedge clk) begin
    watchdog_cycles = watchdog_cycles + 1;
    if (watchdog_cycles > 10000) begin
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

  task automatic check_final(input logic signed [94:0] raw,
                             input logic [7:0] shift,
                             input logic signed [15:0] expected_code,
                             input logic expected_saturated);
    begin
      while (!final_ready) @(posedge clk);
      @(negedge clk);
      final_raw = raw;
      final_shift = shift;
      final_start = 1'b1;
      @(posedge clk);
      @(negedge clk);
      final_start = 1'b0;
      wait (final_valid);
      if (final_overflow || final_code !== expected_code ||
          final_saturated !== expected_saturated)
        $fatal(1, "final RNE mismatch raw=%h shift=%0d code=%0d expected=%0d sat=%0b expected_sat=%0b overflow=%0b",
               raw, shift, final_code, expected_code, final_saturated,
               expected_saturated, final_overflow);
    end
  endtask

  function automatic [16:0] reference_final(
      input logic signed [94:0] raw,
      input logic [7:0] shift_amount);
    logic [94:0] magnitude;
    logic [95:0] quotient;
    logic [95:0] rounded;
    logic guard_bit;
    logic sticky_bit;
    logic increment;
    logic saturated;
    logic signed [15:0] code;
    integer bit_index;
    begin
      magnitude = raw[94] ? (~$unsigned(raw) + 95'd1) : $unsigned(raw);
      quotient = {1'b0, magnitude} >> shift_amount;
      guard_bit = 1'b0;
      sticky_bit = 1'b0;
      if (shift_amount != 0 && shift_amount <= 8'd95) begin
        guard_bit = magnitude[shift_amount-1'b1];
        for (bit_index = 0; bit_index < 95; bit_index = bit_index + 1)
          if (bit_index < shift_amount-1'b1)
            sticky_bit = sticky_bit | magnitude[bit_index];
      end
      increment = guard_bit && (sticky_bit || quotient[0]);
      rounded = quotient + {{95{1'b0}}, increment};
      saturated = raw[94] ? (rounded > 96'd32768) : (rounded > 96'd32767);
      if (saturated)
        code = raw[94] ? -16'sd32768 : 16'sd32767;
      else if (raw[94])
        code = -$signed(rounded[15:0]);
      else
        code = $signed(rounded[15:0]);
      reference_final = {saturated, code};
    end
  endfunction

  task automatic check_final_reference(input logic signed [94:0] raw,
                                       input logic [7:0] shift_amount);
    logic [16:0] expected;
    begin
      expected = reference_final(raw, shift_amount);
      check_final(raw, shift_amount, $signed(expected[15:0]), expected[16]);
    end
  endtask

  initial begin
    clk = 1'b0;
    watchdog_cycles = 0;
    reset_n = 1'b0;
    start = 1'b0;
    final_start = 1'b0;
    final_raw = -95'sd208;
    final_shift = 8'd3;
    summary_valid = 1'b0;
    summary_shift = '0;
    summary_max = '0;
    finish = 1'b0;
    result_ready = 1'b0;
    repeat (2) @(posedge clk);
    reset_n = 1'b1;
    @(posedge clk);
    @(negedge clk);
    start = 1'b1;
    final_start = 1'b1;
    @(posedge clk);
    @(negedge clk);
    start = 1'b0;
    final_start = 1'b0;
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
    max_signed95 = ~(95'sd1 << 94);
    min_signed95 = 95'sd1 << 94;
    check_final(95'sd1, 8'd1, 16'sd0, 1'b0);
    check_final(95'sd3, 8'd1, 16'sd2, 1'b0);
    check_final(-95'sd3, 8'd1, -16'sd2, 1'b0);
    check_final(95'sd32768, 8'd0, 16'sd32767, 1'b1);
    check_final(-95'sd32768, 8'd0, -16'sd32768, 1'b0);
    check_final(min_signed95, 8'd0, -16'sd32768, 1'b1);
    check_final(min_signed95, 8'd80, -16'sd16384, 1'b0);
    check_final(min_signed95, 8'd94, -16'sd1, 1'b0);
    check_final(min_signed95, 8'd95, 16'sd0, 1'b0);
    check_final(min_signed95, 8'd96, 16'sd0, 1'b0);
    check_final(max_signed95, 8'd16, 16'sd32767, 1'b1);
    check_final(max_signed95, 8'd32, 16'sd32767, 1'b1);
    check_final(max_signed95, 8'd48, 16'sd32767, 1'b1);
    check_final(max_signed95, 8'd64, 16'sd32767, 1'b1);
    check_final(max_signed95, 8'd79, 16'sd32767, 1'b1);
    check_final(max_signed95, 8'd80, 16'sd16384, 1'b0);
    check_final(max_signed95, 8'd94, 16'sd1, 1'b0);
    check_final(max_signed95, 8'd95, 16'sd0, 1'b0);
    check_final(max_signed95, 8'd96, 16'sd0, 1'b0);
    check_final(-95'sd208, 8'd126, 16'sd0, 1'b0);
    /* Differentially cover every encoded shift using signed extrema and
     * pseudorandom signed95 inputs.  The reference performs
     * one full-width integer RNE and saturation, independent of the RTL's
     * chunked quotient/sticky implementation. */
    for (integer shift_index = 0; shift_index < 256; shift_index++) begin
      check_final_reference(max_signed95, 8'(shift_index));
      check_final_reference(min_signed95, 8'(shift_index));
      random_signed95 = {$urandom, $urandom, $urandom};
      check_final_reference(random_signed95, 8'(shift_index));
    end
    $display("PASS: MQR4 wide summary/reduce/final-RNE");
    $finish;
  end
endmodule
