`timescale 1ns/1ps

module tb_dip_gemm_int8;

  localparam int unsigned ARRAY_N = 2;
  localparam logic [1:0] MODE_INT8 = 2'd1;

  logic clk;
  logic reset_n;
  logic b_valid;
  logic b_ready;
  logic [ARRAY_N * 16 - 1:0] b_row;
  logic a_valid;
  logic a_ready;
  logic [ARRAY_N * 16 - 1:0] a_row;
  logic c_valid;
  logic c_last;
  logic [ARRAY_N * 32 - 1:0] c_row;
  logic [ARRAY_N * 2 * 64 - 1:0] c_accum_row;
  logic busy;
  logic tile_done;
  integer received_rows;
  integer expected [0:1][0:1];
  wire unused_c_accum_row = ^c_accum_row;
  wire unused_busy = busy;

  dip_gemm_core #(
    .ARRAY_N(ARRAY_N)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .mode_i(MODE_INT8),
    .row_count_i(9'(ARRAY_N)),
    .b_raw_row_valid_i(b_valid),
    .b_raw_row_ready_o(b_ready),
    .b_raw_row_i(b_row),
    .a_row_valid_i(a_valid),
    .a_row_ready_o(a_ready),
    .a_row_i(a_row),
    .c_row_valid_o(c_valid),
    .c_row_last_o(c_last),
    .c_row_o(c_row),
    .c_accum_row_o(c_accum_row),
    .busy_o(busy),
    .tile_done_o(tile_done)
  );

  always #5 clk = ~clk;

  task automatic send_b(input logic [ARRAY_N * 16 - 1:0] row);
    begin
      @(negedge clk);
      b_row = row;
      b_valid = 1'b1;
      do @(posedge clk); while (!b_ready);
      @(negedge clk);
      b_valid = 1'b0;
    end
  endtask

  task automatic send_a(input logic [ARRAY_N * 16 - 1:0] row);
    begin
      @(negedge clk);
      a_row = row;
      a_valid = 1'b1;
      do @(posedge clk); while (!a_ready);
      @(negedge clk);
      a_valid = 1'b0;
    end
  endtask

  /* verilator lint_off BLKSEQ */
  always @(negedge clk) begin
    if (c_valid) begin
      if ($signed(c_row[31:0]) != expected[received_rows][0] ||
          $signed(c_row[63:32]) != expected[received_rows][1])
        $fatal(1, "INT8 row %0d got {%0d,%0d} expected {%0d,%0d}",
               received_rows,
               $signed(c_row[31:0]), $signed(c_row[63:32]),
               expected[received_rows][0], expected[received_rows][1]);
      if (c_last != (received_rows == ARRAY_N - 1))
        $fatal(1, "INT8 last flag mismatch for row %0d", received_rows);
      received_rows = received_rows + 1;
    end
  end
  /* verilator lint_on BLKSEQ */

  initial begin
    int timeout;

    clk = 1'b0;
    reset_n = 1'b0;
    b_valid = 1'b0;
    b_row = '0;
    a_valid = 1'b0;
    a_row = '0;
    received_rows = 0;
    expected[0][0] = -13;
    expected[0][1] = -50;
    expected[1][0] = 115;
    expected[1][1] = 26;

    repeat (3) @(posedge clk);
    @(negedge clk);
    reset_n = 1'b1;

    // B = [[5, -6], [7, 8]], each INT8 is sign-extended to the PE's
    // 16-bit input slot.  The physical array uses one PE per INT8 product.
    send_b({-16'sd6, 16'sd5});
    send_b({16'sd8, 16'sd7});

    // A = [[3, -4], [9, 10]].
    send_a({-16'sd4, 16'sd3});
    send_a({16'sd10, 16'sd9});

    timeout = 0;
    while (!tile_done && timeout < 100) begin
      @(negedge clk);
      timeout++;
    end
    if (!tile_done || received_rows != ARRAY_N)
      $fatal(1, "INT8 DiP completion failed rows=%0d", received_rows);

    $display("tb_dip_gemm_int8: PASS");
    $finish;
  end

endmodule
