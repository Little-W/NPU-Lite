`timescale 1ns/1ps

module tb_npu_matrix_outer_operand_buffer #(
  parameter integer BASE_MUL_ROWS = 16,
  parameter integer BASE_MUL_COLS = 16
);

  localparam integer GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4);
  localparam integer A_LOCAL_W = GROUP_COUNT * 64;
  localparam integer A_LOCAL_INDEX_W = $clog2(A_LOCAL_W);
  localparam integer B_COL_COUNT = GROUP_COUNT * 4;
  localparam integer B_LOCAL_W = GROUP_COUNT * 256;
  localparam integer B_LOCAL_INDEX_W = $clog2(B_LOCAL_W);
  localparam integer ROW_INDEX_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT);
  localparam integer B_COL_INDEX_W =
    (B_COL_COUNT <= 1) ? 1 : $clog2(B_COL_COUNT);

  logic clk;
  logic clear;
  logic a_write_valid;
  logic [ROW_INDEX_W-1:0] a_write_row;
  logic [1:0] a_write_k;
  logic [15:0] a_write_data;
  logic b_write_valid;
  logic [1:0] b_write_k;
  logic [B_COL_INDEX_W-1:0] b_write_col;
  logic [15:0] b_write_data;
  logic [A_LOCAL_W-1:0] a_local;
  logic [B_LOCAL_W-1:0] b_local;
  logic [A_LOCAL_W-1:0] expected_a;
  logic [B_LOCAL_W-1:0] expected_b;

  npu_matrix_outer_operand_buffer #(
    .BASE_MUL_ROWS(BASE_MUL_ROWS),
    .BASE_MUL_COLS(BASE_MUL_COLS)
  ) dut (
    .clk_i(clk),
    .clear_i(clear),
    .a_write_valid_i(a_write_valid),
    .a_write_row_i(a_write_row),
    .a_write_k_i(a_write_k),
    .a_write_data_i(a_write_data),
    .b_write_valid_i(b_write_valid),
    .b_write_k_i(b_write_k),
    .b_write_col_i(b_write_col),
    .b_write_data_i(b_write_data),
    .a_local_o(a_local),
    .b_local_o(b_local)
  );

  initial begin
    clk = 1'b0;
    forever #5 clk = ~clk;
  end

  task automatic check_outputs(input string label);
    begin
      if (a_local !== expected_a)
        $fatal(
          1,
          "%s A mismatch actual=%h expected=%h",
          label,
          a_local,
          expected_a
        );
      if (b_local !== expected_b)
        $fatal(
          1,
          "%s B mismatch actual=%h expected=%h",
          label,
          b_local,
          expected_b
        );
    end
  endtask

  task automatic clear_buffers;
    begin
      @(negedge clk);
      clear = 1'b1;
      a_write_valid = 1'b0;
      b_write_valid = 1'b0;
      expected_a = '0;
      expected_b = '0;
      @(posedge clk);
      #1;
      check_outputs("clear");
      clear = 1'b0;
    end
  endtask

  task automatic write_a(
    input integer row,
    input integer k,
    input logic [15:0] data
  );
    logic [A_LOCAL_INDEX_W-1:0] slot;
    begin
      @(negedge clk);
      a_write_valid = 1'b1;
      a_write_row = ROW_INDEX_W'(row);
      a_write_k = 2'(k);
      a_write_data = data;
      slot = A_LOCAL_INDEX_W'((row * 4 + k) * 16);
      case (k)
        0: expected_a[slot +: 16] = data;
        1: expected_a[slot +: 16] = {8'd0, data[7:0]};
        default: expected_a[slot +: 16] = {12'd0, data[3:0]};
      endcase
      @(posedge clk);
      #1;
      a_write_valid = 1'b0;
      check_outputs("A write");
    end
  endtask

  task automatic write_b(
    input integer k,
    input integer col,
    input logic [15:0] data
  );
    logic [B_LOCAL_INDEX_W-1:0] slot;
    begin
      @(negedge clk);
      b_write_valid = 1'b1;
      b_write_k = 2'(k);
      b_write_col = B_COL_INDEX_W'(col);
      b_write_data = data;
      slot = B_LOCAL_INDEX_W'(
        (k * B_COL_COUNT + col) * 16
      );
      if (k == 0 && col < GROUP_COUNT)
        expected_b[slot +: 16] = data;
      else if (k < 2 && col < GROUP_COUNT * 2)
        expected_b[slot +: 16] = {8'd0, data[7:0]};
      else
        expected_b[slot +: 16] = {12'd0, data[3:0]};
      @(posedge clk);
      #1;
      b_write_valid = 1'b0;
      check_outputs("B write");
    end
  endtask

  integer row;
  integer k;
  integer col;
  initial begin
    clear = 1'b0;
    a_write_valid = 1'b0;
    a_write_row = '0;
    a_write_k = 2'd0;
    a_write_data = 16'd0;
    b_write_valid = 1'b0;
    b_write_k = 2'd0;
    b_write_col = '0;
    b_write_data = 16'd0;
    expected_a = '0;
    expected_b = '0;

    clear_buffers();

    for (row = 0; row < GROUP_COUNT; row++)
      for (k = 0; k < 4; k++)
        write_a(
          row,
          k,
          16'h8100 ^ 16'(row * 16 + k * 3)
        );

    for (k = 0; k < 4; k++)
      for (col = 0; col < B_COL_COUNT; col++)
        write_b(
          k,
          col,
          16'h4200 ^ 16'(k * 256 + col * 5)
        );

    write_a(
      GROUP_COUNT - 1,
      1,
      16'h55a6
    );
    write_b(
      0,
      GROUP_COUNT,
      16'he35c
    );
    write_b(
      3,
      B_COL_COUNT - 1,
      16'hffe9
    );

    clear_buffers();
    $display(
      "tb_npu_matrix_outer_operand_buffer PASS rows=%0d cols=%0d",
      BASE_MUL_ROWS,
      BASE_MUL_COLS
    );
    $finish;
  end

endmodule
