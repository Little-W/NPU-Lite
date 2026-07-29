`timescale 1ns/1ps

module tb_npu_matrix_outer_address_gen;

  import npu_engine_pkg::*;

  localparam int EV_TILE_START = 0;
  localparam int EV_TILE_COL = 1;
  localparam int EV_TILE_ROW = 2;
  localparam int EV_STEP_START = 3;
  localparam int EV_PE_ACCEPT = 4;
  localparam int EV_NEXT_K_BLOCK = 5;
  localparam int EV_A_NEXT_K = 6;
  localparam int EV_A_NEXT_ROW = 7;
  localparam int EV_B_NEXT_COL = 8;
  localparam int EV_B_NEXT_K = 9;
  localparam int EV_C_NEXT_COL = 10;
  localparam int EV_C_NEXT_ROW = 11;

  logic clk;
  logic reset_n;
  logic [1:0] dtype;
  logic [1:0] c_dtype;
  logic [2:0] row_parallel;
  logic [4:0] col_span;
  logic first_tile;
  logic tile_start;
  logic tile_col_advance;
  logic tile_row_advance;
  logic step_start;
  logic pe_step_accept;
  logic next_k_block;
  logic a_next_k;
  logic a_next_row;
  logic b_next_col;
  logic b_next_k;
  logic c_next_col;
  logic c_next_row;
  logic [5:0] row_base;
  logic [5:0] col_base;
  logic [1:0] output_row;
  logic [3:0] output_col;
  logic [31:0] lda_bytes;
  logic [31:0] ldc_bytes;
  logic [31:0] b_n_tiles;
  logic [63:0] a_base;
  logic [63:0] b_base;
  logic [63:0] c_base;
  logic [63:0] a_beat_addr;
  logic [2:0] a_byte_lane;
  logic a_high_nibble;
  logic [63:0] b_beat_addr;
  logic [2:0] b_byte_lane;
  logic b_high_nibble;
  logic [63:0] c_beat_addr;
  logic [2:0] c_byte_lane;
  logic c_high_nibble;
  logic [11:0] psum_addr;

  longint unsigned ref_row_base;
  longint unsigned ref_col_base;
  longint unsigned ref_step_k;
  longint unsigned ref_load_k;
  longint unsigned ref_a_row;
  longint unsigned ref_a_k;
  longint unsigned ref_b_k;
  longint unsigned ref_b_col;
  longint unsigned ref_c_row;
  longint unsigned ref_c_col;

  npu_matrix_outer_address_gen #(
    .BASE_MUL_ROWS(8),
    .BASE_MUL_COLS(8)
  ) dut (
    .clk_i(clk),
    .reset_n(reset_n),
    .dtype_i(dtype),
    .c_dtype_i(c_dtype),
    .row_parallel_i(row_parallel),
    .col_span_i(col_span),
    .first_tile_i(first_tile),
    .tile_start_i(tile_start),
    .tile_col_advance_i(tile_col_advance),
    .tile_row_advance_i(tile_row_advance),
    .step_start_i(step_start),
    .pe_step_accept_i(pe_step_accept),
    .next_k_block_i(next_k_block),
    .a_next_k_i(a_next_k),
    .a_next_row_i(a_next_row),
    .b_next_col_i(b_next_col),
    .b_next_k_i(b_next_k),
    .c_next_col_i(c_next_col),
    .c_next_row_i(c_next_row),
    .row_base_i(row_base),
    .col_base_i(col_base),
    .output_row_i(output_row),
    .output_col_i(output_col),
    .lda_bytes_i(lda_bytes),
    .ldc_bytes_i(ldc_bytes),
    .b_n_tiles_i(b_n_tiles),
    .a_base_i(a_base),
    .b_base_i(b_base),
    .c_base_i(c_base),
    .a_beat_addr_o(a_beat_addr),
    .a_byte_lane_o(a_byte_lane),
    .a_high_nibble_o(a_high_nibble),
    .b_beat_addr_o(b_beat_addr),
    .b_byte_lane_o(b_byte_lane),
    .b_high_nibble_o(b_high_nibble),
    .c_beat_addr_o(c_beat_addr),
    .c_byte_lane_o(c_byte_lane),
    .c_high_nibble_o(c_high_nibble),
    .psum_addr_o(psum_addr)
  );

  always #5 clk = ~clk;

  function automatic integer element_half_count(
    input logic [1:0] value_dtype
  );
    case (value_dtype)
      NPU_DTYPE_INT4: return 1;
      NPU_DTYPE_INT8: return 2;
      NPU_DTYPE_INT16: return 4;
      default: return 8;
    endcase
  endfunction

  function automatic longint unsigned step_element_count(
    input logic [1:0] value_dtype
  );
    case (value_dtype)
      NPU_DTYPE_INT4: return 64'd4;
      NPU_DTYPE_INT8: return 64'd2;
      default: return 64'd1;
    endcase
  endfunction

  function automatic logic [64:0] reference_a_half;
    longint unsigned value;
    begin
      value =
        a_base * 2 +
        (ref_row_base + ref_a_row) * lda_bytes * 2 +
        (ref_load_k + ref_a_k) * element_half_count(dtype);
      return {1'b0, value};
    end
  endfunction

  function automatic logic [64:0] reference_b_half;
    longint unsigned global_k;
    longint unsigned global_col;
    longint unsigned element_index;
    longint unsigned value;
    begin
      global_k = ref_load_k + ref_b_k;
      global_col = ref_col_base + ref_b_col;
      element_index =
        (((global_k >> 4) * b_n_tiles +
          (global_col >> 3)) << 7) +
        ((global_k & 15) << 3) +
        (global_col & 7);
      value =
        b_base * 2 +
        element_index * element_half_count(dtype);
      return {1'b0, value};
    end
  endfunction

  function automatic logic [64:0] reference_c_half;
    longint unsigned value;
    begin
      value =
        c_base * 2 +
        (ref_row_base + ref_c_row) * ldc_bytes * 2 +
        (ref_col_base + ref_c_col) *
          element_half_count(c_dtype);
      return {1'b0, value};
    end
  endfunction

  task automatic drive_event(input integer event_id);
    begin
      @(negedge clk);
      case (event_id)
        EV_TILE_START: tile_start = 1'b1;
        EV_TILE_COL: tile_col_advance = 1'b1;
        EV_TILE_ROW: tile_row_advance = 1'b1;
        EV_STEP_START: step_start = 1'b1;
        EV_PE_ACCEPT: pe_step_accept = 1'b1;
        EV_NEXT_K_BLOCK: next_k_block = 1'b1;
        EV_A_NEXT_K: a_next_k = 1'b1;
        EV_A_NEXT_ROW: a_next_row = 1'b1;
        EV_B_NEXT_COL: b_next_col = 1'b1;
        EV_B_NEXT_K: b_next_k = 1'b1;
        EV_C_NEXT_COL: c_next_col = 1'b1;
        default: c_next_row = 1'b1;
      endcase
      @(posedge clk);
      #1;
      tile_start = 1'b0;
      tile_col_advance = 1'b0;
      tile_row_advance = 1'b0;
      step_start = 1'b0;
      pe_step_accept = 1'b0;
      next_k_block = 1'b0;
      a_next_k = 1'b0;
      a_next_row = 1'b0;
      b_next_col = 1'b0;
      b_next_k = 1'b0;
      c_next_col = 1'b0;
      c_next_row = 1'b0;
    end
  endtask

  task automatic expect_one(
    input logic [63:0] got_beat,
    input logic [2:0] got_lane,
    input logic got_high,
    input logic [64:0] expected_half,
    input logic nibble_enabled,
    input string test_name
  );
    logic [63:0] expected_beat;
    logic [2:0] expected_lane;
    logic expected_high;
    begin
      expected_beat = {expected_half[64:4], 3'b000};
      expected_lane = expected_half[3:1];
      expected_high = nibble_enabled && expected_half[0];
      if (
        got_beat !== expected_beat ||
        got_lane !== expected_lane ||
        got_high !== expected_high
      )
        $fatal(
          1,
          "%s got=%h/%0d/%0b expected=%h/%0d/%0b half=%h",
          test_name,
          got_beat,
          got_lane,
          got_high,
          expected_beat,
          expected_lane,
          expected_high,
          expected_half
        );
    end
  endtask

  task automatic expect_all(input string test_name);
    logic [5:0] expected_psum_row;
    logic [5:0] expected_psum_col;
    begin
      #1;
      expect_one(
        a_beat_addr,
        a_byte_lane,
        a_high_nibble,
        reference_a_half(),
        dtype == NPU_DTYPE_INT4,
        {test_name, " A"}
      );
      expect_one(
        b_beat_addr,
        b_byte_lane,
        b_high_nibble,
        reference_b_half(),
        dtype == NPU_DTYPE_INT4,
        {test_name, " B"}
      );
      expect_one(
        c_beat_addr,
        c_byte_lane,
        c_high_nibble,
        reference_c_half(),
        c_dtype == NPU_DTYPE_INT4,
        {test_name, " C"}
      );
      expected_psum_row =
        ref_row_base[5:0] + ref_c_row[5:0];
      expected_psum_col =
        ref_col_base[5:0] + ref_c_col[5:0];
      if (
        psum_addr !==
        {expected_psum_row, expected_psum_col}
      )
        $fatal(
          1,
          "%s psum got=%h expected=%h",
          test_name,
          psum_addr,
          {expected_psum_row, expected_psum_col}
        );
    end
  endtask

  task automatic reset_reference;
    begin
      ref_row_base = 0;
      ref_col_base = 0;
      ref_step_k = 0;
      ref_load_k = 0;
      ref_a_row = 0;
      ref_a_k = 0;
      ref_b_k = 0;
      ref_b_col = 0;
      ref_c_row = 0;
      ref_c_col = 0;
      row_base = 6'd0;
      col_base = 6'd0;
      output_row = '0;
      output_col = '0;
    end
  endtask

  task automatic reset_dut;
    begin
      @(negedge clk);
      reset_n = 1'b0;
      repeat (2) @(posedge clk);
      @(negedge clk);
      reset_n = 1'b1;
      first_tile = 1'b1;
      reset_reference();
    end
  endtask

  task automatic start_tile;
    begin
      drive_event(EV_TILE_START);
      ref_step_k = 0;
      ref_load_k = 0;
      ref_a_row = 0;
      ref_a_k = 0;
      ref_b_k = 0;
      ref_b_col = 0;
      ref_c_row = 0;
      ref_c_col = 0;
      output_row = '0;
      output_col = '0;
      expect_all("tile start");
      first_tile = 1'b0;
    end
  endtask

  task automatic start_step;
    begin
      drive_event(EV_STEP_START);
      ref_load_k = ref_step_k;
      ref_a_row = 0;
      ref_a_k = 0;
      ref_b_k = 0;
      ref_b_col = 0;
      expect_all("step start");
    end
  endtask

  task automatic accept_step;
    begin
      drive_event(EV_PE_ACCEPT);
      ref_step_k =
        ref_step_k + step_element_count(dtype);
      expect_all("PE step accepted");
    end
  endtask

  task automatic next_col_tile;
    begin
      drive_event(EV_TILE_COL);
      ref_col_base = ref_col_base + {59'd0, col_span};
      col_base = ref_col_base[5:0];
      start_tile();
    end
  endtask

  task automatic next_row_tile;
    begin
      drive_event(EV_TILE_ROW);
      ref_row_base = ref_row_base + {61'd0, row_parallel};
      ref_col_base = 0;
      row_base = ref_row_base[5:0];
      col_base = 6'd0;
      start_tile();
    end
  endtask

  initial begin
    integer index;

    clk = 1'b0;
    reset_n = 1'b0;
    dtype = NPU_DTYPE_INT4;
    c_dtype = NPU_DTYPE_INT4;
    row_parallel = 3'd1;
    col_span = 5'd16;
    first_tile = 1'b1;
    tile_start = 1'b0;
    tile_col_advance = 1'b0;
    tile_row_advance = 1'b0;
    step_start = 1'b0;
    pe_step_accept = 1'b0;
    next_k_block = 1'b0;
    a_next_k = 1'b0;
    a_next_row = 1'b0;
    b_next_col = 1'b0;
    b_next_k = 1'b0;
    c_next_col = 1'b0;
    c_next_row = 1'b0;
    row_base = 6'd0;
    col_base = 6'd0;
    output_row = '0;
    output_col = '0;
    lda_bytes = 32'd40;
    ldc_bytes = 32'd76;
    b_n_tiles = 32'd3;
    a_base = 64'h1000;
    b_base = 64'h4000;
    c_base = 64'h8000;

    reset_dut();
    start_tile();
    start_step();

    drive_event(EV_A_NEXT_K);
    ref_a_k++;
    expect_all("INT4 A next K");
    drive_event(EV_A_NEXT_ROW);
    ref_a_row++;
    ref_a_k = 0;
    expect_all("INT4 A padded next row");

    for (index = 0; index < 7; index++) begin
      drive_event(EV_B_NEXT_COL);
      ref_b_col++;
      expect_all("INT4 B column 0 through 7");
    end
    drive_event(EV_B_NEXT_COL);
    ref_b_col++;
    expect_all("INT4 B column 7 to 8");
    drive_event(EV_B_NEXT_K);
    ref_b_k++;
    ref_b_col = 0;
    expect_all("INT4 B next K row");

    drive_event(EV_C_NEXT_COL);
    ref_c_col++;
    output_col = ref_c_col[3:0];
    expect_all("INT4 C next column");
    drive_event(EV_C_NEXT_ROW);
    ref_c_row++;
    ref_c_col = 0;
    output_row = ref_c_row[1:0];
    output_col = '0;
    expect_all("INT4 C padded next row");

    for (index = 0; index < 4; index++)
      accept_step();
    drive_event(EV_NEXT_K_BLOCK);
    expect_all("INT4 K block gap");
    start_step();
    expect_all("INT4 K16 start");

    next_col_tile();
    expect_all("INT4 column tile 16");
    row_parallel = 3'd4;
    next_row_tile();
    expect_all("INT4 row tile 4");

    dtype = NPU_DTYPE_INT8;
    c_dtype = NPU_DTYPE_INT16;
    row_parallel = 3'd2;
    col_span = 5'd8;
    b_n_tiles = 32'd2;
    reset_dut();
    start_tile();
    start_step();

    drive_event(EV_A_NEXT_K);
    ref_a_k++;
    expect_all("INT8 A next K");
    for (index = 0; index < 8; index++) begin
      drive_event(EV_B_NEXT_COL);
      ref_b_col++;
    end
    expect_all("INT8 B column 7 to 8");
    for (index = 0; index < 8; index++)
      accept_step();
    drive_event(EV_NEXT_K_BLOCK);
    start_step();
    expect_all("INT8 K16 start");
    drive_event(EV_C_NEXT_COL);
    ref_c_col++;
    output_col = ref_c_col[3:0];
    expect_all("INT16 C next column");
    drive_event(EV_C_NEXT_ROW);
    ref_c_row++;
    ref_c_col = 0;
    output_row = ref_c_row[1:0];
    output_col = '0;
    expect_all("INT16 C padded next row");
    next_col_tile();
    next_row_tile();

    dtype = NPU_DTYPE_INT16;
    c_dtype = NPU_DTYPE_INT32;
    row_parallel = 3'd1;
    col_span = 5'd4;
    b_n_tiles = 32'd4;
    reset_dut();
    start_tile();
    next_col_tile();
    start_step();
    for (index = 0; index < 4; index++) begin
      drive_event(EV_B_NEXT_COL);
      ref_b_col++;
    end
    expect_all("INT16 B phase 4 through next tile");
    for (index = 0; index < 16; index++)
      accept_step();
    drive_event(EV_NEXT_K_BLOCK);
    start_step();
    expect_all("INT16 K16 start");
    drive_event(EV_C_NEXT_COL);
    ref_c_col++;
    output_col = ref_c_col[3:0];
    expect_all("INT32 C next column");
    drive_event(EV_C_NEXT_ROW);
    ref_c_row++;
    ref_c_col = 0;
    output_row = ref_c_row[1:0];
    output_col = '0;
    expect_all("INT32 C padded next row");

    repeat (3) begin
      @(posedge clk);
      #1;
      expect_all("idle address hold");
    end

    a_base = 64'h0010_0000;
    b_base = 64'h0010_0080;
    c_base = 64'h0010_0100;
    reset_dut();
    start_tile();
    expect_all("base outside L1 range");

    a_base = 64'h000f_fff8;
    b_base = 64'h000f_ff80;
    c_base = 64'h000f_fffc;
    reset_dut();
    start_tile();
    drive_event(EV_C_NEXT_COL);
    ref_c_col++;
    output_col = ref_c_col[3:0];
    expect_all("C cursor reaches L1 limit");

    $display("tb_npu_matrix_outer_address_gen PASS");
    $finish;
  end

endmodule
