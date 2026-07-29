module npu_matrix_outer_address_gen #(
  parameter int unsigned BASE_MUL_ROWS = 16,
  parameter int unsigned BASE_MUL_COLS = 16,
  localparam int unsigned GROUP_COUNT =
    (BASE_MUL_ROWS / 4) * (BASE_MUL_COLS / 4),
  localparam int unsigned GROUP_INDEX_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT),
  localparam int unsigned ROW_COUNT_W =
    (GROUP_COUNT <= 1) ? 1 : $clog2(GROUP_COUNT + 1),
  localparam int unsigned COL_COUNT = GROUP_COUNT * 4,
  localparam int unsigned COL_INDEX_W =
    (COL_COUNT <= 1) ? 1 : $clog2(COL_COUNT),
  localparam int unsigned COL_COUNT_W =
    (COL_COUNT <= 1) ? 1 : $clog2(COL_COUNT + 1)
) (
  input  logic         clk_i,
  input  logic         reset_n,

  input  logic [1:0]   dtype_i,
  input  logic [1:0]   c_dtype_i,
  input  logic [ROW_COUNT_W-1:0] row_parallel_i,
  input  logic [COL_COUNT_W-1:0] col_span_i,

  input  logic         first_tile_i,
  input  logic         tile_start_i,
  input  logic         tile_col_advance_i,
  input  logic         tile_row_advance_i,
  input  logic         step_start_i,
  input  logic         pe_step_accept_i,
  input  logic         next_k_block_i,
  input  logic         a_next_k_i,
  input  logic         a_next_row_i,
  input  logic         b_next_col_i,
  input  logic         b_next_k_i,
  input  logic         c_next_col_i,
  input  logic         c_next_row_i,

  input  logic [5:0]   row_base_i,
  input  logic [5:0]   col_base_i,
  input  logic [GROUP_INDEX_W-1:0] output_row_i,
  input  logic [COL_INDEX_W-1:0] output_col_i,

  input  logic [31:0]  lda_bytes_i,
  input  logic [31:0]  ldc_bytes_i,
  input  logic [31:0]  b_n_tiles_i,
  input  logic [63:0]  a_base_i,
  input  logic [63:0]  b_base_i,
  input  logic [63:0]  c_base_i,

  output logic [63:0]  a_beat_addr_o,
  output logic [2:0]   a_byte_lane_o,
  output logic         a_high_nibble_o,

  output logic [63:0]  b_beat_addr_o,
  output logic [2:0]   b_byte_lane_o,
  output logic         b_high_nibble_o,

  output logic [63:0]  c_beat_addr_o,
  output logic [2:0]   c_byte_lane_o,
  output logic         c_high_nibble_o,
  output logic [11:0]  psum_addr_o
);

  import npu_engine_pkg::*;

  initial begin : check_address_parameters
    if (GROUP_COUNT < 4 || GROUP_COUNT > 16)
      $fatal(1, "Outer address generator supports 4 to 16 groups");
    if ((GROUP_COUNT & (GROUP_COUNT - 1)) != 0)
      $fatal(1, "Outer address group count must be a power of 2");
  end

  /*
   * L1 has a 20-bit byte address.  Address cursors use half-byte units
   * and retain one sticky invalid bit:
   *
   *   cursor[0]    : low/high nibble
   *   cursor[3:1]  : byte position in one 64-bit L1 beat
   *   cursor[20:4] : aligned L1 beat address
   *   cursor[21]   : address exceeded the L1 address range
   *
   * INT4, INT8, and INT16 input elements advance by 1, 2, and 4
   * half-bytes.  INT32 output elements advance by 8 half-bytes.
   */
  typedef logic [21:0] l1_half_cursor_t;

  function automatic l1_half_cursor_t cursor_from_byte_addr(
    input logic [63:0] byte_addr
  );
    l1_half_cursor_t result;
    begin
      result[20:0] = {byte_addr[19:0], 1'b0};
      result[21] = |byte_addr[63:20];
      return result;
    end
  endfunction

  function automatic l1_half_cursor_t cursor_add(
    input l1_half_cursor_t base,
    input logic [40:0] delta
  );
    logic [21:0] low_sum;
    l1_half_cursor_t result;
    begin
      low_sum = {1'b0, base[20:0]} + {1'b0, delta[20:0]};
      result[20:0] = low_sum[20:0];
      result[21] =
        base[21] || (|delta[40:21]) || low_sum[21];
      return result;
    end
  endfunction

  l1_half_cursor_t a_matrix_row0_q;
  l1_half_cursor_t a_step_row0_q;
  l1_half_cursor_t a_load_row_start_q;
  l1_half_cursor_t a_cursor_q;

  l1_half_cursor_t b_tile_origin_q;
  l1_half_cursor_t b_step_row0_q;
  l1_half_cursor_t b_load_row_start_q;
  l1_half_cursor_t b_cursor_q;
  logic [2:0]  b_tile_col_phase_q;
  logic [2:0]  b_load_col_phase_q;

  l1_half_cursor_t c_matrix_row0_q;
  l1_half_cursor_t c_tile_origin_q;
  l1_half_cursor_t c_output_row_start_q;
  l1_half_cursor_t c_cursor_q;

  wire [40:0] lda_half = {8'd0, lda_bytes_i, 1'b0};
  wire [40:0] ldc_half = {8'd0, ldc_bytes_i, 1'b0};

  logic [40:0] a_element_step;
  logic [40:0] c_element_step;
  logic [40:0] a_row_tile_step;
  logic [40:0] c_row_tile_step;
  logic [40:0] b_k_row_step;
  logic [40:0] b_col_step;
  logic [40:0] b_k_block_skip;
  logic [40:0] b_col_tile_step;
  logic [40:0] c_col_tile_step;

  logic [7:0] b_col_phase_sum;
  logic [4:0] b_col_tile_crossings;
  logic [10:0] b_col_tile_elements;
  logic [40:0] b_tile_count_minus_one;

  always_comb begin
    b_col_phase_sum =
      {5'd0, b_tile_col_phase_q} +
      {{(8-COL_COUNT_W){1'b0}}, col_span_i};
    b_col_tile_crossings = b_col_phase_sum[7:3];
    b_col_tile_elements =
      {{(11-COL_COUNT_W){1'b0}}, col_span_i} +
      ({6'd0, b_col_tile_crossings} << 7) -
      ({6'd0, b_col_tile_crossings} << 3);

    case (dtype_i)
      NPU_DTYPE_INT4: begin
        a_element_step = 41'd1;
        b_k_row_step = 41'd8;
        b_col_step =
          b_load_col_phase_q == 3'd7 ? 41'd121 : 41'd1;
      end
      NPU_DTYPE_INT8: begin
        a_element_step = 41'd2;
        b_k_row_step = 41'd16;
        b_col_step =
          b_load_col_phase_q == 3'd7 ? 41'd242 : 41'd2;
      end
      default: begin
        a_element_step = 41'd4;
        b_k_row_step = 41'd32;
        b_col_step =
          b_load_col_phase_q == 3'd7 ? 41'd484 : 41'd4;
      end
    endcase

    case (c_dtype_i)
      NPU_DTYPE_INT4:
        c_element_step = 41'd1;
      NPU_DTYPE_INT8:
        c_element_step = 41'd2;
      NPU_DTYPE_INT16:
        c_element_step = 41'd4;
      default:
        c_element_step = 41'd8;
    endcase

    case (int'(row_parallel_i))
      1: begin
        a_row_tile_step = lda_half;
        c_row_tile_step = ldc_half;
      end
      2: begin
        a_row_tile_step = lda_half << 1;
        c_row_tile_step = ldc_half << 1;
      end
      4: begin
        a_row_tile_step = lda_half << 2;
        c_row_tile_step = ldc_half << 2;
      end
      8: begin
        a_row_tile_step = lda_half << 3;
        c_row_tile_step = ldc_half << 3;
      end
      default: begin
        a_row_tile_step = lda_half << 4;
        c_row_tile_step = ldc_half << 4;
      end
    endcase

    case (dtype_i)
      NPU_DTYPE_INT4:
        b_col_tile_step = {30'd0, b_col_tile_elements};
      NPU_DTYPE_INT8:
        b_col_tile_step =
          {30'd0, b_col_tile_elements} << 1;
      default:
        b_col_tile_step =
          {30'd0, b_col_tile_elements} << 2;
    endcase

    case (c_dtype_i)
      NPU_DTYPE_INT4:
        c_col_tile_step =
          {{(41-COL_COUNT_W){1'b0}}, col_span_i};
      NPU_DTYPE_INT8:
        c_col_tile_step =
          {{(41-COL_COUNT_W){1'b0}}, col_span_i} << 1;
      NPU_DTYPE_INT16:
        c_col_tile_step =
          {{(41-COL_COUNT_W){1'b0}}, col_span_i} << 2;
      default:
        c_col_tile_step =
          {{(41-COL_COUNT_W){1'b0}}, col_span_i} << 3;
    endcase

    if (b_n_tiles_i == 0)
      b_tile_count_minus_one = 41'd0;
    else
      b_tile_count_minus_one = {
        9'd0,
        b_n_tiles_i - 1'b1
      };

    case (dtype_i)
      NPU_DTYPE_INT4:
        b_k_block_skip = b_tile_count_minus_one << 7;
      NPU_DTYPE_INT8:
        b_k_block_skip = b_tile_count_minus_one << 8;
      default:
        b_k_block_skip = b_tile_count_minus_one << 9;
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      a_matrix_row0_q <= 22'd0;
      a_step_row0_q <= 22'd0;
      a_load_row_start_q <= 22'd0;
      a_cursor_q <= 22'd0;
      b_tile_origin_q <= 22'd0;
      b_step_row0_q <= 22'd0;
      b_load_row_start_q <= 22'd0;
      b_cursor_q <= 22'd0;
      b_tile_col_phase_q <= 3'd0;
      b_load_col_phase_q <= 3'd0;
      c_matrix_row0_q <= 22'd0;
      c_tile_origin_q <= 22'd0;
      c_output_row_start_q <= 22'd0;
      c_cursor_q <= 22'd0;
    end else begin
      if (tile_col_advance_i) begin
        b_tile_origin_q <=
          cursor_add(b_tile_origin_q, b_col_tile_step);
        b_tile_col_phase_q <= b_col_phase_sum[2:0];
        c_tile_origin_q <=
          cursor_add(c_tile_origin_q, c_col_tile_step);
      end

      if (tile_row_advance_i) begin
        a_matrix_row0_q <=
          cursor_add(a_matrix_row0_q, a_row_tile_step);
        b_tile_origin_q <= cursor_from_byte_addr(b_base_i);
        b_tile_col_phase_q <= 3'd0;
        c_matrix_row0_q <=
          cursor_add(c_matrix_row0_q, c_row_tile_step);
        c_tile_origin_q <=
          cursor_add(c_matrix_row0_q, c_row_tile_step);
      end

      if (tile_start_i) begin
        if (first_tile_i) begin
          a_matrix_row0_q <= cursor_from_byte_addr(a_base_i);
          a_step_row0_q <= cursor_from_byte_addr(a_base_i);
          a_load_row_start_q <= cursor_from_byte_addr(a_base_i);
          a_cursor_q <= cursor_from_byte_addr(a_base_i);
          b_tile_origin_q <= cursor_from_byte_addr(b_base_i);
          b_step_row0_q <= cursor_from_byte_addr(b_base_i);
          b_load_row_start_q <= cursor_from_byte_addr(b_base_i);
          b_cursor_q <= cursor_from_byte_addr(b_base_i);
          b_tile_col_phase_q <= 3'd0;
          b_load_col_phase_q <= 3'd0;
          c_matrix_row0_q <= cursor_from_byte_addr(c_base_i);
          c_tile_origin_q <= cursor_from_byte_addr(c_base_i);
          c_output_row_start_q <= cursor_from_byte_addr(c_base_i);
          c_cursor_q <= cursor_from_byte_addr(c_base_i);
        end else begin
          a_step_row0_q <= a_matrix_row0_q;
          a_load_row_start_q <= a_matrix_row0_q;
          a_cursor_q <= a_matrix_row0_q;
          b_step_row0_q <= b_tile_origin_q;
          b_load_row_start_q <= b_tile_origin_q;
          b_cursor_q <= b_tile_origin_q;
          b_load_col_phase_q <= b_tile_col_phase_q;
          c_output_row_start_q <= c_tile_origin_q;
          c_cursor_q <= c_tile_origin_q;
        end
      end

      if (step_start_i) begin
        a_load_row_start_q <= a_step_row0_q;
        a_cursor_q <= a_step_row0_q;
        b_load_row_start_q <= b_step_row0_q;
        b_cursor_q <= b_step_row0_q;
        b_load_col_phase_q <= b_tile_col_phase_q;
      end

      if (pe_step_accept_i) begin
        a_step_row0_q <= cursor_add(a_step_row0_q, 41'd4);
        b_step_row0_q <= cursor_add(b_step_row0_q, 41'd32);
      end

      if (next_k_block_i)
        b_step_row0_q <=
          cursor_add(b_step_row0_q, b_k_block_skip);

      if (a_next_k_i)
        a_cursor_q <= cursor_add(a_cursor_q, a_element_step);
      else if (a_next_row_i) begin
        a_load_row_start_q <=
          cursor_add(a_load_row_start_q, lda_half);
        a_cursor_q <= cursor_add(a_load_row_start_q, lda_half);
      end

      if (b_next_col_i) begin
        b_cursor_q <= cursor_add(b_cursor_q, b_col_step);
        b_load_col_phase_q <=
          b_load_col_phase_q + 1'b1;
      end else if (b_next_k_i) begin
        b_load_row_start_q <=
          cursor_add(b_load_row_start_q, b_k_row_step);
        b_cursor_q <=
          cursor_add(b_load_row_start_q, b_k_row_step);
        b_load_col_phase_q <= b_tile_col_phase_q;
      end

      if (c_next_col_i)
        c_cursor_q <= cursor_add(c_cursor_q, c_element_step);
      else if (c_next_row_i) begin
        c_output_row_start_q <=
          cursor_add(c_output_row_start_q, ldc_half);
        c_cursor_q <= cursor_add(c_output_row_start_q, ldc_half);
      end
    end
  end

  assign a_beat_addr_o = {
    43'd0, a_cursor_q[21], a_cursor_q[20:4], 3'b000
  };
  assign a_byte_lane_o = a_cursor_q[3:1];
  assign a_high_nibble_o =
    dtype_i == NPU_DTYPE_INT4 && a_cursor_q[0];

  assign b_beat_addr_o = {
    43'd0, b_cursor_q[21], b_cursor_q[20:4], 3'b000
  };
  assign b_byte_lane_o = b_cursor_q[3:1];
  assign b_high_nibble_o =
    dtype_i == NPU_DTYPE_INT4 && b_cursor_q[0];

  assign c_beat_addr_o = {
    43'd0, c_cursor_q[21], c_cursor_q[20:4], 3'b000
  };
  assign c_byte_lane_o = c_cursor_q[3:1];
  assign c_high_nibble_o =
    c_dtype_i == NPU_DTYPE_INT4 && c_cursor_q[0];

  assign psum_addr_o = {
    row_base_i +
      {{(6-GROUP_INDEX_W){1'b0}}, output_row_i},
    col_base_i +
      {{(6-COL_INDEX_W){1'b0}}, output_col_i}
  };

endmodule
