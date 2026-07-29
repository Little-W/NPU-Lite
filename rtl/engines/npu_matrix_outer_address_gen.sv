module npu_matrix_outer_address_gen (
  input  logic [1:0]  dtype_i,
  input  logic [1:0]  c_dtype_i,

  input  logic [31:0] row_base_i,
  input  logic [31:0] col_base_i,
  input  logic [31:0] k_block_base_i,
  input  logic [4:0]  k_step_i,

  input  logic [2:0]  a_load_row_i,
  input  logic [2:0]  a_load_k_i,
  input  logic [2:0]  b_load_k_i,
  input  logic [4:0]  b_load_col_i,
  input  logic [2:0]  output_row_i,
  input  logic [4:0]  output_col_i,

  input  logic [31:0] lda_bytes_i,
  input  logic [31:0] ldc_bytes_i,
  input  logic [31:0] b_n_tiles_i,
  input  logic [63:0] a_base_i,
  input  logic [63:0] b_base_i,
  input  logic [63:0] c_base_i,

  output logic [63:0] a_beat_addr_o,
  output logic [2:0]  a_byte_lane_o,
  output logic        a_high_nibble_o,

  output logic [63:0] b_beat_addr_o,
  output logic [2:0]  b_byte_lane_o,
  output logic        b_high_nibble_o,

  output logic [63:0] c_beat_addr_o,
  output logic [2:0]  c_byte_lane_o,
  output logic        c_high_nibble_o,
  output logic [11:0] psum_addr_o
);

  import npu_engine_pkg::*;

  logic [63:0] a_row_offset;
  logic [63:0] a_element_offset;
  logic [63:0] a_element_addr;
  logic [63:0] b_element_offset;
  logic [63:0] b_element_index;
  logic [63:0] b_element_addr;
  logic [63:0] c_element_offset;
  logic [63:0] c_element_addr;
  logic [31:0] global_a_row;
  logic [31:0] global_a_k;
  logic [31:0] global_b_k;
  logic [31:0] global_b_col;
  logic [31:0] global_c_row;
  logic [31:0] global_c_col;

  always_comb begin
    global_a_row =
      row_base_i + {29'd0, a_load_row_i};
    global_a_k =
      k_block_base_i + {27'd0, k_step_i} +
      {29'd0, a_load_k_i};
    a_row_offset =
      {32'd0, global_a_row} * {32'd0, lda_bytes_i};
    case (dtype_i)
      NPU_DTYPE_INT4:
        a_element_offset = {33'd0, global_a_k[31:1]};
      NPU_DTYPE_INT8:
        a_element_offset = {32'd0, global_a_k};
      default:
        a_element_offset = {31'd0, global_a_k, 1'b0};
    endcase
    a_element_addr =
      a_base_i + a_row_offset + a_element_offset;
    a_beat_addr_o = {a_element_addr[63:3], 3'b000};
    a_byte_lane_o = a_element_addr[2:0];
    a_high_nibble_o =
      dtype_i == NPU_DTYPE_INT4 && global_a_k[0];

    global_b_k =
      k_block_base_i + {27'd0, k_step_i} +
      {29'd0, b_load_k_i};
    global_b_col =
      col_base_i + {27'd0, b_load_col_i};
    b_element_index =
      (
        (
          (
            {32'd0, global_b_k[31:4]} *
            {32'd0, b_n_tiles_i}
          ) +
          {35'd0, global_b_col[31:3]}
        ) << 7
      ) +
      {57'd0, global_b_k[3:0], 3'b000} +
      {61'd0, global_b_col[2:0]};
    case (dtype_i)
      NPU_DTYPE_INT4:
        b_element_offset = b_element_index >> 1;
      NPU_DTYPE_INT8:
        b_element_offset = b_element_index;
      default:
        b_element_offset = b_element_index << 1;
    endcase
    b_element_addr = b_base_i + b_element_offset;
    b_beat_addr_o = {b_element_addr[63:3], 3'b000};
    b_byte_lane_o = b_element_addr[2:0];
    b_high_nibble_o =
      dtype_i == NPU_DTYPE_INT4 && b_element_index[0];

    global_c_row =
      row_base_i + {29'd0, output_row_i};
    global_c_col =
      col_base_i + {27'd0, output_col_i};
    case (c_dtype_i)
      NPU_DTYPE_INT4:
        c_element_offset = {33'd0, global_c_col[31:1]};
      NPU_DTYPE_INT8:
        c_element_offset = {32'd0, global_c_col};
      NPU_DTYPE_INT16:
        c_element_offset = {31'd0, global_c_col, 1'b0};
      default:
        c_element_offset = {30'd0, global_c_col, 2'b00};
    endcase
    c_element_addr =
      c_base_i +
      (
        {32'd0, global_c_row} *
        {32'd0, ldc_bytes_i}
      ) +
      c_element_offset;
    c_beat_addr_o = {c_element_addr[63:3], 3'b000};
    c_byte_lane_o = c_element_addr[2:0];
    c_high_nibble_o =
      c_dtype_i == NPU_DTYPE_INT4 && global_c_col[0];
    psum_addr_o = {
      global_c_row[5:0],
      global_c_col[5:0]
    };
  end

endmodule
