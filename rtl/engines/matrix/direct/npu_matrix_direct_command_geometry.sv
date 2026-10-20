/* Decode and validate the already-expanded Direct GEMM command shape. */
module npu_matrix_direct_command_geometry #(
  parameter bit MQR1_REQUANT_ENABLE = 1'b1
) (
  input  logic [7:0]   opcode_i,
  input  logic [31:0]  matrix_m_i,
  input  logic [31:0]  matrix_n_i,
  input  logic [31:0]  matrix_k_i,
  input  logic [1:0]   dtype_a_i,
  input  logic [1:0]   dtype_b_i,
  input  logic         accumulate_c_i,
  input  logic         compact_a_i,
  input  logic         compact_c_i,
  input  logic         q4_block_partials_i,
  input  logic         q6_block_partials_i,
  input  logic         awq_grouped_requant_i,
  input  logic         compact_requant_i,
  input  logic         ultra_compact_requant_i,
  input  logic         requant_enable_i,
  input  logic [20:0]  requant_addr_i,
  output logic [4:0]   matrix_m_o,
  output logic [4:0]   matrix_n_o,
  output logic [12:0]  matrix_k_o,
  output logic [1:0]   dtype_a_o,
  output logic         w4a8_o,
  output logic         w6a8_o,
  output logic         accumulate_c_o,
  output logic         compact_a_o,
  output logic         compact_c_o,
  output logic         q4_block_partials_o,
  output logic         q6_block_partials_o,
  output logic         awq_grouped_requant_o,
  output logic         compact_requant_o,
  output logic         ultra_compact_requant_o,
  output logic         requant_enable_o,
  output logic [20:0]  requant_addr_o,
  output logic         direct_opcode_o,
  output logic         base_valid_o,
  output logic [14:0]  group_count_o,
  output logic [1:0]   topology_o,
  output logic [3:0]   last_a_group_o,
  output logic [1:0]   last_b_group_o
);
  import npu_engine_pkg::*;

  localparam logic [1:0] TOPOLOGY_4X4 = 2'd0;
  localparam logic [1:0] TOPOLOGY_2X8 = 2'd1;
  localparam logic [1:0] TOPOLOGY_1X16 = 2'd2;

  wire [31:0] matrix_m = matrix_m_i;
  wire [31:0] matrix_n = matrix_n_i;
  wire [31:0] matrix_k = matrix_k_i;
  wire [1:0] dtype_a = dtype_a_i;
  wire [1:0] dtype_b = dtype_b_i;
  wire accumulate_c = accumulate_c_i;
  wire compact_a = compact_a_i;
  wire compact_c = compact_c_i;
  wire q4_block_partials = q4_block_partials_i;
  wire q6_block_partials = q6_block_partials_i;
  wire awq_grouped_requant = awq_grouped_requant_i;
  wire compact_requant = compact_requant_i;
  wire ultra_compact_requant = ultra_compact_requant_i;
  wire requant_enable = requant_enable_i;
  wire [20:0] requant_addr = requant_addr_i;
  wire w4a8 = dtype_a == NPU_DTYPE_INT8 && dtype_b == NPU_DTYPE_INT4;
  wire w6a8 = dtype_a == NPU_DTYPE_INT8 && dtype_b == NPU_DTYPE_INT8 &&
              q6_block_partials;
  wire same_dtype = dtype_a == dtype_b &&
    (dtype_a == NPU_DTYPE_INT8 || dtype_a == NPU_DTYPE_INT16);
  wire dtype_supported = same_dtype || w4a8 || w6a8;
  wire k_supported = w4a8 ? matrix_k <= 32'd4864
    : (w6a8 ? matrix_k <= 32'd2048 : 1'b1);
  wire awq_shape_valid = !awq_grouped_requant ||
    (w4a8 && matrix_m == 32'd1 && compact_c && requant_enable &&
     !q4_block_partials && !q6_block_partials &&
     matrix_k >= 32'd256 && matrix_k <= 32'd4864 &&
     matrix_k[6:0] == 7'd0);
  wire dimensions_supported = matrix_m >= 32'd1 && matrix_m <= 32'd16 &&
    matrix_n >= 32'd1 && matrix_n <= 32'd16 && matrix_k != 32'd0;

  always_comb begin
    matrix_m_o = matrix_m[4:0];
    matrix_n_o = matrix_n[4:0];
    matrix_k_o = matrix_k[12:0];
    dtype_a_o = dtype_a;
    w4a8_o = w4a8;
    w6a8_o = w6a8;
    accumulate_c_o = accumulate_c;
    compact_a_o = compact_a;
    compact_c_o = compact_c;
    q4_block_partials_o = q4_block_partials;
    q6_block_partials_o = q6_block_partials;
    awq_grouped_requant_o = awq_grouped_requant;
    compact_requant_o = compact_requant;
    ultra_compact_requant_o = ultra_compact_requant;
    requant_enable_o = requant_enable;
    requant_addr_o = requant_addr;
    direct_opcode_o = opcode_i == NPU_MATRIX_DIRECT_GEMM;
    if (dtype_a == NPU_DTYPE_INT8) begin
      group_count_o = w4a8 ? 15'((matrix_k + 32'd7) >> 3)
                           : 15'((matrix_k + 32'd3) >> 2);
    end else begin
      group_count_o = matrix_k[14:0];
    end

    if (matrix_m == 32'd1) begin
      topology_o = TOPOLOGY_1X16;
      last_a_group_o = 4'd0;
      last_b_group_o = 2'd0;
    end else if (matrix_m == 32'd2) begin
      topology_o = TOPOLOGY_2X8;
      last_a_group_o = 4'd0;
      last_b_group_o = 2'((matrix_n - 1'b1) >> 3);
    end else begin
      topology_o = TOPOLOGY_4X4;
      last_a_group_o = 4'((matrix_m - 1'b1) >> 2);
      last_b_group_o = 2'((matrix_n - 1'b1) >> 2);
    end

    /* The inline decoder has already checked descriptor structure and
     * addresses. This stage checks only the execution shape and supported
     * quantized modes before the controller accepts the task. */
    base_valid_o = direct_opcode_o && dtype_supported &&
      dimensions_supported && k_supported &&
      (!requant_enable || MQR1_REQUANT_ENABLE) && awq_shape_valid &&
      (!compact_c || matrix_m == 32'd1) &&
      (!q4_block_partials ||
       (w4a8 && matrix_m == 32'd1 && compact_c && !accumulate_c)) &&
      (!q6_block_partials ||
       (w6a8 && !w4a8 && matrix_m == 32'd1 && compact_c &&
        !accumulate_c && !q4_block_partials)) &&
      (!requant_enable ||
       (w4a8 && matrix_m == 32'd1 && compact_c &&
        !q4_block_partials && !q6_block_partials &&
        requant_addr[2:0] == 3'd0)) &&
      (!compact_requant || (w4a8 && requant_enable)) &&
      (!ultra_compact_requant || compact_requant);
  end
endmodule
