/* Direct GEMM 命令的已校验配置寄存器。 */
module npu_matrix_direct_command_config (
  input  logic clk_i,
  input  logic reset_n,
  /* 仅在空闲态接收新命令时锁存一次配置。 */
  input  logic capture_i,
  /* C tile 的 L1 基地址。 */
  input  logic [20:0] c_tile_base_i,
  /* 几何校验结果和已解码的尺寸/量化模式。 */
  input  logic base_valid_i,
  input  logic [4:0] matrix_m_i,
  input  logic [4:0] matrix_n_i,
  input  logic [12:0] matrix_k_i,
  input  logic [1:0] dtype_a_i,
  input  logic w4a8_i,
  input  logic w6a8_i,
  input  logic [1:0] topology_i,
  input  logic [3:0] last_a_group_i,
  input  logic [1:0] last_b_group_i,
  input  logic compact_a_i,
  input  logic compact_c_i,
  input  logic q4_block_partials_i,
  input  logic q6_block_partials_i,
  input  logic awq_grouped_requant_i,
  input  logic compact_requant_i,
  input  logic ultra_compact_requant_i,
  input  logic requant_enable_i,
  input  logic [14:0] group_count_i,
  input  logic result_only_i,
  /* 供后续状态机使用的命令配置寄存器。 */
  output logic base_valid_o,
  output logic [1:0] dtype_o,
  output logic w4a8_o,
  output logic w6a8_o,
  output logic [1:0] topology_o,
  output logic [4:0] logical_m_o,
  output logic [4:0] logical_n_o,
  output logic compact_a_o,
  output logic compact_c_o,
  output logic q4_block_partials_o,
  output logic q6_block_partials_o,
  output logic awq_grouped_requant_o,
  output logic compact_requant_o,
  output logic ultra_compact_requant_o,
  output logic [5:0] awq_group_count_o,
  output logic requant_enable_o,
  output logic [12:0] logical_k_o,
  output logic [7:0] compact_a_group_bytes_o,
  output logic [14:0] group_count_o,
  output logic [3:0] last_a_group_o,
  output logic [1:0] last_b_group_o,
  output logic result_only_o,
  output logic [20:0] c_tile_base_o
);

  import npu_engine_pkg::*;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      base_valid_o <= 1'b0;
      dtype_o <= NPU_DTYPE_INT8;
      w4a8_o <= 1'b0;
      w6a8_o <= 1'b0;
      topology_o <= 2'd0;
      logical_m_o <= 5'd16;
      logical_n_o <= 5'd16;
      compact_a_o <= 1'b0;
      compact_c_o <= 1'b0;
      q4_block_partials_o <= 1'b0;
      q6_block_partials_o <= 1'b0;
      awq_grouped_requant_o <= 1'b0;
      compact_requant_o <= 1'b0;
      ultra_compact_requant_o <= 1'b0;
      awq_group_count_o <= 6'd1;
      requant_enable_o <= 1'b0;
      logical_k_o <= 13'd0;
      compact_a_group_bytes_o <= 8'd128;
      group_count_o <= 15'd0;
      last_a_group_o <= 4'd3;
      last_b_group_o <= 2'd3;
      result_only_o <= 1'b0;
      c_tile_base_o <= 21'd0;
    end else if (capture_i) begin
      base_valid_o <= base_valid_i;
      dtype_o <= dtype_a_i;
      w4a8_o <= w4a8_i;
      w6a8_o <= w6a8_i;
      topology_o <= topology_i;
      logical_m_o <= matrix_m_i;
      logical_n_o <= matrix_n_i;
      last_a_group_o <= last_a_group_i;
      last_b_group_o <= last_b_group_i;
      compact_a_o <= compact_a_i;
      compact_c_o <= compact_c_i;
      q4_block_partials_o <= q4_block_partials_i;
      q6_block_partials_o <= q6_block_partials_i;
      awq_grouped_requant_o <= awq_grouped_requant_i;
      compact_requant_o <= compact_requant_i;
      ultra_compact_requant_o <= ultra_compact_requant_i;
      awq_group_count_o <= awq_grouped_requant_i
        ? matrix_k_i[12:7] : 6'd1;
      requant_enable_o <= requant_enable_i;
      logical_k_o <= awq_grouped_requant_i ? 13'd128 : matrix_k_i;
      compact_a_group_bytes_o <= dtype_a_i == NPU_DTYPE_INT8
        ? (w4a8_i ? {matrix_m_i, 3'b000}
                  : {(matrix_m_i + 1'b1) >> 1, 3'b000})
        : {(matrix_m_i + 5'd3) >> 2, 3'b000};
      group_count_o <= awq_grouped_requant_i ? 15'd16 : group_count_i;
      c_tile_base_o <= c_tile_base_i;
      result_only_o <= result_only_i;
    end
  end
endmodule
