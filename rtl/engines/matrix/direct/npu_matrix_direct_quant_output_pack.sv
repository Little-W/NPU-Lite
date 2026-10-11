/* 将量化结果按 Direct GEMM 的行/列 ABI 打包到写回缓冲。 */
module npu_matrix_direct_quant_output_pack #(
  parameter int unsigned ROW_REQUANT_LANES = 2
) (
  input  logic [1023:0] chunk_data_i,
  input  logic signed [1023:0] quant_result_i,
  /* M=1 时按 ROW_REQUANT_LANES 分片写列，否则按输出 pair 移位拼装。 */
  input  logic compact_row_i,
  input  logic [1:0] output_dtype_i,
  input  logic [2:0] output_pair_i,
  input  logic [4:0] logical_n_i,
  input  logic [3:0] response_count_i,
  output logic [1023:0] chunk_data_o
);
  import npu_engine_pkg::*;

  always_comb begin
    chunk_data_o = chunk_data_i;
    if (compact_row_i) begin
      for (integer column = 0; column < 16; column++) begin
        if (column < logical_n_i &&
            response_count_i == 4'(column / ROW_REQUANT_LANES)) begin
          unique case (output_dtype_i)
            NPU_DTYPE_INT4:
              chunk_data_o[column*4 +: 4] =
                quant_result_i[(column % ROW_REQUANT_LANES)*32 +: 4];
            NPU_DTYPE_INT8:
              chunk_data_o[column*8 +: 8] =
                quant_result_i[(column % ROW_REQUANT_LANES)*32 +: 8];
            NPU_DTYPE_INT16:
              chunk_data_o[column*16 +: 16] =
                quant_result_i[(column % ROW_REQUANT_LANES)*32 +: 16];
            default:
              chunk_data_o[column*32 +: 32] =
                quant_result_i[(column % ROW_REQUANT_LANES)*32 +: 32];
          endcase
        end
      end
    end else begin
      for (integer row = 0; row < 16; row++) begin
        if (output_dtype_i == NPU_DTYPE_INT4) begin
          chunk_data_o[row*64 +: 64] = {
            ({output_pair_i, 1'b0} + 1'b1 < logical_n_i
              ? quant_result_i[(row*2+1)*32 +: 4] : 4'd0),
            ({1'b0, output_pair_i, 1'b0} < logical_n_i
              ? quant_result_i[(row*2)*32 +: 4] : 4'd0),
            chunk_data_i[row*64+8 +: 56]
          };
        end else if (output_dtype_i == NPU_DTYPE_INT8) begin
          chunk_data_o[row*64 +: 64] = {
            ({output_pair_i, 1'b0} + 1'b1 < logical_n_i
              ? quant_result_i[(row*2+1)*32 +: 8] : 8'd0),
            ({1'b0, output_pair_i, 1'b0} < logical_n_i
              ? quant_result_i[(row*2)*32 +: 8] : 8'd0),
            chunk_data_i[row*64+16 +: 48]
          };
        end else if (output_dtype_i == NPU_DTYPE_INT16) begin
          chunk_data_o[row*64 +: 64] = {
            ({output_pair_i, 1'b0} + 1'b1 < logical_n_i
              ? quant_result_i[(row*2+1)*32 +: 16] : 16'd0),
            ({1'b0, output_pair_i, 1'b0} < logical_n_i
              ? quant_result_i[(row*2)*32 +: 16] : 16'd0),
            chunk_data_i[row*64+32 +: 32]
          };
        end else begin
          chunk_data_o[row*64 +: 64] = {
            ({output_pair_i, 1'b0} + 1'b1 < logical_n_i
              ? quant_result_i[(row*2+1)*32 +: 32] : 32'd0),
            ({1'b0, output_pair_i, 1'b0} < logical_n_i
              ? quant_result_i[(row*2)*32 +: 32] : 32'd0)
          };
        end
      end
    end
  end
endmodule
