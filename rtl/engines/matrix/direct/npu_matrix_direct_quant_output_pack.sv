// 将量化结果按 Direct GEMM 的行/列 ABI 打包到写回缓冲。
module npu_matrix_direct_quant_output_pack #(
  parameter int unsigned ROW_REQUANT_LANES = 2
) (
  input  wire [1023:0]                          chunk_data_i,     // 当前写回缓冲内容
  input  wire signed [ROW_REQUANT_LANES*32-1:0] quant_result_i,   // 本拍量化输出
  // M=1 时按 ROW_REQUANT_LANES 分片写列，否则按输出 pair 移位拼装。
  input  wire                                   compact_row_i,    // 紧凑单行模式
  input  wire [1:0]                             output_dtype_i,   // 输出数据类型
  input  wire [2:0]                             output_pair_i,    // 输出列对索引
  input  wire [4:0]                             logical_n_i,      // 逻辑列数 N
  input  wire [3:0]                             response_count_i, // 当前响应分片计数
  output wire [1023:0]                          chunk_data_o      // 更新后的写回缓冲
);
  import npu_engine_pkg::*;

  // 预先提取一次输出列对与各列命中条件，避免重复比较。
  wire [4:0] pair_low_col    = {1'b0, output_pair_i, 1'b0};
  wire [4:0] pair_high_col   = {1'b0, output_pair_i, 1'b1};
  wire       pair_low_valid  = pair_low_col  < logical_n_i;
  wire       pair_high_valid = pair_high_col < logical_n_i;

  wire is_int4  = (output_dtype_i == NPU_DTYPE_INT4);
  wire is_int8  = (output_dtype_i == NPU_DTYPE_INT8);
  wire is_int16 = (output_dtype_i == NPU_DTYPE_INT16);
  wire is_int32 = !(is_int4 || is_int8 || is_int16);

  wire [15:0] col_hit;
  wire [31:0] col_val [0:15];
  for (genvar col = 0; col < 16; col++) begin : g_col_sel
    assign col_hit[col] = (5'(col) < logical_n_i) &&
                          (response_count_i == 4'(col / ROW_REQUANT_LANES));
    assign col_val[col] = quant_result_i[(col % ROW_REQUANT_LANES)*32 +: 32];
  end

  // 紧凑模式按实际位宽分区直选：高位区仅被较宽 dtype 写入，避免全 512-bit 四路选择。
  wire [511:0] compact_low_half;
  for (genvar nib = 0; nib < 128; nib++) begin : g_compact_nib
    wire [3:0] orig_nib = chunk_data_i[nib*4 +: 4];
    wire hit_i32 = is_int32 && col_hit[nib / 8];
    wire [3:0] val_i32 = col_val[nib / 8][(nib % 8)*4 +: 4];
    if (nib >= 64) begin : g_hi256
      assign compact_low_half[nib*4 +: 4] = hit_i32 ? val_i32 : orig_nib;
    end else if (nib >= 32) begin : g_mid128
      wire hit_i16 = is_int16 && col_hit[nib / 4];
      wire [3:0] val_i16 = col_val[nib / 4][(nib % 4)*4 +: 4];
      assign compact_low_half[nib*4 +: 4] =
        hit_i32 ? val_i32 :
        hit_i16 ? val_i16 : orig_nib;
    end else if (nib >= 16) begin : g_mid64
      wire hit_i16 = is_int16 && col_hit[nib / 4];
      wire [3:0] val_i16 = col_val[nib / 4][(nib % 4)*4 +: 4];
      wire hit_i8  = is_int8  && col_hit[nib / 2];
      wire [3:0] val_i8  = col_val[nib / 2][(nib % 2)*4 +: 4];
      assign compact_low_half[nib*4 +: 4] =
        hit_i32 ? val_i32 :
        hit_i16 ? val_i16 :
        hit_i8  ? val_i8  : orig_nib;
    end else begin : g_lo64
      wire hit_i16 = is_int16 && col_hit[nib / 4];
      wire [3:0] val_i16 = col_val[nib / 4][(nib % 4)*4 +: 4];
      wire hit_i8  = is_int8  && col_hit[nib / 2];
      wire [3:0] val_i8  = col_val[nib / 2][(nib % 2)*4 +: 4];
      wire hit_i4  = is_int4  && col_hit[nib];
      wire [3:0] val_i4  = col_val[nib][3:0];
      assign compact_low_half[nib*4 +: 4] =
        hit_i32 ? val_i32 :
        hit_i16 ? val_i16 :
        hit_i8  ? val_i8  :
        hit_i4  ? val_i4  : orig_nib;
    end
  end

  // 常规二维模式：仅有效 lane 行注入非零结果，其余填充行直接移位补零。
  logic [1023:0] normal_packed;
  for (genvar row = 0; row < 16; row++) begin : g_normal_row
    wire [55:0] row_hi = chunk_data_i[row*64 + 8 +: 56];
    if (row*2 + 1 < ROW_REQUANT_LANES) begin : g_active
      wire [31:0] r_low  = pair_low_valid  ? quant_result_i[(row*2)*32   +: 32] : 32'd0;
      wire [31:0] r_high = pair_high_valid ? quant_result_i[(row*2+1)*32 +: 32] : 32'd0;
      always_comb begin
        case (output_dtype_i)
          NPU_DTYPE_INT4:  normal_packed[row*64 +: 64] = {r_high[3:0],  r_low[3:0],  row_hi[55:0]};
          NPU_DTYPE_INT8:  normal_packed[row*64 +: 64] = {r_high[7:0],  r_low[7:0],  row_hi[55:8]};
          NPU_DTYPE_INT16: normal_packed[row*64 +: 64] = {r_high[15:0], r_low[15:0], row_hi[55:24]};
          default:         normal_packed[row*64 +: 64] = {r_high[31:0], r_low[31:0]};
        endcase
      end
    end else begin : g_padding
      always_comb begin
        case (output_dtype_i)
          NPU_DTYPE_INT4:  normal_packed[row*64 +: 64] = {8'd0,  row_hi[55:0]};
          NPU_DTYPE_INT8:  normal_packed[row*64 +: 64] = {16'd0, row_hi[55:8]};
          NPU_DTYPE_INT16: normal_packed[row*64 +: 64] = {32'd0, row_hi[55:24]};
          default:         normal_packed[row*64 +: 64] = 64'd0;
        endcase
      end
    end
  end

  assign chunk_data_o = compact_row_i ? {chunk_data_i[1023:512], compact_low_half} : normal_packed;
endmodule
