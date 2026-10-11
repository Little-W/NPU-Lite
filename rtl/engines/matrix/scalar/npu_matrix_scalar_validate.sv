// Scalar GEMM descriptor 合同校验。此模块只组合地产生状态码，不持有状态。
module npu_matrix_scalar_validate (
  input  logic [7:0]    opcode_i,
  input  logic [2047:0] desc_i,
  input  logic          local_psum_valid_i,
  input  logic          local_psum_match_i,
  output logic [7:0]    status_o
);
  import npu_engine_pkg::*;

  localparam logic [31:0] TILE_M = 32'd8;
  localparam logic [31:0] TILE_K = 32'd16;
  localparam logic [31:0] TILE_N = 32'd8;

  wire [7:0] desc_version = desc_i[7:0];
  wire [7:0] desc_type = desc_i[15:8];
  wire [15:0] desc_bytes = desc_i[31:16];
  wire [43:0] a_base_high = desc_i[64 + 20 +: 44];
  wire [43:0] b_base_high = desc_i[128 + 20 +: 44];
  wire [43:0] src2_base_high = desc_i[192 + 20 +: 44];
  wire [43:0] c_base_high = desc_i[256 + 20 +: 44];
  wire [43:0] bias_base_high = desc_i[320 + 20 +: 44];
  wire [43:0] requant_base_high = desc_i[384 + 20 +: 44];
  wire [1:0] numeric_cfg_reserved = desc_i[456 +: 2];
  wire [14:0] numeric_cfg_reserved_high = desc_i[465 +: 15];
  wire [1:0] a_dtype = desc_i[448 +: 2];
  wire [1:0] b_dtype = desc_i[450 +: 2];
  wire [1:0] src2_dtype = desc_i[452 +: 2];
  wire [1:0] c_dtype = desc_i[454 +: 2];
  wire [31:0] matrix_m = desc_i[16'h40 * 8 +: 32];
  wire [31:0] matrix_n = desc_i[16'h44 * 8 +: 32];
  wire [31:0] matrix_k = desc_i[16'h48 * 8 +: 32];
  wire [31:0] batch_count = desc_i[16'h4c * 8 +: 32];
  wire [31:0] last_valid_m = desc_i[16'h50 * 8 +: 32];
  wire [31:0] last_valid_n = desc_i[16'h54 * 8 +: 32];
  wire [31:0] last_valid_k = desc_i[16'h58 * 8 +: 32];
  // This helper checks flags[7:1]; transpose-A is consumed by address generation.
  wire [6:0] matrix_flags = desc_i[16'h5c * 8 + 1 +: 7];
  wire [31:0] ldc_bytes = desc_i[16'h68 * 8 +: 32];
  wire [31:0] bias_stride_bytes = desc_i[16'h6c * 8 +: 32];
  wire [7:0] a_pack_format = desc_i[16'h90 * 8 +: 8];
  wire [7:0] b_pack_format = desc_i[16'h91 * 8 +: 8];
  wire [7:0] c_pack_format = desc_i[16'h92 * 8 +: 8];
  wire [7:0] pack_version = desc_i[16'h93 * 8 +: 8];
  wire [7:0] overflow_mode = desc_i[16'h94 * 8 +: 8];
  wire [7:0] activation_mode = desc_i[16'h95 * 8 +: 8];
  wire signed [31:0] output_zero_point = desc_i[16'h98 * 8 +: 32];
  wire [31:0] requant_count = desc_i[16'h9c * 8 +: 32];
  wire [31:0] bias_count = desc_i[16'ha0 * 8 +: 32];
  wire [7:0] requant_mode = desc_i[16'ha4 * 8 +: 8];
  wire [7:0] residual_mode = desc_i[16'ha5 * 8 +: 8];
  wire [7:0] requant_entry_bytes = desc_i[16'ha6 * 8 +: 8];
  wire [31:0] requant_region_bytes = desc_i[16'ha8 * 8 +: 32];
  wire inline_requant = desc_i[16'hb0 * 8];
  wire [6:0] inline_reserved = desc_i[16'hb0 * 8 + 1 +: 7];

  wire transpose_b = matrix_flags[0];
  wire bias_enable = matrix_flags[1];
  wire residual_enable = matrix_flags[2];
  wire relu_enable = matrix_flags[3];
  wire requant_enable = matrix_flags[4];
  wire accum_from_src2 = matrix_flags[5];
  wire final_output = matrix_flags[6];
  wire b_is_tiled = b_pack_format == 8'd2 || b_pack_format == 8'd6;

  function automatic logic [31:0] expected_tail(
    input logic [31:0] size,
    input logic [31:0] tile
  );
    if (size == 0) return 32'd0;
    if ((size % tile) == 0) return tile;
    return size % tile;
  endfunction

  // 按原 descriptor 校验优先级返回首个错误，便于软件定位格式、地址和形状问题。
  always_comb begin
    status_o = NPU_STATUS_SUCCESS;
    if (opcode_i < NPU_MATRIX_GEMM || opcode_i > NPU_MATRIX_GEMM_ACCUM_HOLD)
      status_o = NPU_STATUS_ILLEGAL_OPCODE;
    else if (desc_version != 8'h01 || desc_type != 8'h02 ||
             desc_bytes != 16'd256)
      status_o = NPU_STATUS_BAD_DESC;
    else if (opcode_i == NPU_MATRIX_GEMM_ZERO_LOCAL) begin
      if (!(matrix_m != 0 && matrix_m <= 32'd64 &&
            matrix_n != 0 && matrix_n <= 32'd64 && matrix_k == 0 &&
            batch_count == 1 && c_dtype == NPU_DTYPE_INT32 &&
            c_pack_format == 8'd4 && ldc_bytes >= (matrix_n << 2) &&
            ldc_bytes[1:0] == 0 && c_base_high == 0))
        status_o = NPU_STATUS_BAD_DESC;
    end else if (!dtype_valid(a_dtype) || !dtype_valid(b_dtype) ||
                 !dtype_valid(c_dtype) ||
                 ((accum_from_src2 || residual_enable) &&
                   !dtype_valid(src2_dtype)) ||
                 numeric_cfg_reserved != 2'd0 ||
                 numeric_cfg_reserved_high != 15'd0)
      status_o = NPU_STATUS_BAD_DESC;
    else if (a_pack_format > 8'd6 || b_pack_format > 8'd6 ||
             c_pack_format > 8'd6 || pack_version != 0 ||
             overflow_mode > 2 || activation_mode > 1 ||
             desc_i[16'h5c * 8 + 8 +: 24] != 0 || residual_mode > 1 ||
             desc_i[16'ha7 * 8 +: 8] != 0 || desc_i[16'hac * 8 +: 32] != 0)
      status_o = NPU_STATUS_BAD_DESC;
    else if (a_base_high != 0 || b_base_high != 0 || c_base_high != 0 ||
             ((accum_from_src2 || residual_enable) && src2_base_high != 0) ||
             (bias_enable && bias_base_high != 0) ||
             (requant_enable && !inline_requant && requant_base_high != 0))
      status_o = NPU_STATUS_ADDR_FAULT;
    else if (inline_reserved != 0 ||
             (inline_requant &&
              (!requant_enable || requant_mode != 1 || requant_count != 1)))
      status_o = NPU_STATUS_BAD_DESC;
    else if (batch_count == 0 ||
             (opcode_i == NPU_MATRIX_GEMM && batch_count != 1) ||
             (opcode_i == NPU_MATRIX_BMM && batch_count < 1) ||
             ((opcode_i == NPU_MATRIX_GEMM_ACCUM ||
               opcode_i == NPU_MATRIX_GEMM_ACCUM_HOLD) && batch_count != 1))
      status_o = NPU_STATUS_BAD_SHAPE;
    else if (last_valid_m != expected_tail(matrix_m, TILE_M) ||
             last_valid_n != expected_tail(matrix_n, TILE_N) ||
             last_valid_k != expected_tail(matrix_k, TILE_K))
      status_o = NPU_STATUS_BAD_SHAPE;
    else if ((opcode_i == NPU_MATRIX_GEMM_ACCUM ||
              opcode_i == NPU_MATRIX_GEMM_ACCUM_HOLD) &&
             local_psum_valid_i && matrix_k == 0)
      status_o = NPU_STATUS_BAD_SHAPE;
    else if (opcode_i != NPU_MATRIX_GEMM_ZERO &&
             !((a_dtype == NPU_DTYPE_INT8 && b_dtype == NPU_DTYPE_INT8) ||
               (a_dtype == NPU_DTYPE_INT16 && b_dtype == NPU_DTYPE_INT16)))
      status_o = NPU_STATUS_DTYPE_UNSUPPORTED;
    else if (opcode_i != NPU_MATRIX_GEMM_ZERO &&
             !((a_dtype == NPU_DTYPE_INT8 && a_pack_format == 0) ||
               (a_dtype == NPU_DTYPE_INT16 && a_pack_format == 5)))
      status_o = NPU_STATUS_BAD_DESC;
    else if (opcode_i != NPU_MATRIX_GEMM_ZERO &&
             !((b_dtype == NPU_DTYPE_INT8 &&
                (b_pack_format == 0 || b_pack_format == 2)) ||
               (b_dtype == NPU_DTYPE_INT16 &&
                (b_pack_format == 5 || b_pack_format == 6))))
      status_o = NPU_STATUS_BAD_DESC;
    else if (!((c_dtype == NPU_DTYPE_INT8 && c_pack_format == 0) ||
               (c_dtype == NPU_DTYPE_INT32 && c_pack_format == 4) ||
               (c_dtype == NPU_DTYPE_INT16 && c_pack_format == 5)))
      status_o = NPU_STATUS_BAD_DESC;
    else if (b_is_tiled && transpose_b)
      status_o = NPU_STATUS_BAD_DESC;
    else if (output_zero_point != 0 || (residual_enable && accum_from_src2))
      status_o = NPU_STATUS_BAD_DESC;
    else if ((opcode_i == NPU_MATRIX_GEMM_ACCUM ||
              opcode_i == NPU_MATRIX_GEMM_ACCUM_HOLD) &&
             (!accum_from_src2 || final_output || bias_enable || residual_enable ||
              relu_enable || requant_enable || c_dtype != NPU_DTYPE_INT32))
      status_o = NPU_STATUS_BAD_DESC;
    else if ((opcode_i == NPU_MATRIX_GEMM_ACCUM_HOLD ||
              (opcode_i == NPU_MATRIX_GEMM_ACCUM && local_psum_valid_i)) &&
             !local_psum_match_i)
      status_o = NPU_STATUS_BAD_DESC;
    else if (opcode_i == NPU_MATRIX_GEMM_ZERO &&
             (c_dtype != NPU_DTYPE_INT32 || bias_enable || residual_enable ||
              accum_from_src2 || requant_enable || relu_enable))
      status_o = NPU_STATUS_BAD_DESC;
    else if (!final_output && opcode_i != NPU_MATRIX_GEMM_ZERO &&
             (c_dtype != NPU_DTYPE_INT32 || bias_enable || residual_enable ||
              relu_enable || requant_enable))
      status_o = NPU_STATUS_BAD_DESC;
    else if (final_output && c_dtype != NPU_DTYPE_INT32 &&
             (!requant_enable || !(requant_mode == 1 || requant_mode == 2) ||
              requant_entry_bytes != 8 ||
              !((requant_mode == 1 && requant_count == 1) ||
                (requant_mode == 2 && requant_count == matrix_n)) ||
              requant_region_bytes < requant_count * 8))
      status_o = NPU_STATUS_BAD_DESC;
    else if (c_dtype == NPU_DTYPE_INT32 &&
             (requant_enable || requant_count != 0 || requant_mode != 0))
      status_o = NPU_STATUS_BAD_DESC;
    else if ((bias_enable &&
              (bias_count != matrix_n || bias_stride_bytes < 4 ||
               bias_stride_bytes[1:0] != 0)) ||
             (!bias_enable && bias_count != 0))
      status_o = NPU_STATUS_BAD_DESC;
  end
endmodule
