module npu_complex_qparam_validation (
  // cfg_i 选择参数合同；qparam_i 是已从 L1 读取的 16 个有符号 32-bit 字。
  input  npu_complex_qparam_validation_pkg::npu_complex_qparam_validation_cfg_t cfg_i,
  input  npu_complex_qparam_validation_pkg::npu_complex_qparam_array_t qparam_i,
  output logic fail_o // 当前参数不满足对应算子 ABI 时置位。
);
  import npu_engine_pkg::*;
  import npu_complex_controller_pkg::*;
  import npu_complex_qparam_validation_pkg::*;

  localparam logic [31:0] QACT_PARAMS_MAGIC = 32'h3154_4151;
  localparam logic [31:0] QACT_LUT_PARAMS_MAGIC = 32'h3154_4c51;

  // 参数组按格式分别检查；controller 负责选择阶段和错误响应。
  always_comb begin
    fail_o = 1'b0;
    unique case (cfg_i.stage)
      QPV_MUL: begin
        fail_o = qparam_i[0] != 32'h314c_4d51 ||
                 qparam_i[4] < 0 || qparam_i[5] < -31 ||
                 qparam_i[8] != 0 || qparam_i[9] != 0 ||
                 qparam_i[10] != 0 || qparam_i[11] != 0 ||
                 qparam_i[12] != 0 || qparam_i[13] != 0 ||
                 qparam_i[14] != 0 || qparam_i[15] != 0;
        if (!fail_o && (cfg_i.src_dtype == NPU_DTYPE_INT4 ||
                        cfg_i.src_dtype == NPU_DTYPE_INT8))
          fail_o = !fits_shifted_zero_point(qparam_i[1], cfg_i.src_dtype) ||
                   !fits_shifted_zero_point(qparam_i[2], cfg_i.src_dtype) ||
                   !fits_signed_dtype(qparam_i[3], cfg_i.src_dtype) ||
                   qparam_i[5] > 15 ||
                   !fits_signed_dtype(qparam_i[6], cfg_i.src_dtype) ||
                   !fits_signed_dtype(qparam_i[7], cfg_i.src_dtype) ||
                   qparam_i[6] > qparam_i[7];
        else if (!fail_o && cfg_i.src_dtype == NPU_DTYPE_INT16)
          fail_o = qparam_i[1] != 0 || qparam_i[2] != 0 ||
                   qparam_i[3] != 0 || qparam_i[5] > 0 ||
                   !fits_signed_dtype(qparam_i[6], cfg_i.src_dtype) ||
                   !fits_signed_dtype(qparam_i[7], cfg_i.src_dtype) ||
                   qparam_i[6] > qparam_i[7];
      end

      QPV_REQUANT: begin
        fail_o = qparam_i[0] != 32'h3151_5251 ||
                 qparam_i[2] < 0 || $signed(qparam_i[3]) < -31 ||
                 (cfg_i.src_dtype == NPU_DTYPE_INT8 && $signed(qparam_i[3]) > 23) ||
                 (cfg_i.src_dtype == NPU_DTYPE_INT16 && $signed(qparam_i[3]) > 15) ||
                 (cfg_i.src_dtype == NPU_DTYPE_INT32 && $signed(qparam_i[3]) > 0) ||
                 qparam_i[6] != 0 || qparam_i[7] != 0 ||
                 qparam_i[8] != 0 || qparam_i[9] != 0 ||
                 qparam_i[10] != 0 || qparam_i[11] != 0 ||
                 qparam_i[12] != 0 || qparam_i[13] != 0 ||
                 qparam_i[14] != 0 || qparam_i[15] != 0;
        if (!fail_o && cfg_i.dst_dtype != NPU_DTYPE_INT32)
          fail_o = !fits_signed_dtype(qparam_i[1], cfg_i.dst_dtype) ||
                   !fits_signed_dtype(qparam_i[4], cfg_i.dst_dtype) ||
                   !fits_signed_dtype(qparam_i[5], cfg_i.dst_dtype) ||
                   qparam_i[4] > qparam_i[5];
      end

      QPV_FP32_REQUANT: begin
        fail_o = qparam_i[0] != 32'h3152_4651 ||
                 !fp32_finite_positive(qparam_i[1]) ||
                 qparam_i[5] != 0 || qparam_i[6] != 0 ||
                 qparam_i[7] != 0 || qparam_i[8] != 0 ||
                 qparam_i[9] != 0 || qparam_i[10] != 0 ||
                 qparam_i[11] != 0 || qparam_i[12] != 0 ||
                 qparam_i[13] != 0 || qparam_i[14] != 0 ||
                 qparam_i[15] != 0 ||
                 !fits_signed_dtype(qparam_i[2], cfg_i.dst_dtype) ||
                 !fits_signed_dtype(qparam_i[3], cfg_i.dst_dtype) ||
                 !fits_signed_dtype(qparam_i[4], cfg_i.dst_dtype) ||
                 $signed(qparam_i[3]) > $signed(qparam_i[4]);
      end

      QPV_SOFTMAX: begin
        fail_o = qparam_i[0] != 32'h314d_5351 ||
                 qparam_i[5] != 0 || qparam_i[6] != 0 ||
                 qparam_i[7] != 0 || qparam_i[8] != 0 ||
                 qparam_i[9] != 0 || qparam_i[10] != 0 ||
                 qparam_i[11] != 0 || qparam_i[12] != 0 ||
                 qparam_i[13] != 0 || qparam_i[14] != 0 ||
                 qparam_i[15] != 0 ||
                 !fp32_finite_positive(qparam_i[1]) ||
                 !fp32_finite_positive(qparam_i[2]);
        if (!fail_o && cfg_i.src_dtype != NPU_DTYPE_INT32)
          fail_o = !fits_signed_dtype(qparam_i[3], cfg_i.src_dtype) ||
                   !fits_signed_dtype(qparam_i[4], cfg_i.src_dtype);
      end

      QPV_ACT: begin
        fail_o = (qparam_i[0] != QACT_PARAMS_MAGIC &&
                  qparam_i[0] != QACT_LUT_PARAMS_MAGIC) ||
                 (qparam_i[0] == QACT_LUT_PARAMS_MAGIC &&
                  ((cfg_i.function_mode != 3 && cfg_i.function_mode != 26) ||
                   cfg_i.src_dtype != NPU_DTYPE_INT8 ||
                   cfg_i.dst_dtype != NPU_DTYPE_INT8 ||
                   cfg_i.round_mode != 0)) ||
                 (qparam_i[0] == QACT_PARAMS_MAGIC && qparam_i[7] != 0) ||
                 (qparam_i[0] == QACT_LUT_PARAMS_MAGIC && qparam_i[7] != 0 &&
                  (qparam_i[7][31:20] != 0 || qparam_i[7][2:0] != 0 ||
                   qparam_i[7] > 32'h000f_ff00)) ||
                 qparam_i[8] != 0 || qparam_i[9] != 0 ||
                 qparam_i[10] != 0 || qparam_i[11] != 0 ||
                 qparam_i[12] != 0 || qparam_i[13] != 0 ||
                 qparam_i[14] != 0 || qparam_i[15] != 0 ||
                 !fp32_finite_positive(qparam_i[1]) ||
                 !fp32_finite_positive(qparam_i[2]) ||
                 qparam_i[5][30:23] == 8'hff ||
                 qparam_i[6][30:23] == 8'hff ||
                 !fp32_less_than(qparam_i[5], qparam_i[6]);
        if (!fail_o && cfg_i.src_dtype != NPU_DTYPE_INT32)
          fail_o = !fits_signed_dtype(qparam_i[3], cfg_i.src_dtype) ||
                   !fits_signed_dtype(qparam_i[4], cfg_i.src_dtype);
      end

      QPV_ADD: begin
        fail_o = qparam_i[0] != 32'h3144_4151 ||
                 qparam_i[13] != 0 || qparam_i[14] != 0 || qparam_i[15] != 0 ||
                 qparam_i[4] < 0 || qparam_i[5] < 0 || qparam_i[6] < 0 ||
                 qparam_i[7] < -31 || qparam_i[7] > 0 ||
                 qparam_i[8] < -31 || qparam_i[8] > 0 ||
                 qparam_i[9] < -31 || qparam_i[9] > 0 ||
                 (qparam_i[7] == 0 && qparam_i[4] > 32'sh4000_0000) ||
                 (qparam_i[8] == 0 && qparam_i[5] > 32'sh4000_0000);
        if (!fail_o && cfg_i.src_dtype != NPU_DTYPE_INT32)
          fail_o = !fits_shifted_zero_point(qparam_i[1], cfg_i.src_dtype) ||
                   !fits_shifted_zero_point(qparam_i[2], cfg_i.src_dtype) ||
                   !fits_signed_dtype(qparam_i[3], cfg_i.src_dtype) ||
                   qparam_i[10] != (cfg_i.src_dtype == NPU_DTYPE_INT16 ? 15 : 20) ||
                   !fits_signed_dtype(qparam_i[11], cfg_i.src_dtype) ||
                   !fits_signed_dtype(qparam_i[12], cfg_i.src_dtype) ||
                   qparam_i[11] > qparam_i[12];
      end

      QPV_NORM: begin
        fail_o = qparam_i[0] != 32'h314d_4e51 ||
                 qparam_i[10] != 0 || qparam_i[11] != 0 ||
                 qparam_i[12] != 0 || qparam_i[13] != 0 ||
                 qparam_i[14] != 0 || qparam_i[15] != 0 ||
                 !fp32_finite_positive(qparam_i[1]) ||
                 !fp32_finite_positive(qparam_i[2]) ||
                 !fp32_finite_positive(qparam_i[4]) ||
                 !fp32_finite_positive(qparam_i[5]) ||
                 (cfg_i.layer_norm_mode && !fp32_finite_positive(qparam_i[3])) ||
                 (cfg_i.function_mode == 6 &&
                  (qparam_i[3] != 0 || qparam_i[8] != 0));
        if (!fail_o && cfg_i.src_dtype != NPU_DTYPE_INT32)
          fail_o = !fits_signed_dtype(qparam_i[6], cfg_i.src_dtype) ||
                   !fits_signed_dtype(qparam_i[7], cfg_i.src_dtype) ||
                   !fits_signed_dtype(qparam_i[9], cfg_i.src_dtype) ||
                   (cfg_i.layer_norm_mode &&
                    !fits_signed_dtype(qparam_i[8], cfg_i.src_dtype));
      end

      default: fail_o = 1'b0;
    endcase
  end
endmodule
