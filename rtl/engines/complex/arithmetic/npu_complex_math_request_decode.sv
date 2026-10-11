// 根据数学动作选择共享浮点流水的操作码和操作数；不包含时序状态。
module npu_complex_math_request_decode (
  input  npu_complex_controller_pkg::math_decode_request_t request_i,
  output npu_complex_controller_pkg::math_decode_response_t response_o
);
  import npu_engine_pkg::*;
  import npu_complex_math_seq_pkg::MATH_ADD;
  import npu_complex_math_seq_pkg::MATH_DIV_APRX;
  import npu_complex_math_seq_pkg::MATH_EXP;
  import npu_complex_math_seq_pkg::MATH_I2F_MUL;
  import npu_complex_math_seq_pkg::MATH_MUL;
  import npu_complex_math_seq_pkg::MATH_RECIP;
  import npu_complex_math_seq_pkg::MATH_RSQRT;
  import npu_complex_math_seq_pkg::MATH_SILU;
  import npu_complex_math_seq_pkg::MATH_SUB;
  import npu_complex_controller_pkg::*;

  always_comb begin
    response_o = '{operation:MATH_ADD, operand0:32'd0, operand1:32'd0};
    case (request_i.action)
      MA_SRC0_I2F: begin
        response_o.operation = MATH_I2F_MUL;
        response_o.operand0 = request_i.src0_centered;
        response_o.operand1 = request_i.src0_scale;
      end
      MA_SRC1_I2F: begin
        response_o.operation = MATH_I2F_MUL;
        response_o.operand0 = request_i.src1_centered;
        response_o.operand1 = request_i.src1_scale;
      end
      MA_SRC2_I2F: begin
        response_o.operation = MATH_I2F_MUL;
        response_o.operand0 = request_i.src2_centered;
        response_o.operand1 = request_i.src2_scale;
      end
      MA_ACT_VALUE: begin
        // Function 26 共用 SiLU 的 function-3 数学序列。
        response_o.operation = request_i.function_mode == 26 ? MATH_SILU :
                               request_i.function_mode[3:0];
        if (fp32_less_than(request_i.math_result, request_i.active_clip_min))
          response_o.operand0 = request_i.active_clip_min;
        else if (fp32_less_than(request_i.active_clip_max,
                                request_i.math_result))
          response_o.operand0 = request_i.active_clip_max;
        else response_o.operand0 = request_i.math_result;
      end
      MA_ADD_VALUE: begin
        response_o.operation = MATH_ADD;
        response_o.operand0 = request_i.src0;
        response_o.operand1 = request_i.math_result;
      end
      MA_SOFT_DIFF: begin
        response_o.operation = MATH_SUB;
        response_o.operand0 = request_i.math_result;
        response_o.operand1 = request_i.row_max;
      end
      MA_SOFT_EXP: begin
        response_o.operation = MATH_EXP;
        if (fp32_less_than(request_i.math_result, request_i.input_clip_min))
          response_o.operand0 = request_i.input_clip_min;
        else if (fp32_less_than(32'd0, request_i.math_result))
          response_o.operand0 = 32'd0;
        else response_o.operand0 = request_i.math_result;
      end
      MA_SOFT_VALUE: begin
        response_o.operation = MATH_MUL;
        response_o.operand0 = request_i.math_result;
        response_o.operand1 = request_i.row_inverse;
      end
      MA_LANE_ADD: begin
        response_o.operation = MATH_ADD;
        response_o.operand0 = request_i.lane_selected;
        response_o.operand1 = request_i.opcode == NPU_COMPLEX_NORM &&
          request_i.phase == PH_NORM_ACC && request_i.layer_norm_mode
          ? request_i.src0 : request_i.math_result;
      end
      MA_NORM_SQUARE: begin
        response_o.operation = MATH_MUL;
        response_o.operand0 = request_i.phase == PH_NORM_VAR
          ? request_i.math_result : request_i.src0;
        response_o.operand1 = response_o.operand0;
      end
      MA_NORM_CENTER, MA_WELFORD_DELTA: begin
        response_o.operation = MATH_SUB;
        response_o.operand0 = request_i.src0;
        response_o.operand1 = request_i.row_mean;
      end
      MA_NORM_BASE: begin
        response_o.operation = MATH_MUL;
        response_o.operand0 = request_i.src1;
        response_o.operand1 = request_i.function_mode == 6
          ? request_i.src0 : request_i.math_result;
      end
      MA_NORM_SCALED: begin
        response_o.operation = MATH_MUL;
        response_o.operand0 = request_i.math_result;
        response_o.operand1 = request_i.row_invstd;
      end
      MA_NORM_VALUE: begin
        response_o.operation = MATH_ADD;
        response_o.operand0 = request_i.math_result;
        response_o.operand1 = request_i.layer_norm_mode ? request_i.src2 : 32'd0;
      end
      MA_WELFORD_COUNT_FP: begin
        response_o.operation = MATH_I2F_MUL;
        response_o.operand0 = request_i.column + 32'd1;
        response_o.operand1 = 32'h3f80_0000;
      end
      MA_WELFORD_COUNT_INV, MA_COUNT_INV: begin
        response_o.operation = MATH_RECIP;
        response_o.operand0 = request_i.math_result;
      end
      MA_WELFORD_MEAN_STEP, MA_WELFORD_M2_TERM: begin
        response_o.operation = MATH_MUL;
        response_o.operand0 = request_i.tmp0;
        response_o.operand1 = request_i.math_result;
      end
      MA_WELFORD_MEAN_NEW: begin
        response_o.operation = MATH_ADD;
        response_o.operand0 = request_i.row_mean;
        response_o.operand1 = request_i.math_result;
      end
      MA_WELFORD_X_DIFF: begin
        response_o.operation = MATH_SUB;
        response_o.operand0 = request_i.src0;
        response_o.operand1 = request_i.math_result;
      end
      MA_WELFORD_DONE: begin
        response_o.operation = MATH_ADD;
        response_o.operand0 = request_i.row_sumsq;
        response_o.operand1 = request_i.math_result;
      end
      MA_TOTAL_01, MA_TOTAL_23: begin
        response_o.operation = MATH_ADD;
        if (request_i.action == MA_TOTAL_01) begin
          response_o.operand0 = request_i.lane_sum[31:0];
          response_o.operand1 = request_i.lane_sum[63:32];
        end else begin
          response_o.operand0 = request_i.lane_sum[95:64];
          response_o.operand1 = request_i.lane_sum[127:96];
        end
      end
      MA_TOTAL_FINAL: begin
        response_o.operation = MATH_ADD;
        response_o.operand0 = request_i.tmp0;
        response_o.operand1 = request_i.math_result;
      end
      MA_COUNT_FP: begin
        response_o.operation = MATH_I2F_MUL;
        response_o.operand0 = request_i.normalization_count;
        response_o.operand1 = 32'h3f80_0000;
      end
      MA_MEAN_DONE: begin
        response_o.operation = MATH_MUL;
        response_o.operand0 = request_i.tmp2;
        response_o.operand1 = request_i.math_result;
      end
      MA_VARIANCE: begin
        response_o.operation = MATH_MUL;
        response_o.operand0 = request_i.phase == PH_NORM_VAR
          ? request_i.math_result : request_i.tmp2;
        response_o.operand1 = request_i.phase == PH_NORM_VAR
          ? request_i.active_inverse : request_i.math_result;
      end
      MA_VARIANCE_EPSILON: begin
        response_o.operation = MATH_ADD;
        response_o.operand0 = request_i.math_result[31]
          ? 32'd0 : request_i.math_result;
        response_o.operand1 = request_i.active_epsilon;
      end
      MA_INVSTD: begin
        response_o.operation = MATH_RSQRT;
        response_o.operand0 = request_i.math_result;
      end
      MA_F2I: begin
        response_o.operation = request_i.qfp32_requant_mode
          ? MATH_MUL : MATH_DIV_APRX;
        response_o.operand0 = request_i.force_zero ? 32'd0 :
          (request_i.qfp32_requant_mode ? request_i.tmp0 :
                                           request_i.math_result);
        response_o.operand1 = request_i.qfp32_requant_mode
          ? request_i.reciprocal_scale : request_i.dst_scale;
      end
      MA_QFP32_RECIP_SCALE: begin
        response_o.operation = MATH_RECIP;
        response_o.operand0 = request_i.dst_scale;
      end
      default: begin end
    endcase
  end
endmodule
