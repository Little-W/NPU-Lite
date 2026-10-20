// 共享数学流水响应、转换和 LUT 构建。纯组合阶段，不增加请求延迟或寄存级。
module npu_complex_control_math_step (
  input npu_complex_control_step_pkg::complex_math_step_req_t req_i,
  output npu_complex_control_step_pkg::complex_math_step_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_complex_controller_pkg::*;
  import npu_complex_control_step_pkg::*;
  always_comb begin
    logic [31:0] activation_value;
    logic [31:0] softmax_difference;
    logic output_overflow;
    rsp_o.write_mask = '0;
    rsp_o.math_action_d = math_action_t'('x);
    rsp_o.qfp32_recip_scale_d = 'x;
    rsp_o.state_d = req_i.state_q;
    rsp_o.math_force_zero_d = 'x;
    rsp_o.status_d = NPU_STATUS_SUCCESS;
    rsp_o.fault_addr_d = 48'd0;
    rsp_o.col_d = 'x;
    rsp_o.phase_d = 'x;
    rsp_o.qact_lut_build_active_d = 'x;
    rsp_o.qact_lut_build_index_d = 'x;
    rsp_o.qact_lut_cache_valid_d = 'x;
    rsp_o.qact_lut_cache_params_addr_d = 'x;
    for (int index = 0; index < 7; index++)
      rsp_o.qact_lut_cache_key_d[index] = 'x;
    rsp_o.qact_lut_store_d = 1'b0;
    rsp_o.qact_lut_store_index_d = 8'd0;
    rsp_o.qact_lut_store_value_d = 8'd0;
    rsp_o.valid_seen_d = 'x;
    rsp_o.fp_row_sum_d = 'x;
    rsp_o.fp_row_sumsq_d = 'x;
    for (int index = 0; index < 4; index++) rsp_o.fp_lane_sum_d[index] = 'x;
    rsp_o.fp_row_max_d = 'x;
    rsp_o.fp_row_mean_d = 'x;
    rsp_o.fp_row_invstd_d = 'x;
    rsp_o.fp_row_inverse_d = 'x;
    rsp_o.slice_phase_d = 'x;
    rsp_o.slice_phase_count_d = 'x;
    rsp_o.slice_output_count_d = 'x;
    rsp_o.fp_src0_d = 'x;
    rsp_o.fp_src1_d = 'x;
    rsp_o.fp_src2_d = 'x;
    rsp_o.fp_active_inverse_d = 'x;
    rsp_o.fp_tmp0_d = 'x;
    rsp_o.fp_tmp1_d = 'x;
    rsp_o.fp_tmp2_d = 'x;
    rsp_o.result_d = 'x;
    rsp_o.f2i_dst_dtype_d = 'x;
    rsp_o.f2i_overflow_mode_d = 'x;
    rsp_o.f2i_phase_d = 'x;
    rsp_o.f2i_dst_addr_d = 'x;
    activation_value = '0;
    softmax_difference = '0;
    output_overflow = '0;
    case (req_i.state_q)
        ST_MATH_REQ:
          if (req_i.math_req_ready)
            rsp_o.state_d = ST_MATH_RSP;

        ST_MATH_RSP:
          if (req_i.math_rsp_valid) begin
            case (req_i.math_action_q)
              MA_SRC0_I2F: begin
                begin rsp_o.fp_src0_d = req_i.math_rsp_result; rsp_o.write_mask.fp_src0_q = 1'b1; end
                case (req_i.phase_q)
                  PH_ELEMENT: begin
                    if (req_i.opcode_q == NPU_COMPLEX_ACT) begin
                      activation_value = req_i.math_rsp_result;
                      if (fp32_less_than(
                            activation_value, req_i.desc_fields.input_clip_min_bits
                          ))
                        activation_value = req_i.desc_fields.input_clip_min_bits;
                      else if (fp32_less_than(
                                 req_i.desc_fields.input_clip_max_bits, activation_value
                               ))
                        activation_value = req_i.desc_fields.input_clip_max_bits;
                      begin begin rsp_o.math_action_d = MA_ACT_VALUE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                    end else begin
                      begin begin rsp_o.math_action_d = MA_SRC1_I2F; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                    end
                  end

                  PH_SOFT_MAX: begin
                    if (!req_i.valid_seen_q ||
                        fp32_less_than(req_i.fp_row_max_q, req_i.math_rsp_result))
                      begin rsp_o.fp_row_max_d = req_i.math_rsp_result; rsp_o.write_mask.fp_row_max_q = 1'b1; end
                    begin rsp_o.valid_seen_d = 1'b1; rsp_o.write_mask.valid_seen_q = 1'b1; end
                    rsp_o.state_d = ST_ADVANCE;
                  end

                  PH_SOFT_SUM,
                  PH_SOFT_OUT:
                    begin begin rsp_o.math_action_d = MA_SOFT_DIFF; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

                  PH_NORM_ACC: begin
                    if (req_i.layer_norm_mode && req_i.desc_fields.stats_mode == 1)
                      begin begin rsp_o.math_action_d = MA_WELFORD_DELTA; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                    else if (req_i.desc_fields.function_mode == 6)
                      begin begin rsp_o.math_action_d = MA_NORM_SQUARE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                    else
                      begin begin rsp_o.math_action_d = MA_LANE_ADD; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                  end

                  PH_NORM_VAR:
                    begin begin rsp_o.math_action_d = MA_NORM_CENTER; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

                  PH_NORM_OUT:
                    begin begin rsp_o.math_action_d = MA_SRC1_I2F; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

                  default:
                    begin rsp_o.status_d = NPU_STATUS_BAD_DESC; rsp_o.fault_addr_d = {27'd0, req_i.current_dst_addr_q}; rsp_o.state_d = ST_DONE; end
                endcase
              end

              MA_SRC1_I2F: begin
                begin rsp_o.fp_src1_d = req_i.math_rsp_result; rsp_o.write_mask.fp_src1_q = 1'b1; end
                if (req_i.phase_q == PH_ELEMENT)
                  begin begin rsp_o.math_action_d = MA_ADD_VALUE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                else if (req_i.layer_norm_mode)
                  begin begin rsp_o.math_action_d = MA_SRC2_I2F; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                else
                  begin begin rsp_o.math_action_d = MA_NORM_BASE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end

              MA_SRC2_I2F: begin
                begin rsp_o.fp_src2_d = req_i.math_rsp_result; rsp_o.write_mask.fp_src2_q = 1'b1; end
                begin begin rsp_o.math_action_d = MA_NORM_CENTER; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end

              MA_ACT_VALUE,
              MA_ADD_VALUE,
              MA_SOFT_VALUE:
                if (req_i.raw_fp32_norm && req_i.opcode_q == NPU_COMPLEX_ACT) begin
                  rsp_o.result_d = {32'd0, req_i.math_rsp_result};
                  rsp_o.write_mask.result_q = 1'b1;
                  rsp_o.state_d = ST_WRITE_REQ;
                end else
                begin begin rsp_o.math_force_zero_d = (req_i.math_rsp_result) == 0; rsp_o.write_mask.math_force_zero_q = 1'b1; end begin rsp_o.math_action_d = MA_F2I; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

              MA_NORM_VALUE:
                if (req_i.raw_fp32_norm) begin
                  begin rsp_o.result_d = {32'd0, req_i.math_rsp_result}; rsp_o.write_mask.result_q = 1'b1; end
                  rsp_o.state_d = ST_WRITE_REQ;
                end else begin
                  begin rsp_o.math_force_zero_d = (req_i.math_rsp_result) == 0; rsp_o.write_mask.math_force_zero_q = 1'b1; end
                  begin rsp_o.math_action_d = MA_F2I; rsp_o.write_mask.math_action_q = 1'b1; end
                  rsp_o.state_d = ST_MATH_REQ;
                end

              MA_SOFT_DIFF: begin
                softmax_difference = req_i.math_rsp_result;
                if (fp32_less_than(
                      softmax_difference, req_i.desc_fields.input_clip_min_bits
                    ))
                  softmax_difference = req_i.desc_fields.input_clip_min_bits;
                else if (fp32_less_than(
                           32'd0, softmax_difference
                         ))
                  softmax_difference = 32'd0;
                begin begin rsp_o.math_action_d = MA_SOFT_EXP; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end

              MA_SOFT_EXP: begin
                if (req_i.phase_q == PH_SOFT_SUM)
                  begin begin rsp_o.math_action_d = MA_LANE_ADD; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                else if (fp32_is_zero(req_i.fp_row_sum_q))
                  begin begin rsp_o.math_force_zero_d = (32'd0) == 0; rsp_o.write_mask.math_force_zero_q = 1'b1; end begin rsp_o.math_action_d = MA_F2I; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                else
                  begin begin rsp_o.math_action_d = MA_SOFT_VALUE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end

              MA_LANE_ADD: begin
                case (req_i.slice_lane_index)
                  2'd0: begin rsp_o.fp_lane_sum_d[0] = req_i.math_rsp_result; rsp_o.write_mask.fp_lane_sum_q[0] = 1'b1; end
                  2'd1: begin rsp_o.fp_lane_sum_d[1] = req_i.math_rsp_result; rsp_o.write_mask.fp_lane_sum_q[1] = 1'b1; end
                  2'd2: begin rsp_o.fp_lane_sum_d[2] = req_i.math_rsp_result; rsp_o.write_mask.fp_lane_sum_q[2] = 1'b1; end
                  default: begin rsp_o.fp_lane_sum_d[3] = req_i.math_rsp_result; rsp_o.write_mask.fp_lane_sum_q[3] = 1'b1; end
                endcase
                rsp_o.state_d = ST_ADVANCE;
              end

              MA_NORM_SQUARE:
                begin begin rsp_o.math_action_d = MA_LANE_ADD; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

              MA_NORM_CENTER: begin
                if (req_i.phase_q == PH_NORM_VAR) begin
                  begin rsp_o.fp_tmp0_d = req_i.math_rsp_result; rsp_o.write_mask.fp_tmp0_q = 1'b1; end
                  begin begin rsp_o.math_action_d = MA_NORM_SQUARE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                end else
                  begin begin rsp_o.math_action_d = MA_NORM_BASE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end

              MA_NORM_BASE:
                begin begin rsp_o.math_action_d = MA_NORM_SCALED; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

              MA_NORM_SCALED:
                begin begin rsp_o.math_action_d = MA_NORM_VALUE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

              MA_WELFORD_DELTA: begin
                begin rsp_o.fp_tmp0_d = req_i.math_rsp_result; rsp_o.write_mask.fp_tmp0_q = 1'b1; end
                begin begin rsp_o.math_action_d = MA_WELFORD_COUNT_FP; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end

              MA_WELFORD_COUNT_FP:
                begin begin rsp_o.math_action_d = MA_WELFORD_COUNT_INV; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

              MA_WELFORD_COUNT_INV:
                begin begin rsp_o.math_action_d = MA_WELFORD_MEAN_STEP; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

              MA_WELFORD_MEAN_STEP:
                begin begin rsp_o.math_action_d = MA_WELFORD_MEAN_NEW; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

              MA_WELFORD_MEAN_NEW: begin
                begin rsp_o.fp_tmp1_d = req_i.math_rsp_result; rsp_o.write_mask.fp_tmp1_q = 1'b1; end
                begin begin rsp_o.math_action_d = MA_WELFORD_X_DIFF; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end

              MA_WELFORD_X_DIFF:
                begin begin rsp_o.math_action_d = MA_WELFORD_M2_TERM; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

              MA_WELFORD_M2_TERM:
                begin begin rsp_o.math_action_d = MA_WELFORD_DONE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

              MA_WELFORD_DONE: begin
                begin rsp_o.fp_row_mean_d = req_i.fp_tmp1_q; rsp_o.write_mask.fp_row_mean_q = 1'b1; end
                begin rsp_o.fp_row_sumsq_d = req_i.math_rsp_result; rsp_o.write_mask.fp_row_sumsq_q = 1'b1; end
                rsp_o.state_d = ST_ADVANCE;
              end

              MA_TOTAL_01: begin
                begin rsp_o.fp_tmp0_d = req_i.math_rsp_result; rsp_o.write_mask.fp_tmp0_q = 1'b1; end
                begin begin rsp_o.math_action_d = MA_TOTAL_23; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end

              MA_TOTAL_23: begin
                begin rsp_o.fp_tmp1_d = req_i.math_rsp_result; rsp_o.write_mask.fp_tmp1_q = 1'b1; end
                begin begin rsp_o.math_action_d = MA_TOTAL_FINAL; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end

              MA_TOTAL_FINAL: begin
                begin rsp_o.fp_tmp2_d = req_i.math_rsp_result; rsp_o.write_mask.fp_tmp2_q = 1'b1; end
                if (req_i.phase_q == PH_SOFT_SUM) begin
                  begin rsp_o.fp_row_sum_d = req_i.math_rsp_result; rsp_o.write_mask.fp_row_sum_q = 1'b1; end
                  begin begin rsp_o.math_action_d = MA_COUNT_INV; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                end else if (req_i.phase_q == PH_NORM_VAR)
                  begin begin rsp_o.math_action_d = MA_VARIANCE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                else
                  begin begin rsp_o.math_action_d = MA_COUNT_FP; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end

              MA_COUNT_FP:
                begin begin rsp_o.math_action_d = MA_COUNT_INV; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

              MA_COUNT_INV: begin
                if (req_i.phase_q == PH_SOFT_SUM) begin
                  begin rsp_o.fp_row_inverse_d = req_i.math_rsp_result; rsp_o.write_mask.fp_row_inverse_q = 1'b1; end
                  if (req_i.slice_mode) begin
                    begin rsp_o.slice_phase_d = SLICE_PHASE_OUTPUT; rsp_o.write_mask.slice_phase_q = 1'b1; end
                    begin rsp_o.slice_output_count_d = 32'd0; rsp_o.write_mask.slice_output_count_q = 1'b1; end
                    rsp_o.status_d = NPU_STATUS_SUCCESS;
                    rsp_o.state_d = ST_DONE;
                  end else begin
                    begin rsp_o.phase_d = PH_SOFT_OUT; rsp_o.write_mask.phase_q = 1'b1; end
                    rsp_o.state_d = ST_ELEMENT_BEGIN;
                  end
                end else begin
                  begin rsp_o.fp_active_inverse_d = req_i.math_rsp_result; rsp_o.write_mask.fp_active_inverse_q = 1'b1; end
                  if (req_i.layer_norm_mode && req_i.desc_fields.stats_mode == 0)
                    begin begin rsp_o.math_action_d = MA_MEAN_DONE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                  else
                    begin begin rsp_o.math_action_d = MA_VARIANCE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                end
              end

              MA_MEAN_DONE: begin
                begin rsp_o.fp_row_mean_d = req_i.math_rsp_result; rsp_o.write_mask.fp_row_mean_q = 1'b1; end
                begin rsp_o.fp_lane_sum_d[0] = 32'd0; rsp_o.write_mask.fp_lane_sum_q[0] = 1'b1; end
                begin rsp_o.fp_lane_sum_d[1] = 32'd0; rsp_o.write_mask.fp_lane_sum_q[1] = 1'b1; end
                begin rsp_o.fp_lane_sum_d[2] = 32'd0; rsp_o.write_mask.fp_lane_sum_q[2] = 1'b1; end
                begin rsp_o.fp_lane_sum_d[3] = 32'd0; rsp_o.write_mask.fp_lane_sum_q[3] = 1'b1; end
                begin rsp_o.phase_d = PH_NORM_VAR; rsp_o.write_mask.phase_q = 1'b1; end
                begin rsp_o.col_d = '0; rsp_o.write_mask.col_q = 1'b1; end
                if (req_i.slice_mode) begin
                  begin rsp_o.slice_phase_d = SLICE_PHASE_REDUCE1; rsp_o.write_mask.slice_phase_q = 1'b1; end
                  begin rsp_o.slice_phase_count_d = 32'd0; rsp_o.write_mask.slice_phase_count_q = 1'b1; end
                  rsp_o.status_d = NPU_STATUS_SUCCESS;
                  rsp_o.state_d = ST_DONE;
                end else
                  rsp_o.state_d = ST_ELEMENT_BEGIN;
              end

              MA_VARIANCE: begin

                begin begin rsp_o.math_action_d = MA_VARIANCE_EPSILON; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end

              MA_VARIANCE_EPSILON:
                begin begin rsp_o.math_action_d = MA_INVSTD; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end

              MA_INVSTD: begin
                begin rsp_o.fp_row_invstd_d = req_i.math_rsp_result; rsp_o.write_mask.fp_row_invstd_q = 1'b1; end
                if (req_i.slice_mode) begin
                  begin rsp_o.slice_phase_d = SLICE_PHASE_OUTPUT; rsp_o.write_mask.slice_phase_q = 1'b1; end
                  begin rsp_o.slice_output_count_d = 32'd0; rsp_o.write_mask.slice_output_count_q = 1'b1; end
                  rsp_o.status_d = NPU_STATUS_SUCCESS;
                  rsp_o.state_d = ST_DONE;
                end else begin
                  begin rsp_o.phase_d = PH_NORM_OUT; rsp_o.write_mask.phase_q = 1'b1; end
                  begin rsp_o.col_d = '0; rsp_o.write_mask.col_q = 1'b1; end
                  rsp_o.state_d = ST_ELEMENT_BEGIN;
                end
              end

              MA_QFP32_RECIP_SCALE: begin
                begin rsp_o.qfp32_recip_scale_d = req_i.math_rsp_result; rsp_o.write_mask.qfp32_recip_scale_q = 1'b1; end
                rsp_o.state_d = ST_ROW_INIT;
              end

              MA_F2I: begin
                begin rsp_o.f2i_dst_dtype_d = req_i.dst_dtype; rsp_o.write_mask.f2i_dst_dtype_q = 1'b1; end
                begin rsp_o.f2i_overflow_mode_d = req_i.desc_fields.overflow_mode; rsp_o.write_mask.f2i_overflow_mode_q = 1'b1; end
                begin rsp_o.f2i_phase_d = req_i.phase_q; rsp_o.write_mask.f2i_phase_q = 1'b1; end
                begin rsp_o.f2i_dst_addr_d = req_i.current_dst_addr_q; rsp_o.write_mask.f2i_dst_addr_q = 1'b1; end
                rsp_o.state_d = ST_F2I_WAIT;
              end

              default:
                begin rsp_o.status_d = NPU_STATUS_BAD_DESC; rsp_o.fault_addr_d = {27'd0, req_i.current_dst_addr_q}; rsp_o.state_d = ST_DONE; end
            endcase
          end

        ST_F2I_WAIT: begin
          if (req_i.f2i_valid) begin
            case (req_i.f2i_dst_dtype_q)
              NPU_DTYPE_INT4: begin
                output_overflow =
                  req_i.f2i_value < -34'sd8 || req_i.f2i_value > 34'sd7;
                if (req_i.f2i_value < -34'sd8)
                  begin rsp_o.result_d = -64'sd8; rsp_o.write_mask.result_q = 1'b1; end
                else if (req_i.f2i_value > 34'sd7)
                  begin rsp_o.result_d = 64'sd7; rsp_o.write_mask.result_q = 1'b1; end
                else
                  begin rsp_o.result_d = {{30{req_i.f2i_value[33]}}, req_i.f2i_value}; rsp_o.write_mask.result_q = 1'b1; end
              end
              NPU_DTYPE_INT8: begin
                output_overflow =
                  req_i.f2i_value < -34'sd128 || req_i.f2i_value > 34'sd127;
                if (req_i.f2i_value < -34'sd128)
                  begin rsp_o.result_d = -64'sd128; rsp_o.write_mask.result_q = 1'b1; end
                else if (req_i.f2i_value > 34'sd127)
                  begin rsp_o.result_d = 64'sd127; rsp_o.write_mask.result_q = 1'b1; end
                else
                  begin rsp_o.result_d = {{30{req_i.f2i_value[33]}}, req_i.f2i_value}; rsp_o.write_mask.result_q = 1'b1; end
              end
              NPU_DTYPE_INT16: begin
                output_overflow =
                  req_i.f2i_value < -34'sd32768 || req_i.f2i_value > 34'sd32767;
                if (req_i.f2i_value < -34'sd32768)
                  begin rsp_o.result_d = -64'sd32768; rsp_o.write_mask.result_q = 1'b1; end
                else if (req_i.f2i_value > 34'sd32767)
                  begin rsp_o.result_d = 64'sd32767; rsp_o.write_mask.result_q = 1'b1; end
                else
                  begin rsp_o.result_d = {{30{req_i.f2i_value[33]}}, req_i.f2i_value}; rsp_o.write_mask.result_q = 1'b1; end
              end
              default: begin
                output_overflow =
                  req_i.f2i_value < -34'sd2147483648 || req_i.f2i_value > 34'sd2147483647;
                if (req_i.f2i_value < -34'sd2147483648)
                  begin rsp_o.result_d = -64'sd2147483648; rsp_o.write_mask.result_q = 1'b1; end
                else if (req_i.f2i_value > 34'sd2147483647)
                  begin rsp_o.result_d = 64'sd2147483647; rsp_o.write_mask.result_q = 1'b1; end
                else
                  begin rsp_o.result_d = {{30{req_i.f2i_value[33]}}, req_i.f2i_value}; rsp_o.write_mask.result_q = 1'b1; end
              end
            endcase
            if (req_i.qfp32_requant_mode) begin
              if (req_i.f2i_value < req_i.qfp32_activation_min)
                begin rsp_o.result_d = {{32{req_i.qparam_q[3][31]}}, $signed(req_i.qparam_q[3])}; rsp_o.write_mask.result_q = 1'b1; end
              else if (req_i.f2i_value > req_i.qfp32_activation_max)
                begin rsp_o.result_d = {{32{req_i.qparam_q[4][31]}}, $signed(req_i.qparam_q[4])}; rsp_o.write_mask.result_q = 1'b1; end
            end
            if (req_i.qact_lut_build_active_q) begin
              rsp_o.qact_lut_store_d = 1'b1;
              rsp_o.qact_lut_store_index_d = req_i.qact_lut_build_index_q;
              rsp_o.qact_lut_store_value_d = rsp_o.result_d[7:0];
              rsp_o.state_d = ST_QACT_LUT_STORE;
            end else if (req_i.f2i_phase_q == PH_ELEMENT &&
                (output_overflow || req_i.f2i_exceptional) &&
                req_i.f2i_overflow_mode_q == 1) begin
              rsp_o.status_d = NPU_STATUS_NUMERIC_EXCEPTION;
              rsp_o.fault_addr_d = {27'd0, req_i.f2i_dst_addr_q};
              rsp_o.state_d = ST_DONE;
            end else if (crosses_beat(
                       req_i.f2i_dst_addr_q[2:0], req_i.f2i_dst_dtype_q
                     )) begin
              rsp_o.status_d = NPU_STATUS_ADDR_FAULT;
              rsp_o.fault_addr_d = {27'd0, req_i.f2i_dst_addr_q};
              rsp_o.state_d = ST_DONE;
            end else begin
              rsp_o.state_d = ST_WRITE_REQ;
            end
          end
        end

        ST_QACT_LUT_STORE: begin
          if (req_i.qact_lut_build_index_q == 8'hff) begin
            begin rsp_o.qact_lut_build_active_d = 1'b0; rsp_o.write_mask.qact_lut_build_active_q = 1'b1; end
            begin rsp_o.qact_lut_cache_valid_d = 1'b1; rsp_o.write_mask.qact_lut_cache_valid_q = 1'b1; end
            begin rsp_o.qact_lut_cache_params_addr_d = req_i.desc_fields.qparams_base[19:0]; rsp_o.write_mask.qact_lut_cache_params_addr_q = 1'b1; end
            for (int index = 0; index < 7; index++)
              begin rsp_o.qact_lut_cache_key_d[index] = $signed(req_i.qparam_q[index]); rsp_o.write_mask.qact_lut_cache_key_q[index] = 1'b1; end
            rsp_o.state_d = ST_ROW_INIT;
          end else begin
            begin rsp_o.qact_lut_build_index_d = req_i.qact_lut_build_index_q + 1'b1; rsp_o.write_mask.qact_lut_build_index_q = 1'b1; end
            begin rsp_o.math_force_zero_d = 1'b0; rsp_o.write_mask.math_force_zero_q = 1'b1; end
            begin rsp_o.math_action_d = MA_SRC0_I2F; rsp_o.write_mask.math_action_q = 1'b1; end
            rsp_o.state_d = ST_MATH_REQ;
          end
        end

      default: begin end
    endcase
  end
endmodule
