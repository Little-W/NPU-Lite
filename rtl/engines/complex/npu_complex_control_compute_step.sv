// 整数运算、量化乘移流水和统计归约。纯组合阶段，不增加请求延迟或寄存级。
module npu_complex_control_compute_step (
  input npu_complex_control_step_pkg::complex_compute_step_req_t req_i,
  output npu_complex_control_step_pkg::complex_compute_step_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_complex_controller_pkg::*;
  import npu_complex_math_seq_pkg::*;
  import npu_complex_control_step_pkg::*;
  always_comb begin
    logic signed [63:0] next_stat;
    logic output_overflow;
    logic signed [31:0] qinput;
    logic signed [31:0] qshift;
    rsp_o.math_action_d = req_i.math_action_q;
    rsp_o.state_d = req_i.state_q;
    rsp_o.math_force_zero_d = req_i.math_force_zero_q;
    rsp_o.status_d = NPU_STATUS_SUCCESS;
    rsp_o.fault_addr_d = 48'd0;
    rsp_o.phase_d = req_i.phase_q;
    rsp_o.current_dst_addr_d = req_i.current_dst_addr_q;
    rsp_o.stat_sum_d = req_i.stat_sum_q;
    rsp_o.stat_sumsq_d = req_i.stat_sumsq_q;
    rsp_o.stat_max_d = req_i.stat_max_q;
    rsp_o.stat_argmax_index_d = req_i.stat_argmax_index_q;
    rsp_o.stat_sumsq_overflow_d = req_i.stat_sumsq_overflow_q;
    rsp_o.fp_row_max_d = req_i.fp_row_max_q;
    rsp_o.slice_total_count_d = req_i.slice_total_count_q;
    rsp_o.fp_src0_d = req_i.fp_src0_q;
    rsp_o.fp_src1_d = req_i.fp_src1_q;
    rsp_o.fp_src2_d = req_i.fp_src2_q;
    rsp_o.fp_tmp0_d = req_i.fp_tmp0_q;
    rsp_o.result_d = req_i.result_q;
    rsp_o.qvalue0_d = req_i.qvalue0_q;
    rsp_o.qvalue1_d = req_i.qvalue1_q;
    rsp_o.qstep_d = req_i.qstep_q;
    rsp_o.qraw_d = req_i.qraw_q;
    rsp_o.qoffset_d = req_i.qoffset_q;
    rsp_o.qmin_d = req_i.qmin_q;
    rsp_o.qmax_d = req_i.qmax_q;
    rsp_o.qleft_d = req_i.qleft_q;
    rsp_o.qright_d = req_i.qright_q;
    rsp_o.qexponent_d = req_i.qexponent_q;
    rsp_o.qhigh_d = req_i.qhigh_q;
    rsp_o.qhigh_increment_d = req_i.qhigh_increment_q;
    rsp_o.qoutput_d = req_i.qoutput_q;
    rsp_o.stat_square_d = req_i.stat_square_q;
    rsp_o.stat_square_last_d = req_i.stat_square_last_q;
    rsp_o.stat_square_overflow_mode_d = req_i.stat_square_overflow_mode_q;
    next_stat = '0;
    output_overflow = '0;
    qinput = '0;
    qshift = '0;
    case (req_i.state_q)
        ST_COMPUTE: begin
          if (req_i.qact_lut_lookup_active) begin
            rsp_o.result_d = {{56{req_i.qact_lut_scalar_value[7]}},
                        req_i.qact_lut_scalar_value};
            rsp_o.state_d = ST_WRITE_REQ;
          end else if (req_i.qfp32_requant_mode) begin
            rsp_o.fp_tmp0_d = req_i.src0_value_q[31:0];
            rsp_o.math_force_zero_d = req_i.src0_value_q[30:0] == 31'd0;
            rsp_o.math_action_d = MA_F2I;
            rsp_o.state_d = ST_MATH_REQ;
          end else if (req_i.qadd_mode || req_i.qmul_mode || req_i.qrequant_mode) begin
            rsp_o.qvalue0_d = $signed(req_i.src0_value_q[31:0]) +
              (req_i.qrequant_mode ? 32'sd0 : $signed(req_i.qparam_q[1]));
            rsp_o.qvalue1_d = $signed(req_i.src1_value_q[31:0]) + $signed(req_i.qparam_q[2]);
            rsp_o.qstep_d = req_i.qadd_mode ? 2'd0 : 2'd3;
            rsp_o.qraw_d = req_i.qmul_mode;
            rsp_o.qoffset_d = $signed(req_i.qparam_q[req_i.qrequant_mode ? 1 : 3]);
            rsp_o.qmin_d = $signed(req_i.qparam_q[req_i.qadd_mode ? 11 : (req_i.qmul_mode ? 6 : 4)]);
            rsp_o.qmax_d = $signed(req_i.qparam_q[req_i.qadd_mode ? 12 : (req_i.qmul_mode ? 7 : 5)]);
            if (req_i.qmul_mode) begin
              rsp_o.qleft_d = $signed(req_i.src0_value_q[31:0]) + $signed(req_i.qparam_q[1]);
              rsp_o.qright_d = $signed(req_i.src1_value_q[31:0]) + $signed(req_i.qparam_q[2]);
            end
            rsp_o.state_d = ST_QPREP;
          end else if (req_i.phase_q == PH_STAT_ACC) begin
            if (req_i.desc_fields.function_mode == 9) begin
              rsp_o.qleft_d = req_i.stat_square_operand;
              rsp_o.qright_d = req_i.stat_square_operand;
              rsp_o.state_d = ST_STAT_SQUARE;
            end else begin
              if (req_i.desc_fields.function_mode == 7)
                next_stat = req_i.stat_sum_q + req_i.src0_stat_value;
              else if (req_i.desc_fields.function_mode == 20 && req_i.internal_fp32_enable)
                next_stat = req_i.stat_max_q;
              else
                next_stat =
                  ((!req_i.slice_mode && req_i.col_q == 0) ||
                   (req_i.slice_mode && req_i.slice_total_count_q == 0 && req_i.col_q == 0) ||
                   req_i.src0_stat_value > req_i.stat_max_q) ?
                  req_i.src0_stat_value : req_i.stat_max_q;
              if (req_i.desc_fields.function_mode == 7)
                rsp_o.stat_sum_d = next_stat;
              else begin
                if (req_i.desc_fields.function_mode == 20 && req_i.internal_fp32_enable) begin
                  if (fp32_is_nan(req_i.src0_value_q[31:0]) ||
                      fp32_is_inf(req_i.src0_value_q[31:0])) begin
                    rsp_o.status_d = NPU_STATUS_NUMERIC_EXCEPTION;
                    rsp_o.fault_addr_d = {27'd0, req_i.src0_addr_q};
                    rsp_o.state_d = ST_DONE;
                  end else if ((!req_i.slice_mode && req_i.col_q == 0) ||
                               (req_i.slice_mode &&
                                req_i.slice_total_count_q == 0 && req_i.col_q == 0) ||
                               fp32_less_than(
                                 req_i.fp_row_max_q, req_i.src0_value_q[31:0])) begin
                    rsp_o.fp_row_max_d = req_i.src0_value_q[31:0];
                    rsp_o.stat_argmax_index_d =
                      (req_i.slice_mode ? req_i.slice_total_count_q : 32'd0) +
                      {23'd0, req_i.col_q};
                  end
                end else
                  rsp_o.stat_max_d = next_stat;
                if (req_i.desc_fields.function_mode == 20 &&
                    !req_i.internal_fp32_enable &&
                    ((!req_i.slice_mode && req_i.col_q == 0) ||
                     (req_i.slice_mode && req_i.slice_total_count_q == 0 && req_i.col_q == 0) ||
                     req_i.src0_stat_value > req_i.stat_max_q))
                  rsp_o.stat_argmax_index_d =
                    (req_i.slice_mode ? req_i.slice_total_count_q : 32'd0) +
                    {23'd0, req_i.col_q};
              end

              if (rsp_o.state_d != ST_DONE && req_i.col_q + 1 == req_i.active_columns) begin
                if (req_i.slice_mode)
                  rsp_o.slice_total_count_d =
                    req_i.slice_total_count_q + {23'd0, req_i.active_columns};
                if (req_i.slice_mode && !req_i.slice_role_final) begin
                  rsp_o.status_d = NPU_STATUS_SUCCESS;
                  rsp_o.state_d = ST_DONE;
                end else
                  rsp_o.state_d = ST_STAT_FINISH;
              end else
                rsp_o.state_d = ST_ADVANCE;
            end
          end else if (req_i.raw_fp32_norm) begin
            /* Values arrive as binary32 payloads, so bypass the I2F stage.
             * The following reduction/rsqrt/FMA actions are unchanged and
             * still use the shared math pipeline. */
            rsp_o.fp_src0_d = req_i.src0_value_q[31:0];
            if (req_i.phase_q == PH_NORM_OUT) begin
              rsp_o.fp_src1_d = req_i.src1_value_q[31:0];
              if (req_i.layer_norm_mode)
                rsp_o.fp_src2_d = req_i.src2_value_q[31:0];
            end
            if (req_i.phase_q == PH_NORM_ACC) begin
              if (req_i.layer_norm_mode && req_i.desc_fields.stats_mode == 1)
                begin rsp_o.math_action_d = MA_WELFORD_DELTA; rsp_o.state_d = ST_MATH_REQ; end
              else if (req_i.desc_fields.function_mode == 6)
                begin rsp_o.math_action_d = MA_NORM_SQUARE; rsp_o.state_d = ST_MATH_REQ; end
              else
                begin rsp_o.math_action_d = MA_LANE_ADD; rsp_o.state_d = ST_MATH_REQ; end
            end else if (req_i.phase_q == PH_NORM_VAR)
              begin rsp_o.math_action_d = MA_NORM_CENTER; rsp_o.state_d = ST_MATH_REQ; end
            else if (req_i.layer_norm_mode)
              begin rsp_o.math_action_d = MA_NORM_CENTER; rsp_o.state_d = ST_MATH_REQ; end
            else
              begin rsp_o.math_action_d = MA_NORM_BASE; rsp_o.state_d = ST_MATH_REQ; end
          end else begin
            begin rsp_o.math_action_d = MA_SRC0_I2F; rsp_o.state_d = ST_MATH_REQ; end
          end
        end

        ST_STAT_FINISH: begin
          next_stat = req_i.desc_fields.function_mode == 7 ? req_i.stat_sum_q :
              req_i.desc_fields.function_mode == 9 ? req_i.stat_sumsq_q : req_i.stat_max_q;
          output_overflow = req_i.desc_fields.function_mode == 20 ? 1'b0 :
              req_i.desc_fields.function_mode == 9 ? req_i.stat_sumsq_overflow_q :
              next_stat < dtype_min(NPU_DTYPE_INT32) ||
              next_stat > dtype_max(NPU_DTYPE_INT32);
          if (output_overflow &&
              (req_i.desc_fields.function_mode == 9
                 ? req_i.stat_square_overflow_mode_q : req_i.desc_fields.overflow_mode) == 1)
            begin rsp_o.status_d = NPU_STATUS_NUMERIC_EXCEPTION; rsp_o.fault_addr_d = {27'd0, req_i.stat_dst_addr_q}; rsp_o.state_d = ST_DONE; end
          else begin
            if (req_i.desc_fields.function_mode == 20)
              rsp_o.result_d = {32'd0, req_i.stat_argmax_index_q};
            else if (req_i.desc_fields.function_mode == 9 && output_overflow &&
                     req_i.stat_square_overflow_mode_q != 2)
              rsp_o.result_d = dtype_max(NPU_DTYPE_INT32);
            else
              rsp_o.result_d = (req_i.desc_fields.function_mode == 9
                  ? req_i.stat_square_overflow_mode_q : req_i.desc_fields.overflow_mode) == 2 ?
                wrap_to_dtype(next_stat[31:0], NPU_DTYPE_INT32) :
                clip_to_dtype(next_stat, NPU_DTYPE_INT32);
            rsp_o.phase_d = PH_STAT_OUT;
            rsp_o.current_dst_addr_d = req_i.stat_dst_addr_q;
            if (crosses_beat(req_i.stat_dst_addr_q[2:0], NPU_DTYPE_INT32))
              begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.stat_dst_addr_q}; rsp_o.state_d = ST_DONE; end
            else
              rsp_o.state_d = ST_WRITE_REQ;
          end
        end

        ST_QPREP: begin
          if (req_i.qraw_q) begin
            rsp_o.qvalue0_d = req_i.qfull_product[31:0];
            rsp_o.qraw_d = 1'b0;
          end else if (req_i.qadd_mode) begin
            qinput = req_i.qstep_q == 0 ? req_i.qvalue0_q :
                     req_i.qstep_q == 1 ? req_i.qvalue1_q : req_i.qvalue0_q + req_i.qvalue1_q;
            rsp_o.qleft_d = req_i.qstep_q == 2 ? qinput :
                       qinput <<< req_i.qparam_q[10][4:0];
            rsp_o.qright_d = $signed(req_i.qparam_q[4 + {30'd0, req_i.qstep_q}]);
            rsp_o.qexponent_d = 5'(-$signed(req_i.qparam_q[7 + {30'd0, req_i.qstep_q}]));
          end else begin
            qshift = $signed(req_i.qparam_q[req_i.qrequant_mode ? 3 : 5]);
            rsp_o.qleft_d = qshift > 0 ? req_i.qvalue0_q <<< qshift[4:0] : req_i.qvalue0_q;
            rsp_o.qright_d = $signed(req_i.qparam_q[req_i.qrequant_mode ? 2 : 4]);
            rsp_o.qexponent_d = qshift > 0 ? 5'd0 : 5'(-qshift);
          end
          rsp_o.state_d = req_i.qraw_q ? ST_QPREP : ST_QMULT;
          if (!req_i.qadd_mode && ((req_i.qraw_q && (req_i.qvalue0_q == 0 || req_i.qvalue1_q == 0)) ||
              (!req_i.qraw_q && (req_i.qvalue0_q == 0 || $signed(req_i.qparam_q[req_i.qrequant_mode ? 2 : 4]) == 0)))) begin
            rsp_o.qoutput_d = {req_i.qoffset_q[31], req_i.qoffset_q};
            rsp_o.state_d = ST_QCLAMP;
          end
        end

        ST_QMULT: begin
          // SRDHM equals the high product plus its rounding bit, including
          // negative halfway values. The sole saturating case is MIN * MIN.
          // Keep the long multiply cone separate from the 32-bit rounding
          // carry and the following variable shift.
          rsp_o.qhigh_d = req_i.qleft_q == 32'sh8000_0000 && req_i.qright_q == 32'sh8000_0000
              ? 32'sh7fff_ffff : $signed(req_i.qfull_product[62:31]);
          rsp_o.qhigh_increment_d = !(req_i.qleft_q == 32'sh8000_0000 && req_i.qright_q == 32'sh8000_0000)
              && req_i.qfull_product[30];
          rsp_o.state_d = ST_QHIGH_INCREMENT;
        end

        ST_QHIGH_INCREMENT: begin
          rsp_o.qhigh_d = req_i.qhigh_q + {31'd0, req_i.qhigh_increment_q};
          rsp_o.qhigh_increment_d = 1'b0;
          rsp_o.state_d = ST_QROUND;
        end

        ST_QROUND: begin
          if (req_i.qadd_mode && req_i.qstep_q < 2) begin
            if (req_i.qstep_q == 0) rsp_o.qvalue0_d = req_i.qrounded;
            else rsp_o.qvalue1_d = req_i.qrounded;
            rsp_o.qstep_d = req_i.qstep_q + 1'b1;
            rsp_o.state_d = ST_QPREP;
          end else begin
            rsp_o.qoutput_d = $signed({req_i.qrounded[31], req_i.qrounded}) +
                        $signed({req_i.qoffset_q[31], req_i.qoffset_q});
            rsp_o.state_d = ST_QCLAMP;
          end
        end

        ST_QCLAMP: begin
          if (req_i.qoutput_q < $signed({req_i.qmin_q[31], req_i.qmin_q}))
            rsp_o.result_d = {{32{req_i.qmin_q[31]}}, req_i.qmin_q};
          else if (req_i.qoutput_q > $signed({req_i.qmax_q[31], req_i.qmax_q}))
            rsp_o.result_d = {{32{req_i.qmax_q[31]}}, req_i.qmax_q};
          else
            rsp_o.result_d = {{31{req_i.qoutput_q[32]}}, req_i.qoutput_q};
          rsp_o.state_d = ST_WRITE_REQ;
        end

        ST_STAT_SQUARE: begin
          // A signed INT32 square is nonnegative and fits in 63 bits,
          // including INT32_MIN squared (2^62).
          rsp_o.stat_square_d = {1'b0, req_i.qfull_product};
          rsp_o.stat_square_last_d = req_i.col_q + 1 == req_i.active_columns;
          rsp_o.stat_square_overflow_mode_d = req_i.desc_fields.overflow_mode;
          rsp_o.state_d = ST_STAT_ACCUM;
        end

        ST_STAT_ACCUM: begin
          next_stat = req_i.stat_sumsq_q + req_i.stat_square_q;
          rsp_o.stat_sumsq_d = next_stat;
          output_overflow =
            req_i.stat_sumsq_overflow_q || |next_stat[63:31];
          rsp_o.stat_sumsq_overflow_d = output_overflow;
          if (req_i.stat_square_last_q) begin
            if (req_i.slice_mode)
              rsp_o.slice_total_count_d =
                req_i.slice_total_count_q + {23'd0, req_i.active_columns};
            if (req_i.slice_mode && !req_i.slice_role_final) begin
              rsp_o.status_d = NPU_STATUS_SUCCESS;
              rsp_o.state_d = ST_DONE;
            end else
              rsp_o.state_d = ST_STAT_FINISH;
          end else
            rsp_o.state_d = ST_ADVANCE;
        end

      default: begin end
    endcase
  end
endmodule
