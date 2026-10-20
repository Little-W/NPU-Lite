// 整数运算、量化乘移流水和统计归约。纯组合阶段，不增加请求延迟或寄存级。
module npu_complex_control_compute_step (
  input npu_complex_control_step_pkg::complex_compute_step_req_t req_i,
  output npu_complex_control_step_pkg::complex_compute_step_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_complex_controller_pkg::*;
  import npu_complex_control_step_pkg::*;
  always_comb begin
    logic signed [63:0] next_stat;
    logic output_overflow;
    logic signed [31:0] qinput;
    logic signed [31:0] qshift;
    rsp_o.write_mask = '0;
    rsp_o.math_action_d = math_action_t'('x);
    rsp_o.state_d = req_i.state_q;
    rsp_o.math_force_zero_d = 'x;
    rsp_o.status_d = NPU_STATUS_SUCCESS;
    rsp_o.fault_addr_d = 48'd0;
    rsp_o.phase_d = 'x;
    rsp_o.current_dst_addr_d = 'x;
    rsp_o.stat_sum_d = 'x;
    rsp_o.stat_sumsq_d = req_i.stat_sumsq_q;
    rsp_o.stat_max_d = 'x;
    rsp_o.stat_argmax_index_d = 'x;
    rsp_o.stat_sumsq_overflow_d = 'x;
    rsp_o.fp_row_max_d = 'x;
    rsp_o.slice_total_count_d = 'x;
    rsp_o.fp_src0_d = 'x;
    rsp_o.fp_src1_d = 'x;
    rsp_o.fp_src2_d = 'x;
    rsp_o.fp_tmp0_d = 'x;
    rsp_o.result_d = 'x;
    rsp_o.qvalue0_d = 'x;
    rsp_o.qvalue1_d = 'x;
    rsp_o.qstep_d = 'x;
    rsp_o.qraw_d = 'x;
    rsp_o.qoffset_d = 'x;
    rsp_o.qmin_d = 'x;
    rsp_o.qmax_d = 'x;
    rsp_o.qleft_d = 'x;
    rsp_o.qright_d = 'x;
    rsp_o.qexponent_d = 'x;
    rsp_o.qhigh_d = 'x;
    rsp_o.qhigh_increment_d = 'x;
    rsp_o.qoutput_d = 'x;
    rsp_o.stat_square_d = 'x;
    rsp_o.stat_square_last_d = 'x;
    rsp_o.stat_square_overflow_mode_d = 'x;
    next_stat = '0;
    output_overflow = '0;
    qinput = '0;
    qshift = '0;
    case (req_i.state_q)
        ST_COMPUTE: begin
          if (req_i.qact_lut_lookup_active) begin
            begin rsp_o.result_d = {{56{req_i.qact_lut_scalar_value[7]}},
                        req_i.qact_lut_scalar_value}; rsp_o.write_mask.result_q = 1'b1; end
            rsp_o.state_d = ST_WRITE_REQ;
          end else if (req_i.qfp32_requant_mode) begin
            begin rsp_o.fp_tmp0_d = req_i.src0_value_q[31:0]; rsp_o.write_mask.fp_tmp0_q = 1'b1; end
            begin rsp_o.math_force_zero_d = req_i.src0_value_q[30:0] == 31'd0; rsp_o.write_mask.math_force_zero_q = 1'b1; end
            begin rsp_o.math_action_d = MA_F2I; rsp_o.write_mask.math_action_q = 1'b1; end
            rsp_o.state_d = ST_MATH_REQ;
          end else if (req_i.qadd_mode || req_i.qmul_mode || req_i.qrequant_mode) begin
            begin rsp_o.qvalue0_d = $signed(req_i.src0_value_q[31:0]) +
              (req_i.qrequant_mode ? 32'sd0 : $signed(req_i.qparam_q[1])); rsp_o.write_mask.qvalue0_q = 1'b1; end
            begin rsp_o.qvalue1_d = $signed(req_i.src1_value_q[31:0]) + $signed(req_i.qparam_q[2]); rsp_o.write_mask.qvalue1_q = 1'b1; end
            begin rsp_o.qstep_d = req_i.qadd_mode ? 2'd0 : 2'd3; rsp_o.write_mask.qstep_q = 1'b1; end
            begin rsp_o.qraw_d = req_i.qmul_mode; rsp_o.write_mask.qraw_q = 1'b1; end
            begin rsp_o.qoffset_d = $signed(req_i.qparam_q[req_i.qrequant_mode ? 1 : 3]); rsp_o.write_mask.qoffset_q = 1'b1; end
            begin rsp_o.qmin_d = $signed(req_i.qparam_q[req_i.qadd_mode ? 11 : (req_i.qmul_mode ? 6 : 4)]); rsp_o.write_mask.qmin_q = 1'b1; end
            begin rsp_o.qmax_d = $signed(req_i.qparam_q[req_i.qadd_mode ? 12 : (req_i.qmul_mode ? 7 : 5)]); rsp_o.write_mask.qmax_q = 1'b1; end
            if (req_i.qmul_mode) begin
              begin rsp_o.qleft_d = $signed(req_i.src0_value_q[31:0]) + $signed(req_i.qparam_q[1]); rsp_o.write_mask.qleft_q = 1'b1; end
              begin rsp_o.qright_d = $signed(req_i.src1_value_q[31:0]) + $signed(req_i.qparam_q[2]); rsp_o.write_mask.qright_q = 1'b1; end
            end
            rsp_o.state_d = ST_QPREP;
          end else if (req_i.phase_q == PH_STAT_ACC) begin
            if ((req_i.function_code == 5'd9)) begin
              begin rsp_o.qleft_d = req_i.stat_square_operand; rsp_o.write_mask.qleft_q = 1'b1; end
              begin rsp_o.qright_d = req_i.stat_square_operand; rsp_o.write_mask.qright_q = 1'b1; end
              rsp_o.state_d = ST_STAT_SQUARE;
            end else begin
              if ((req_i.function_code == 5'd7))
                next_stat = req_i.stat_sum_q + req_i.src0_stat_value;
              else if ((req_i.function_code == 5'd20) && req_i.internal_fp32_enable)
                next_stat = req_i.stat_max_q;
              else
                next_stat =
                  ((!req_i.slice_mode && req_i.col_q == 0) ||
                   (req_i.slice_mode && req_i.slice_total_count_q == 0 && req_i.col_q == 0) ||
                   req_i.src0_stat_value > req_i.stat_max_q) ?
                  req_i.src0_stat_value : req_i.stat_max_q;
              if ((req_i.function_code == 5'd7))
                begin rsp_o.stat_sum_d = next_stat; rsp_o.write_mask.stat_sum_q = 1'b1; end
              else begin
                if ((req_i.function_code == 5'd20) && req_i.internal_fp32_enable) begin
                  if (fp32_is_nan(req_i.src0_value_q[31:0]) ||
                      fp32_is_inf(req_i.src0_value_q[31:0])) begin
                    rsp_o.status_d = NPU_STATUS_NUMERIC_EXCEPTION;
                    rsp_o.fault_addr_d = {26'd0, req_i.src0_addr_q};
                    rsp_o.state_d = ST_DONE;
                  end else if ((!req_i.slice_mode && req_i.col_q == 0) ||
                               (req_i.slice_mode &&
                                req_i.slice_total_count_q == 0 && req_i.col_q == 0) ||
                               fp32_less_than(
                                 req_i.fp_row_max_q, req_i.src0_value_q[31:0])) begin
                    begin rsp_o.fp_row_max_d = req_i.src0_value_q[31:0]; rsp_o.write_mask.fp_row_max_q = 1'b1; end
                    begin rsp_o.stat_argmax_index_d =
                      (req_i.slice_mode ? req_i.slice_total_count_q : 32'd0) +
                      {23'd0, req_i.col_q}; rsp_o.write_mask.stat_argmax_index_q = 1'b1; end
                  end
                end else
                  begin rsp_o.stat_max_d = next_stat; rsp_o.write_mask.stat_max_q = 1'b1; end
                if ((req_i.function_code == 5'd20) &&
                    !req_i.internal_fp32_enable &&
                    ((!req_i.slice_mode && req_i.col_q == 0) ||
                     (req_i.slice_mode && req_i.slice_total_count_q == 0 && req_i.col_q == 0) ||
                     req_i.src0_stat_value > req_i.stat_max_q))
                  begin rsp_o.stat_argmax_index_d =
                    (req_i.slice_mode ? req_i.slice_total_count_q : 32'd0) +
                    {23'd0, req_i.col_q}; rsp_o.write_mask.stat_argmax_index_q = 1'b1; end
              end

              if (rsp_o.state_d != ST_DONE && req_i.col_q + 1 == req_i.active_columns) begin
                if (req_i.slice_mode)
                  begin rsp_o.slice_total_count_d =
                    req_i.slice_total_count_q + {23'd0, req_i.active_columns}; rsp_o.write_mask.slice_total_count_q = 1'b1; end
                if (req_i.slice_mode && !req_i.slice_role_final) begin
                  rsp_o.status_d = NPU_STATUS_SUCCESS;
                  rsp_o.state_d = ST_DONE;
                end else
                  rsp_o.state_d = ST_STAT_FINISH;
              end else
                rsp_o.state_d = ST_ADVANCE;
            end
          end else if (req_i.raw_fp32_norm && req_i.function_code == 5'd3) begin
            // 原始 FP32 SiLU 跳过 I2F；沿用共享 ACT recipe 和输入限幅。
            rsp_o.fp_src0_d = req_i.src0_value_q[31:0];
            rsp_o.write_mask.fp_src0_q = 1'b1;
            rsp_o.math_action_d = MA_ACT_VALUE;
            rsp_o.write_mask.math_action_q = 1'b1;
            rsp_o.state_d = ST_MATH_REQ;
            if (req_i.src0_value_q[30:23] == 8'hff) begin
              rsp_o.status_d = NPU_STATUS_NUMERIC_EXCEPTION;
              rsp_o.state_d = ST_DONE;
            end
          end else if (req_i.raw_fp32_norm) begin
            /* Values arrive as binary32 payloads, so bypass the I2F stage.
             * The following reduction/rsqrt/FMA actions are unchanged and
             * still use the shared math pipeline. */
            begin rsp_o.fp_src0_d = req_i.src0_value_q[31:0]; rsp_o.write_mask.fp_src0_q = 1'b1; end
            if (req_i.phase_q == PH_NORM_OUT) begin
              begin rsp_o.fp_src1_d = req_i.src1_value_q[31:0]; rsp_o.write_mask.fp_src1_q = 1'b1; end
              if (req_i.layer_norm_mode)
                begin rsp_o.fp_src2_d = req_i.src2_value_q[31:0]; rsp_o.write_mask.fp_src2_q = 1'b1; end
            end
            if (req_i.phase_q == PH_NORM_ACC) begin
              if (req_i.layer_norm_mode && req_i.desc_fields.stats_mode == 1)
                begin begin rsp_o.math_action_d = MA_WELFORD_DELTA; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              else if ((req_i.function_code == 5'd6))
                begin begin rsp_o.math_action_d = MA_NORM_SQUARE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              else
                begin begin rsp_o.math_action_d = MA_LANE_ADD; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
            end else if (req_i.phase_q == PH_NORM_VAR)
              begin begin rsp_o.math_action_d = MA_NORM_CENTER; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
            else if (req_i.layer_norm_mode)
              begin begin rsp_o.math_action_d = MA_NORM_CENTER; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
            else
              begin begin rsp_o.math_action_d = MA_NORM_BASE; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
          end else begin
            begin begin rsp_o.math_action_d = MA_SRC0_I2F; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
          end
        end

        ST_STAT_FINISH: begin
          next_stat = (req_i.function_code == 5'd7) ? req_i.stat_sum_q :
              (req_i.function_code == 5'd9) ? req_i.stat_sumsq_q : req_i.stat_max_q;
          output_overflow = (req_i.function_code == 5'd20) ? 1'b0 :
              (req_i.function_code == 5'd9) ? req_i.stat_sumsq_overflow_q :
              next_stat < dtype_min(NPU_DTYPE_INT32) ||
              next_stat > dtype_max(NPU_DTYPE_INT32);
          if (output_overflow &&
              ((req_i.function_code == 5'd9)
                 ? req_i.stat_square_overflow_mode_q : req_i.desc_fields.overflow_mode) == 1)
            begin rsp_o.status_d = NPU_STATUS_NUMERIC_EXCEPTION; rsp_o.fault_addr_d = {26'd0, req_i.stat_dst_addr_q}; rsp_o.state_d = ST_DONE; end
          else begin
            if ((req_i.function_code == 5'd20))
              begin rsp_o.result_d = {32'd0, req_i.stat_argmax_index_q}; rsp_o.write_mask.result_q = 1'b1; end
            else if ((req_i.function_code == 5'd9) && output_overflow &&
                     req_i.stat_square_overflow_mode_q != 2)
              begin rsp_o.result_d = dtype_max(NPU_DTYPE_INT32); rsp_o.write_mask.result_q = 1'b1; end
            else
              begin rsp_o.result_d = ((req_i.function_code == 5'd9)
                  ? req_i.stat_square_overflow_mode_q : req_i.desc_fields.overflow_mode) == 2 ?
                wrap_to_dtype(next_stat[31:0], NPU_DTYPE_INT32) :
                clip_to_dtype(next_stat, NPU_DTYPE_INT32); rsp_o.write_mask.result_q = 1'b1; end
            begin rsp_o.phase_d = PH_STAT_OUT; rsp_o.write_mask.phase_q = 1'b1; end
            begin rsp_o.current_dst_addr_d = req_i.stat_dst_addr_q; rsp_o.write_mask.current_dst_addr_q = 1'b1; end
            if (crosses_beat(req_i.stat_dst_addr_q[2:0], NPU_DTYPE_INT32))
              begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {26'd0, req_i.stat_dst_addr_q}; rsp_o.state_d = ST_DONE; end
            else
              rsp_o.state_d = ST_WRITE_REQ;
          end
        end

        ST_QPREP: begin
          if (req_i.qraw_q) begin
            begin rsp_o.qvalue0_d = req_i.qfull_product[31:0]; rsp_o.write_mask.qvalue0_q = 1'b1; end
            begin rsp_o.qraw_d = 1'b0; rsp_o.write_mask.qraw_q = 1'b1; end
          end else if (req_i.qadd_mode) begin
            qinput = req_i.qstep_q == 0 ? req_i.qvalue0_q :
                     req_i.qstep_q == 1 ? req_i.qvalue1_q : req_i.qvalue0_q + req_i.qvalue1_q;
            begin rsp_o.qleft_d = req_i.qstep_q == 2 ? qinput :
                       qinput <<< req_i.qparam_q[10][4:0]; rsp_o.write_mask.qleft_q = 1'b1; end
            begin rsp_o.qright_d = $signed(req_i.qparam_q[4 + {30'd0, req_i.qstep_q}]); rsp_o.write_mask.qright_q = 1'b1; end
            begin rsp_o.qexponent_d = 5'(-$signed(req_i.qparam_q[7 + {30'd0, req_i.qstep_q}])); rsp_o.write_mask.qexponent_q = 1'b1; end
          end else begin
            qshift = $signed(req_i.qparam_q[req_i.qrequant_mode ? 3 : 5]);
            begin rsp_o.qleft_d = qshift > 0 ? req_i.qvalue0_q <<< qshift[4:0] : req_i.qvalue0_q; rsp_o.write_mask.qleft_q = 1'b1; end
            begin rsp_o.qright_d = $signed(req_i.qparam_q[req_i.qrequant_mode ? 2 : 4]); rsp_o.write_mask.qright_q = 1'b1; end
            begin rsp_o.qexponent_d = qshift > 0 ? 5'd0 : 5'(-qshift); rsp_o.write_mask.qexponent_q = 1'b1; end
          end
          rsp_o.state_d = req_i.qraw_q ? ST_QPREP : ST_QMULT;
          if (!req_i.qadd_mode && ((req_i.qraw_q && (req_i.qvalue0_q == 0 || req_i.qvalue1_q == 0)) ||
              (!req_i.qraw_q && (req_i.qvalue0_q == 0 || $signed(req_i.qparam_q[req_i.qrequant_mode ? 2 : 4]) == 0)))) begin
            begin rsp_o.qoutput_d = {req_i.qoffset_q[31], req_i.qoffset_q}; rsp_o.write_mask.qoutput_q = 1'b1; end
            rsp_o.state_d = ST_QCLAMP;
          end
        end

        ST_QMULT: begin
          // SRDHM equals the high product plus its rounding bit, including
          // negative halfway values. The sole saturating case is MIN * MIN.
          // Keep the long multiply cone separate from the 32-bit rounding
          // carry and the following variable shift.
          begin rsp_o.qhigh_d = req_i.qleft_q == 32'sh8000_0000 && req_i.qright_q == 32'sh8000_0000
              ? 32'sh7fff_ffff : $signed(req_i.qfull_product[62:31]); rsp_o.write_mask.qhigh_q = 1'b1; end
          begin rsp_o.qhigh_increment_d = !(req_i.qleft_q == 32'sh8000_0000 && req_i.qright_q == 32'sh8000_0000)
              && req_i.qfull_product[30]; rsp_o.write_mask.qhigh_increment_q = 1'b1; end
          rsp_o.state_d = ST_QHIGH_INCREMENT;
        end

        ST_QHIGH_INCREMENT: begin
          begin rsp_o.qhigh_d = req_i.qhigh_q + {31'd0, req_i.qhigh_increment_q}; rsp_o.write_mask.qhigh_q = 1'b1; end
          begin rsp_o.qhigh_increment_d = 1'b0; rsp_o.write_mask.qhigh_increment_q = 1'b1; end
          rsp_o.state_d = ST_QROUND;
        end

        ST_QROUND: begin
          if (req_i.qadd_mode && req_i.qstep_q < 2) begin
            if (req_i.qstep_q == 0) begin rsp_o.qvalue0_d = req_i.qrounded; rsp_o.write_mask.qvalue0_q = 1'b1; end
            else begin rsp_o.qvalue1_d = req_i.qrounded; rsp_o.write_mask.qvalue1_q = 1'b1; end
            begin rsp_o.qstep_d = req_i.qstep_q + 1'b1; rsp_o.write_mask.qstep_q = 1'b1; end
            rsp_o.state_d = ST_QPREP;
          end else begin
            begin rsp_o.qoutput_d = $signed({req_i.qrounded[31], req_i.qrounded}) +
                        $signed({req_i.qoffset_q[31], req_i.qoffset_q}); rsp_o.write_mask.qoutput_q = 1'b1; end
            rsp_o.state_d = ST_QCLAMP;
          end
        end

        ST_QCLAMP: begin
          if (req_i.qoutput_q < $signed({req_i.qmin_q[31], req_i.qmin_q}))
            begin rsp_o.result_d = {{32{req_i.qmin_q[31]}}, req_i.qmin_q}; rsp_o.write_mask.result_q = 1'b1; end
          else if (req_i.qoutput_q > $signed({req_i.qmax_q[31], req_i.qmax_q}))
            begin rsp_o.result_d = {{32{req_i.qmax_q[31]}}, req_i.qmax_q}; rsp_o.write_mask.result_q = 1'b1; end
          else
            begin rsp_o.result_d = {{31{req_i.qoutput_q[32]}}, req_i.qoutput_q}; rsp_o.write_mask.result_q = 1'b1; end
          rsp_o.state_d = ST_WRITE_REQ;
        end

        ST_STAT_SQUARE: begin
          // A signed INT32 square is nonnegative and fits in 63 bits,
          // including INT32_MIN squared (2^62).
          begin rsp_o.stat_square_d = {1'b0, req_i.qfull_product}; rsp_o.write_mask.stat_square_q = 1'b1; end
          begin rsp_o.stat_square_last_d = req_i.col_q + 1 == req_i.active_columns; rsp_o.write_mask.stat_square_last_q = 1'b1; end
          begin rsp_o.stat_square_overflow_mode_d = req_i.desc_fields.overflow_mode; rsp_o.write_mask.stat_square_overflow_mode_q = 1'b1; end
          rsp_o.state_d = ST_STAT_ACCUM;
        end

        ST_STAT_ACCUM: begin
          next_stat = req_i.stat_sumsq_q + req_i.stat_square_q;
          begin rsp_o.stat_sumsq_d = next_stat; rsp_o.write_mask.stat_sumsq_q = 1'b1; end
          output_overflow =
            req_i.stat_sumsq_overflow_q || |next_stat[63:31];
          begin rsp_o.stat_sumsq_overflow_d = output_overflow; rsp_o.write_mask.stat_sumsq_overflow_q = 1'b1; end
          if (req_i.stat_square_last_q) begin
            if (req_i.slice_mode)
              begin rsp_o.slice_total_count_d =
                req_i.slice_total_count_q + {23'd0, req_i.active_columns}; rsp_o.write_mask.slice_total_count_q = 1'b1; end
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
