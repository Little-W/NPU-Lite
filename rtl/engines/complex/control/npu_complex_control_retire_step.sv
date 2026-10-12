// 元素/行推进、写回与任务完成保持。纯组合阶段，不增加请求延迟或寄存级。
module npu_complex_control_retire_step (
  input npu_complex_control_step_pkg::complex_retire_step_req_t req_i,
  output npu_complex_control_step_pkg::complex_retire_step_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_complex_controller_pkg::*;
  import npu_complex_control_step_pkg::*;
  always_comb begin
    rsp_o.write_mask = '0;
    rsp_o.math_action_d = math_action_t'('x);
    rsp_o.state_d = req_i.state_q;
    rsp_o.status_d = NPU_STATUS_SUCCESS;
    rsp_o.fault_addr_d = 48'd0;
    rsp_o.row_d = 'x;
    rsp_o.col_d = 'x;
    rsp_o.src0_row_addr_d = 'x;
    rsp_o.src1_row_addr_d = 'x;
    rsp_o.src2_row_addr_d = 'x;
    rsp_o.dst_row_addr_d = 'x;
    rsp_o.mask_row_addr_d = 'x;
    rsp_o.valid_length_row_addr_d = 'x;
    rsp_o.causal_query_position_d = 'x;
    rsp_o.stat_dst_addr_d = 'x;
    rsp_o.phase_d = 'x;
    rsp_o.progress_d = 'x;
    rsp_o.current_dst_addr_d = 'x;
    rsp_o.fp_row_sum_d = 'x;
    for (int index = 0; index < 4; index++) rsp_o.fp_lane_sum_d[index] = 'x;
    rsp_o.slice_active_d = 'x;
    rsp_o.slice_phase_d = 'x;
    rsp_o.slice_total_count_d = 'x;
    rsp_o.slice_phase_count_d = 'x;
    rsp_o.slice_output_count_d = 'x;
    rsp_o.norm_source_cache_valid_d = 'x;
    rsp_o.fp_tmp2_d = 'x;
    rsp_o.result_d = 'x;
    rsp_o.int4_low_result_d = 'x;
    rsp_o.rope_write_second_d = 'x;
    rsp_o.rope_completed_d = 'x;
    case (req_i.state_q)
        ST_ADVANCE: begin
          if (req_i.col_q + 1 < req_i.active_columns) begin
            begin rsp_o.col_d = req_i.col_q + 1; rsp_o.write_mask.col_q = 1'b1; end
            rsp_o.state_d = ST_ELEMENT_BEGIN;
          end else begin
            begin rsp_o.col_d = 0; rsp_o.write_mask.col_q = 1'b1; end
            case (req_i.phase_q)
              PH_SOFT_MAX: begin
                if (!req_i.valid_seen_q && req_i.desc_fields.all_mask_mode == 1)
                  begin rsp_o.status_d = NPU_STATUS_NUMERIC_EXCEPTION; rsp_o.fault_addr_d = req_i.desc_fields.dst_base[47:0]; rsp_o.state_d = ST_DONE; end
                else if (req_i.slice_mode) begin
                  begin rsp_o.slice_total_count_d =
                    req_i.slice_total_count_q + {23'd0, req_i.active_columns}; rsp_o.write_mask.slice_total_count_q = 1'b1; end
                  if (req_i.slice_role_final) begin
                    begin rsp_o.slice_phase_d = SLICE_PHASE_REDUCE1; rsp_o.write_mask.slice_phase_q = 1'b1; end
                    begin rsp_o.slice_phase_count_d = 32'd0; rsp_o.write_mask.slice_phase_count_q = 1'b1; end
                    begin rsp_o.fp_row_sum_d = 32'd0; rsp_o.write_mask.fp_row_sum_q = 1'b1; end
                    begin rsp_o.fp_lane_sum_d[0] = 32'd0; rsp_o.write_mask.fp_lane_sum_q[0] = 1'b1; end
                    begin rsp_o.fp_lane_sum_d[1] = 32'd0; rsp_o.write_mask.fp_lane_sum_q[1] = 1'b1; end
                    begin rsp_o.fp_lane_sum_d[2] = 32'd0; rsp_o.write_mask.fp_lane_sum_q[2] = 1'b1; end
                    begin rsp_o.fp_lane_sum_d[3] = 32'd0; rsp_o.write_mask.fp_lane_sum_q[3] = 1'b1; end
                  end
                  rsp_o.status_d = NPU_STATUS_SUCCESS;
                  rsp_o.state_d = ST_DONE;
                end
                else begin
                  begin rsp_o.fp_row_sum_d = 32'd0; rsp_o.write_mask.fp_row_sum_q = 1'b1; end
                  begin rsp_o.fp_lane_sum_d[0] = 32'd0; rsp_o.write_mask.fp_lane_sum_q[0] = 1'b1; end
                  begin rsp_o.fp_lane_sum_d[1] = 32'd0; rsp_o.write_mask.fp_lane_sum_q[1] = 1'b1; end
                  begin rsp_o.fp_lane_sum_d[2] = 32'd0; rsp_o.write_mask.fp_lane_sum_q[2] = 1'b1; end
                  begin rsp_o.fp_lane_sum_d[3] = 32'd0; rsp_o.write_mask.fp_lane_sum_q[3] = 1'b1; end
                  begin rsp_o.phase_d = !req_i.valid_seen_q ?
                             PH_SOFT_OUT : PH_SOFT_SUM; rsp_o.write_mask.phase_q = 1'b1; end
                  rsp_o.state_d = ST_ELEMENT_BEGIN;
                end
              end
              PH_SOFT_SUM: begin
                if (req_i.slice_mode) begin
                  begin rsp_o.slice_phase_count_d =
                    req_i.slice_phase_count_q + {23'd0, req_i.active_columns}; rsp_o.write_mask.slice_phase_count_q = 1'b1; end
                  if (req_i.slice_role_final)
                    begin begin rsp_o.math_action_d = MA_TOTAL_01; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                  else begin
                    rsp_o.status_d = NPU_STATUS_SUCCESS;
                    rsp_o.state_d = ST_DONE;
                  end
                end else
                  begin begin rsp_o.math_action_d = MA_TOTAL_01; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end
              PH_NORM_ACC: begin
                if (req_i.slice_mode) begin
                  begin rsp_o.slice_total_count_d =
                    req_i.slice_total_count_q + {23'd0, req_i.active_columns}; rsp_o.write_mask.slice_total_count_q = 1'b1; end
                  if (req_i.slice_role_final)
                    begin
                      begin rsp_o.norm_source_cache_valid_d =
                        req_i.desc_fields.function_mode == 6 && req_i.src0_dtype == NPU_DTYPE_INT16; rsp_o.write_mask.norm_source_cache_valid_q = 1'b1; end
                      begin rsp_o.math_action_d = MA_TOTAL_01; rsp_o.write_mask.math_action_q = 1'b1; end
                      rsp_o.state_d = ST_MATH_REQ;
                    end
                  else begin
                    rsp_o.status_d = NPU_STATUS_SUCCESS;
                    rsp_o.state_d = ST_DONE;
                  end
                end else if (req_i.layer_norm_mode && req_i.desc_fields.stats_mode == 1) begin
                  begin rsp_o.fp_tmp2_d = req_i.fp_row_sumsq_q; rsp_o.write_mask.fp_tmp2_q = 1'b1; end
                  begin begin rsp_o.math_action_d = MA_COUNT_FP; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                end else
                  begin begin rsp_o.math_action_d = MA_TOTAL_01; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end
              PH_NORM_VAR: begin
                if (req_i.slice_mode) begin
                  begin rsp_o.slice_phase_count_d =
                    req_i.slice_phase_count_q + {23'd0, req_i.active_columns}; rsp_o.write_mask.slice_phase_count_q = 1'b1; end
                  if (req_i.slice_role_final)
                    begin begin rsp_o.math_action_d = MA_TOTAL_01; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
                  else begin
                    rsp_o.status_d = NPU_STATUS_SUCCESS;
                    rsp_o.state_d = ST_DONE;
                  end
                end else
                  begin begin rsp_o.math_action_d = MA_TOTAL_01; rsp_o.write_mask.math_action_q = 1'b1; end rsp_o.state_d = ST_MATH_REQ; end
              end
              default: rsp_o.state_d = ST_ELEMENT_BEGIN;
            endcase
          end
        end

        ST_WRITE_REQ:
          if (req_i.current_dst_addr_q[20])
            begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.current_dst_addr_q}; rsp_o.state_d = ST_DONE; end
          else if (req_i.packed_int4_defer_write) begin
            begin rsp_o.int4_low_result_d = req_i.result_q[3:0]; rsp_o.write_mask.int4_low_result_q = 1'b1; end
            rsp_o.state_d = ST_ADVANCE;
          end
          else if (req_i.mem_req_ready_i)
            rsp_o.state_d = ST_WRITE_RSP;

        ST_WRITE_RSP:
          if (req_i.mem_rsp_valid_i) begin
            if (req_i.mem_rsp_status_i != 0)
              begin rsp_o.status_d = memory_status_to_task(req_i.mem_rsp_status_i); rsp_o.fault_addr_d = {27'd0, req_i.current_dst_addr_q}; rsp_o.state_d = ST_DONE; end
            else begin
              begin rsp_o.progress_d = req_i.progress_q +
                ((req_i.packed_int4_dst && req_i.col_q[0]) ? 16'd2 : 16'd1); rsp_o.write_mask.progress_q = 1'b1; end
              if (req_i.phase_q == PH_STAT_OUT) begin
                if (req_i.slice_mode) begin
                  begin rsp_o.slice_active_d = 1'b0; rsp_o.write_mask.slice_active_q = 1'b1; end
                  rsp_o.status_d = NPU_STATUS_SUCCESS;
                  rsp_o.state_d = ST_DONE;
                end else if (req_i.row_q + 1'b1 < req_i.desc_fields.rows[5:0]) begin
                  begin rsp_o.row_d = req_i.row_q + 1; rsp_o.write_mask.row_q = 1'b1; end
                  begin rsp_o.src0_row_addr_d =
                    req_i.src0_row_addr_q +
                    {1'b0, req_i.desc_fields.src0_row_stride}; rsp_o.write_mask.src0_row_addr_q = 1'b1; end
                  begin rsp_o.src1_row_addr_d =
                    req_i.src1_row_addr_q +
                    {1'b0, req_i.desc_fields.src1_row_stride}; rsp_o.write_mask.src1_row_addr_q = 1'b1; end
                  begin rsp_o.src2_row_addr_d =
                    req_i.src2_row_addr_q +
                    {1'b0, req_i.desc_fields.src2_row_stride}; rsp_o.write_mask.src2_row_addr_q = 1'b1; end
                  begin rsp_o.dst_row_addr_d =
                    req_i.dst_row_addr_q +
                    {1'b0, req_i.desc_fields.dst_row_stride}; rsp_o.write_mask.dst_row_addr_q = 1'b1; end
                  begin rsp_o.mask_row_addr_d =
                    req_i.mask_row_addr_q +
                    {1'b0, req_i.desc_fields.mask_row_stride[19:0]}; rsp_o.write_mask.mask_row_addr_q = 1'b1; end
                  begin rsp_o.valid_length_row_addr_d =
                    req_i.valid_length_row_addr_q +
                    {1'b0, req_i.desc_fields.valid_length_stride[19:0]}; rsp_o.write_mask.valid_length_row_addr_q = 1'b1; end
                  begin rsp_o.causal_query_position_d =
                    req_i.causal_query_position_q +
                    req_i.desc_fields.query_position_step; rsp_o.write_mask.causal_query_position_q = 1'b1; end
                  begin rsp_o.stat_dst_addr_d =
                    req_i.stat_dst_addr_q +
                    {1'b0, req_i.desc_fields.dst_row_stride}; rsp_o.write_mask.stat_dst_addr_q = 1'b1; end
                  rsp_o.state_d = ST_ROW_INIT;
                end else begin
                  rsp_o.status_d = NPU_STATUS_SUCCESS;
                  rsp_o.state_d = ST_DONE;
                end
              end else if (req_i.opcode_q == NPU_COMPLEX_ROPE &&
                           !req_i.rope_write_second_q) begin
                begin rsp_o.rope_write_second_d = 1'b1; rsp_o.write_mask.rope_write_second_q = 1'b1; end
                begin rsp_o.current_dst_addr_d = {1'b0, req_i.rope_output1_addr_q}; rsp_o.write_mask.current_dst_addr_q = 1'b1; end
                begin rsp_o.result_d = {{32{req_i.rope_output1_q[31]}}, req_i.rope_output1_q}; rsp_o.write_mask.result_q = 1'b1; end
                rsp_o.state_d = ST_WRITE_REQ;
              end else if (req_i.opcode_q == NPU_COMPLEX_ROPE) begin
                begin rsp_o.rope_write_second_d = 1'b0; rsp_o.write_mask.rope_write_second_q = 1'b1; end
                begin rsp_o.rope_completed_d = req_i.rope_completed_q + 1'b1; rsp_o.write_mask.rope_completed_q = 1'b1; end
                if (req_i.rope_loading_done_q &&
                    req_i.rope_completed_q + 1'b1 == req_i.rope_submitted_q) begin
                  rsp_o.status_d = NPU_STATUS_SUCCESS;
                  rsp_o.state_d = ST_DONE;
                end else if (req_i.rope_enqueue_pending_q)
                  rsp_o.state_d = ST_ROPE_ENQUEUE;
                else if (req_i.rope_rsp_valid_i || req_i.rope_loading_done_q)
                  rsp_o.state_d = ST_ROPE_RESULT;
                else
                  rsp_o.state_d = ST_ELEMENT_BEGIN;
              end else if (req_i.col_q + 1 < req_i.active_columns) begin
                begin rsp_o.col_d = req_i.col_q + 1; rsp_o.write_mask.col_q = 1'b1; end
                rsp_o.state_d = ST_ELEMENT_BEGIN;
              end else if (req_i.row_q + 1'b1 < req_i.desc_fields.rows[5:0]) begin
                begin rsp_o.row_d = req_i.row_q + 1; rsp_o.write_mask.row_q = 1'b1; end
                begin rsp_o.src0_row_addr_d =
                  req_i.src0_row_addr_q +
                  {1'b0, req_i.desc_fields.src0_row_stride}; rsp_o.write_mask.src0_row_addr_q = 1'b1; end
                begin rsp_o.src1_row_addr_d =
                  req_i.src1_row_addr_q +
                  {1'b0, req_i.desc_fields.src1_row_stride}; rsp_o.write_mask.src1_row_addr_q = 1'b1; end
                begin rsp_o.src2_row_addr_d =
                  req_i.src2_row_addr_q +
                  {1'b0, req_i.desc_fields.src2_row_stride}; rsp_o.write_mask.src2_row_addr_q = 1'b1; end
                begin rsp_o.dst_row_addr_d =
                  req_i.dst_row_addr_q +
                  {1'b0, req_i.desc_fields.dst_row_stride}; rsp_o.write_mask.dst_row_addr_q = 1'b1; end
                begin rsp_o.mask_row_addr_d =
                  req_i.mask_row_addr_q +
                  {1'b0, req_i.desc_fields.mask_row_stride[19:0]}; rsp_o.write_mask.mask_row_addr_q = 1'b1; end
                begin rsp_o.valid_length_row_addr_d =
                  req_i.valid_length_row_addr_q +
                  {1'b0, req_i.desc_fields.valid_length_stride[19:0]}; rsp_o.write_mask.valid_length_row_addr_q = 1'b1; end
                begin rsp_o.causal_query_position_d =
                  req_i.causal_query_position_q +
                  req_i.desc_fields.query_position_step; rsp_o.write_mask.causal_query_position_q = 1'b1; end
                rsp_o.state_d = ST_ROW_INIT;
              end else begin
                if (req_i.slice_mode &&
                    (req_i.phase_q == PH_SOFT_OUT ||
                     req_i.phase_q == PH_NORM_OUT)) begin
                  begin rsp_o.slice_output_count_d =
                    req_i.slice_output_count_q + {23'd0, req_i.active_columns}; rsp_o.write_mask.slice_output_count_q = 1'b1; end
                  if (req_i.slice_role_final)
                    begin rsp_o.slice_active_d = 1'b0; rsp_o.write_mask.slice_active_q = 1'b1; end
                end
                rsp_o.status_d = NPU_STATUS_SUCCESS;
                rsp_o.state_d = ST_DONE;
              end
            end
          end

        ST_DONE: begin
          rsp_o.status_d = req_i.status_q;
          rsp_o.fault_addr_d = req_i.fault_addr_q;
          if (req_i.status_q != NPU_STATUS_SUCCESS)
            begin rsp_o.slice_active_d = 1'b0; rsp_o.write_mask.slice_active_q = 1'b1; end
          if (req_i.done_ready_i)
            rsp_o.state_d = ST_IDLE;
        end

      default: begin end
    endcase
  end
endmodule
