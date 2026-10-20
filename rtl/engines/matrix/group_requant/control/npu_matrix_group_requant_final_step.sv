// 最终公共指数对齐、RNE、饱和与结果写回。仅产生组合更新，任务控制寄存器保持集中提交。
module npu_matrix_group_requant_final_step #(parameter bit DIRECT_RESULT_BYPASS = 1'b0) (
  input npu_matrix_group_requant_control_pkg::group_requant_final_step_req_t req_i,
  input npu_matrix_group_requant_control_pkg::group_requant_control_state_t base_i,
  output npu_matrix_group_requant_control_pkg::group_requant_final_step_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_matrix_group_requant_control_pkg::*;
  // 与诊断事件使用相同的无符号指数恒等式；只缩短校验运算，不改变数值规则。
  wire [8:0] shift_sum = {1'b0,req_i.activation_shift_q}+{1'b0,req_i.row_shift_q};
  wire [9:0] scale_exponent_sum = {2'd0,req_i.output_scale_bits_q[30:23]}+{1'b0,shift_sum};
  wire [8:0] output_exponent_sum = {1'b0,req_i.output_shift_q}+9'd127;
  always_comb begin
    rsp_o.activation_sum_cache_valid_q = base_i.activation_sum_cache_valid_q;
    rsp_o.batch_row_q = base_i.batch_row_q;
    rsp_o.beat_q = base_i.beat_q;
    rsp_o.column_q = base_i.column_q;
    rsp_o.common_shift_q = base_i.common_shift_q;
    rsp_o.fault_q = base_i.fault_q;
    rsp_o.final_align_overflow_q = base_i.final_align_overflow_q;
    rsp_o.final_aligned_q = base_i.final_aligned_q;
    rsp_o.final_wide_error_q = base_i.final_wide_error_q;
    rsp_o.final_wide_req_q = base_i.final_wide_req_q;
    rsp_o.final_wide_rsp_q = base_i.final_wide_rsp_q;
    rsp_o.mem_addr_q = base_i.mem_addr_q;
    rsp_o.mem_resume_q = base_i.mem_resume_q;
    rsp_o.mem_wdata_q = base_i.mem_wdata_q;
    rsp_o.mem_write_q = base_i.mem_write_q;
    rsp_o.mem_wstrb_q = base_i.mem_wstrb_q;
    rsp_o.output_code_q = base_i.output_code_q;
    rsp_o.progress_q = base_i.progress_q;
    rsp_o.shift_second_q = base_i.shift_second_q;
    rsp_o.state_error_q = base_i.state_error_q;
    rsp_o.state_q = base_i.state_q;
    rsp_o.state_req_q = base_i.state_req_q;
    rsp_o.state_rsp_q = base_i.state_rsp_q;
    rsp_o.status_q = base_i.status_q;
    case (req_i.state_q)
        FIN_CHECK: begin
          if ((req_i.state_flags_q&M4TS_REDUCED) == 0 ||
              req_i.reduce_count_q != req_i.desc_total_tiles ||
              req_i.final_count_q != req_i.tile_index ||
              req_i.desc_first != (req_i.tile_index == 0) ||
              req_i.output_shift_q > 126 ||
              shift_sum > 9'd126 ||
              req_i.output_scale_bits_q[31] ||
              req_i.output_scale_bits_q[30:23] == 0 ||
              req_i.output_scale_bits_q[30:23] == 8'hff ||
              req_i.output_scale_bits_q[22:0] != 0 ||
              scale_exponent_sum != {1'b0,output_exponent_sum}) begin
            rsp_o.status_q = NPU_STATUS_BAD_DESC; rsp_o.state_q = DONE;
          end else begin
            rsp_o.column_q = 0;
            rsp_o.shift_second_q = 1'b0;
            rsp_o.mem_write_q = 0;
            rsp_o.mem_addr_q = {req_i.shift_addr[20:3],3'd0};
            rsp_o.mem_resume_q = FIN_SHIFT;
            rsp_o.state_q = MEM_REQ;
          end
        end
        FIN_SHIFT: begin
          // Descriptor validation guarantees eight-byte aligned req_i.shift_addr.
          // Each packed shift beat feeds eight fixed cache entries once.
          for (integer lane=0; lane<8; lane=lane+1) begin
            if (!req_i.shift_second_q && 32'(lane) < req_i.desc_tile_cols)
              rsp_o.common_shift_q[lane] = req_i.mem_rdata_q[lane*8 +: 8];
            else if (req_i.shift_second_q && 32'(lane)+32'd8 < req_i.desc_tile_cols)
              rsp_o.common_shift_q[lane+8] = req_i.mem_rdata_q[lane*8 +: 8];
          end
          if (!req_i.shift_second_q && req_i.desc_tile_cols > 8) begin
            rsp_o.shift_second_q = 1'b1;
            rsp_o.mem_addr_q = req_i.shift_addr+20'd8;
            rsp_o.mem_resume_q = FIN_SHIFT;
            rsp_o.state_q = MEM_REQ;
          end else begin
            rsp_o.shift_second_q = 1'b0;
            rsp_o.final_wide_req_q = 0;
            rsp_o.final_wide_rsp_q = 0;
            rsp_o.final_wide_error_q = 1'b0;
            rsp_o.state_q = FIN_WIDE0;
          end
        end
        FIN_WIDE0: begin
          if (req_i.final_wide_req_fire)
            rsp_o.final_wide_req_q = req_i.final_wide_req_q+1'b1;
          if (req_i.final_wide_rsp_fire) begin
            rsp_o.final_wide_rsp_q = req_i.final_wide_rsp_q+1'b1;
            if (!req_i.final_wide_error_q) begin
              if (req_i.l1_rsp_status_i != 0) begin
                rsp_o.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
                rsp_o.fault_q = {28'd0,req_i.wide_addr+({14'd0,req_i.final_wide_rsp_q}<<3)};
                rsp_o.final_wide_error_q = 1'b1;
              end else if (req_i.final_wide_high_invalid) begin
                rsp_o.status_q = NPU_STATUS_NUMERIC_EXCEPTION;
                rsp_o.final_wide_error_q = 1'b1;
              end
            end
            if (req_i.final_wide_error_q || req_i.l1_rsp_status_i != 0 ||
                req_i.final_wide_high_invalid) begin
              if (req_i.final_wide_rsp_q+1'b1 ==
                  req_i.final_wide_req_q+{5'd0,req_i.final_wide_req_fire})
                rsp_o.state_q = DONE;
            end else if (req_i.final_wide_rsp_q+1'b1 >= req_i.final_wide_beat_count) begin
              rsp_o.state_q = FIN_ALIGN_PREP;
            end
          end
        end
        FIN_ALIGN_PREP: rsp_o.state_q = FIN_ALIGN;
        FIN_ALIGN: begin
          for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
            if ({27'd0,req_i.column_q} + 32'(lane) < req_i.desc_tile_cols) begin
              rsp_o.final_aligned_q[lane] = req_i.scale_align_rsp.final_value;
              rsp_o.final_align_overflow_q[lane] = req_i.scale_align_rsp.final_overflow;
            end else begin
              rsp_o.final_aligned_q[lane] = 0;
              rsp_o.final_align_overflow_q[lane] = 0;
            end
          rsp_o.state_q = FIN_MUL_REQ;
        end
        FIN_MUL_REQ: begin
          if (|(req_i.final_align_overflow_q & req_i.mul_lane_active)) begin
            rsp_o.status_q = NPU_STATUS_NUMERIC_EXCEPTION; rsp_o.state_q = DONE;
          end else if (req_i.mul_issue_ready) rsp_o.state_q = FIN_MUL_WAIT;
        end
        FIN_MUL_WAIT: if (req_i.mul_response_valid) begin
          if (|(req_i.mul_overflow & req_i.mul_lane_active)) begin
            rsp_o.status_q = NPU_STATUS_NUMERIC_EXCEPTION; rsp_o.state_q = DONE;
          end else rsp_o.state_q = FIN_RNE_REQ;
        end
        FIN_RNE_REQ: if (req_i.rne_issue_ready) rsp_o.state_q = FIN_RNE_WAIT;
        FIN_RNE_WAIT: if (req_i.rne_response_valid) begin
          if (|(req_i.final_round_overflow & req_i.mul_lane_active)) begin
            rsp_o.status_q = NPU_STATUS_NUMERIC_EXCEPTION; rsp_o.state_q = DONE;
          end else begin
            for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
              if (req_i.mul_lane_active[lane])
                rsp_o.output_code_q[req_i.column_q+4'(lane)] = req_i.final_code[lane];
            if ({27'd0,req_i.column_q} + {27'd0,SCALE_LANE_COUNT} >= req_i.desc_tile_cols) begin
              rsp_o.beat_q = 0;
              rsp_o.mem_write_q = 1;
              rsp_o.state_q = FIN_STORE_PREP;
            end else begin
              rsp_o.column_q = req_i.column_q+SCALE_LANE_COUNT;
              // All shifts and wide values are resident for this tile.
              rsp_o.state_q = FIN_ALIGN_PREP;
            end
          end
        end
        FIN_STORE_PREP: begin
          rsp_o.mem_addr_q = req_i.output_addr+({16'd0,req_i.beat_q}<<3);
          rsp_o.mem_wdata_q = req_i.store_data;
          rsp_o.mem_wstrb_q = req_i.store_strobe;
          rsp_o.mem_resume_q = FIN_STORE;
          rsp_o.state_q = MEM_REQ;
        end
        FIN_STORE: begin
          if (({28'd0,req_i.beat_q}+32'd1)*32'd4 >= req_i.desc_tile_cols) begin
            rsp_o.mem_addr_q = req_i.state_addr+20'd56;
            rsp_o.mem_wdata_q = {req_i.output_scale_bits_q,req_i.tile_index+1'b1};
            rsp_o.mem_wstrb_q = 8'hff;
            rsp_o.mem_resume_q = FIN_COUNT_WR;
          end else begin
            rsp_o.beat_q = req_i.beat_q+1'b1;
            /* Re-enter PREP after the beat counter changes.  Sampling
             * req_i.store_data in this state would still see the old req_i.beat_q and
             * duplicate the preceding four output columns. */
            rsp_o.state_q = FIN_STORE_PREP;
          end
          if (({28'd0,req_i.beat_q}+32'd1)*32'd4 >= req_i.desc_tile_cols)
            rsp_o.state_q = MEM_REQ;
        end
        FIN_COUNT_WR: rsp_o.state_q = FIN_FINISH;
        FIN_FINISH: begin
          if (req_i.desc_last != (req_i.tile_index+1'b1 == req_i.desc_total_tiles))
            begin rsp_o.status_q = NPU_STATUS_BAD_DESC; rsp_o.state_q = DONE; end
          else begin
            rsp_o.progress_q = req_i.progress_q+{32'd0,req_i.desc_tile_cols};
            if (!req_i.batch_row_last) begin
              rsp_o.batch_row_q = req_i.batch_row_q+1'b1;
              rsp_o.activation_sum_cache_valid_q = 1'b0;
              rsp_o.state_req_q = 0;
              rsp_o.state_rsp_q = 0;
              rsp_o.state_error_q = 1'b0;
              rsp_o.state_q = STATE0;
            end else rsp_o.state_q = DONE;
          end
        end
        DONE: if (req_i.done_ready_i) rsp_o.state_q = IDLE;
      default: begin end
    endcase
  end
endmodule
