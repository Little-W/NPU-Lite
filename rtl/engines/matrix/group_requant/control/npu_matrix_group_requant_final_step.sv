// 最终公共指数对齐、RNE、饱和与结果写回。仅产生组合更新，任务控制寄存器保持集中提交。
// 采用流式 shift 读、直通 FIN_ALIGN 启动与流式输出/计数写回，消除 FINAL 阶段握手气泡。
module npu_matrix_group_requant_final_step (
  input  wire npu_matrix_group_requant_control_pkg::group_requant_final_step_req_t req_i,
  input  wire npu_matrix_group_requant_control_pkg::group_requant_control_state_t base_i,
  output wire npu_matrix_group_requant_control_pkg::group_requant_final_step_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_matrix_group_requant_control_pkg::*;
  group_requant_final_step_rsp_t rsp_comb;
  assign rsp_o = rsp_comb;

  // 与诊断事件使用相同的无符号指数恒等式；只缩短校验运算，不改变数值规则。
  wire [8:0] shift_sum = {1'b0, req_i.activation_shift_q} + {1'b0, req_i.row_shift_q};
  wire [9:0] scale_exponent_sum = {2'd0, req_i.output_scale_bits_q[30:23]} + {1'b0, shift_sum};
  wire [8:0] output_exponent_sum = {1'b0, req_i.output_shift_q} + 9'd127;
  wire [3:0] fin_shift_beats = (req_i.desc_tile_cols > 5'd8) ? 4'd2 : 4'd1;

  always_comb begin
    rsp_comb.accum_meta_error_q = base_i.accum_meta_error_q;
    rsp_comb.accum_meta_req_q = base_i.accum_meta_req_q;
    rsp_comb.accum_meta_rsp_q = base_i.accum_meta_rsp_q;
    rsp_comb.activation_sum_cache_valid_q = base_i.activation_sum_cache_valid_q;
    rsp_comb.batch_row_q = base_i.batch_row_q;
    rsp_comb.beat_q = base_i.beat_q;
    rsp_comb.column_q = base_i.column_q;
    rsp_comb.common_shift_q = base_i.common_shift_q;
    rsp_comb.fault_q = base_i.fault_q;
    rsp_comb.final_align_overflow_q = base_i.final_align_overflow_q;
    rsp_comb.final_aligned_q = base_i.final_aligned_q;
    rsp_comb.final_wide_error_q = base_i.final_wide_error_q;
    rsp_comb.final_wide_req_q = base_i.final_wide_req_q;
    rsp_comb.final_wide_rsp_q = base_i.final_wide_rsp_q;
    rsp_comb.mem_addr_q = base_i.mem_addr_q;
    rsp_comb.mem_resume_q = base_i.mem_resume_q;
    rsp_comb.mem_wdata_q = base_i.mem_wdata_q;
    rsp_comb.mem_write_q = base_i.mem_write_q;
    rsp_comb.mem_wstrb_q = base_i.mem_wstrb_q;
    rsp_comb.output_code_q = base_i.output_code_q;
    rsp_comb.progress_q = base_i.progress_q;
    rsp_comb.shift_second_q = base_i.shift_second_q;
    rsp_comb.state_error_q = base_i.state_error_q;
    rsp_comb.state_q = base_i.state_q;
    rsp_comb.state_req_q = base_i.state_req_q;
    rsp_comb.state_rsp_q = base_i.state_rsp_q;
    rsp_comb.status_q = base_i.status_q;

    case (req_i.state_q)
      FIN_CHECK: begin
        if ((req_i.state_flags_q & M4TS_REDUCED) == 0 ||
            req_i.reduce_count_q != {17'd0, req_i.desc_total_tiles} ||
            req_i.final_count_q != req_i.tile_index ||
            req_i.desc_first != (req_i.tile_index == 0) ||
            req_i.output_shift_q > 126 ||
            shift_sum > 9'd126 ||
            req_i.output_scale_bits_q[31] ||
            req_i.output_scale_bits_q[30:23] == 0 ||
            req_i.output_scale_bits_q[30:23] == 8'hff ||
            req_i.output_scale_bits_q[22:0] != 0 ||
            scale_exponent_sum != {1'b0, output_exponent_sum}) begin
          rsp_comb.status_q = NPU_STATUS_BAD_DESC;
          rsp_comb.state_q = DONE;
        end else begin
          // 直接进入流式 FIN_SHIFT 读取 1~2 拍公共指数，省去 MEM_REQ/MEM_WAIT 单拍往返。
          rsp_comb.column_q = 5'd0;
          rsp_comb.shift_second_q = 1'b0;
          rsp_comb.accum_meta_req_q = 4'd0;
          rsp_comb.accum_meta_rsp_q = 4'd0;
          rsp_comb.accum_meta_error_q = 1'b0;
          rsp_comb.mem_write_q = 1'b0;
          rsp_comb.mem_addr_q = {req_i.shift_addr[20:3], 3'd0};
          rsp_comb.state_q = FIN_SHIFT;
        end
      end

      FIN_SHIFT: begin
        // 连续流式读取 1~2 拍 packed common_shift，错误时排空已发射读请求。
        if (req_i.fin_shift_req_fire) begin
          rsp_comb.accum_meta_req_q = req_i.accum_meta_req_q + 4'd1;
          rsp_comb.mem_addr_q = base_i.mem_addr_q + 21'd8;
        end
        if (req_i.fin_shift_rsp_fire) begin
          rsp_comb.accum_meta_rsp_q = req_i.accum_meta_rsp_q + 4'd1;
          if (!req_i.accum_meta_error_q) begin
            if (req_i.l1_rsp_status_i != 3'd0) begin
              rsp_comb.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
              rsp_comb.fault_q = {27'd0, {req_i.shift_addr[20:3], 3'd0} + ({17'd0, req_i.accum_meta_rsp_q} << 3)};
              rsp_comb.accum_meta_error_q = 1'b1;
            end else begin
              for (integer lane = 0; lane < 8; lane = lane + 1) begin
                if (req_i.accum_meta_rsp_q == 4'd0 && 32'(lane) < {27'd0, req_i.desc_tile_cols})
                  rsp_comb.common_shift_q[lane] = req_i.l1_rsp_rdata_i[lane*8 +: 8];
                else if (req_i.accum_meta_rsp_q == 4'd1 && 32'(lane) + 32'd8 < {27'd0, req_i.desc_tile_cols})
                  rsp_comb.common_shift_q[lane+8] = req_i.l1_rsp_rdata_i[lane*8 +: 8];
              end
            end
          end
          if (req_i.accum_meta_error_q || req_i.l1_rsp_status_i != 3'd0) begin
            if (req_i.accum_meta_rsp_q + 4'd1 ==
                req_i.accum_meta_req_q + {3'd0, req_i.fin_shift_req_fire})
              rsp_comb.state_q = DONE;
          end else if (req_i.accum_meta_rsp_q + 4'd1 >= fin_shift_beats) begin
            rsp_comb.final_wide_req_q = 6'd0;
            rsp_comb.final_wide_rsp_q = 6'd0;
            rsp_comb.final_wide_error_q = 1'b0;
            rsp_comb.state_q = FIN_WIDE0;
          end
        end
      end

      FIN_WIDE0: begin
        if (req_i.final_wide_req_fire)
          rsp_comb.final_wide_req_q = req_i.final_wide_req_q + 6'd1;
        if (req_i.final_wide_rsp_fire) begin
          rsp_comb.final_wide_rsp_q = req_i.final_wide_rsp_q + 6'd1;
          if (!req_i.final_wide_error_q) begin
            if (req_i.l1_rsp_status_i != 3'd0) begin
              rsp_comb.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
              rsp_comb.fault_q = {27'd0, req_i.wide_addr + ({15'd0, req_i.final_wide_rsp_q} << 3)};
              rsp_comb.final_wide_error_q = 1'b1;
            end else if (req_i.final_wide_high_invalid) begin
              rsp_comb.status_q = NPU_STATUS_NUMERIC_EXCEPTION;
              rsp_comb.final_wide_error_q = 1'b1;
            end
          end
          if (req_i.final_wide_error_q || req_i.l1_rsp_status_i != 3'd0 ||
              req_i.final_wide_high_invalid) begin
            if (req_i.final_wide_rsp_q + 6'd1 ==
                req_i.final_wide_req_q + {5'd0, req_i.final_wide_req_fire})
              rsp_comb.state_q = DONE;
          end else if (req_i.final_wide_rsp_q + 6'd1 >= req_i.final_wide_beat_count) begin
            // 末拍宽数据返回当拍同步拉起 u_final_pipeline，省去 1 拍 FIN_ALIGN_PREP 气泡。
            rsp_comb.state_q = FIN_ALIGN;
          end
        end
      end

      FIN_ALIGN_PREP: rsp_comb.state_q = FIN_ALIGN;

      FIN_ALIGN: begin
        for (integer lane = 0; lane < SCALE_LANES; lane = lane + 1)
          if ({27'd0, req_i.column_q} + 32'(lane) < {27'd0, req_i.desc_tile_cols}) begin
            rsp_comb.final_aligned_q[lane] = req_i.scale_align_rsp.final_value;
            rsp_comb.final_align_overflow_q[lane] = req_i.scale_align_rsp.final_overflow;
          end else begin
            rsp_comb.final_aligned_q[lane] = 64'd0;
            rsp_comb.final_align_overflow_q[lane] = 1'b0;
          end
        rsp_comb.state_q = FIN_MUL_REQ;
      end

      FIN_MUL_REQ: begin
        if (|(req_i.final_align_overflow_q & req_i.mul_lane_active)) begin
          rsp_comb.status_q = NPU_STATUS_NUMERIC_EXCEPTION;
          rsp_comb.state_q = DONE;
        end else if (req_i.mul_issue_ready) rsp_comb.state_q = FIN_MUL_WAIT;
      end

      FIN_MUL_WAIT: if (req_i.mul_response_valid) begin
        if (|(req_i.mul_overflow & req_i.mul_lane_active)) begin
          rsp_comb.status_q = NPU_STATUS_NUMERIC_EXCEPTION;
          rsp_comb.state_q = DONE;
        end else rsp_comb.state_q = FIN_RNE_REQ;
      end

      FIN_RNE_REQ: if (req_i.rne_issue_ready) rsp_comb.state_q = FIN_RNE_WAIT;

      FIN_RNE_WAIT: if (req_i.rne_response_valid) begin
        if (|(req_i.final_round_overflow & req_i.mul_lane_active)) begin
          rsp_comb.status_q = NPU_STATUS_NUMERIC_EXCEPTION;
          rsp_comb.state_q = DONE;
        end else begin
          for (integer lane = 0; lane < SCALE_LANES; lane = lane + 1)
            if (req_i.mul_lane_active[lane])
              rsp_comb.output_code_q[req_i.column_q + 4'(lane)] = req_i.final_code[lane];
          if ({27'd0, req_i.column_q} + {27'd0, SCALE_LANE_COUNT} >= {27'd0, req_i.desc_tile_cols}) begin
            rsp_comb.accum_meta_req_q = 4'd0;
            rsp_comb.accum_meta_rsp_q = 4'd0;
            rsp_comb.accum_meta_error_q = 1'b0;
            rsp_comb.mem_write_q = 1'b1;
            rsp_comb.state_q = FIN_STORE;
          end else begin
            rsp_comb.column_q = req_i.column_q + SCALE_LANE_COUNT;
            rsp_comb.state_q = FIN_ALIGN_PREP;
          end
        end
      end

      FIN_STORE_PREP: begin
        rsp_comb.accum_meta_req_q = 4'd0;
        rsp_comb.accum_meta_rsp_q = 4'd0;
        rsp_comb.accum_meta_error_q = 1'b0;
        rsp_comb.mem_write_q = 1'b1;
        rsp_comb.state_q = FIN_STORE;
      end

      FIN_STORE: begin
        // 连续流式写回全部打包输出拍与末尾 final_count 拍，消除逐拍 PREP/MEM_REQ/MEM_WAIT 气泡。
        if (req_i.fin_store_req_fire)
          rsp_comb.accum_meta_req_q = req_i.accum_meta_req_q + 4'd1;
        if (req_i.fin_store_rsp_fire) begin
          rsp_comb.accum_meta_rsp_q = req_i.accum_meta_rsp_q + 4'd1;
          if (!req_i.accum_meta_error_q && req_i.l1_rsp_status_i != 3'd0) begin
            rsp_comb.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
            rsp_comb.fault_q = {27'd0,
              (req_i.accum_meta_rsp_q < req_i.fin_store_data_beats)
                ? (req_i.output_addr + ({17'd0, req_i.accum_meta_rsp_q} << 3))
                : (req_i.state_addr + 21'd56)};
            rsp_comb.accum_meta_error_q = 1'b1;
          end
          if (req_i.accum_meta_error_q || req_i.l1_rsp_status_i != 3'd0) begin
            if (req_i.accum_meta_rsp_q + 4'd1 ==
                req_i.accum_meta_req_q + {3'd0, req_i.fin_store_req_fire})
              rsp_comb.state_q = DONE;
          end else if (req_i.accum_meta_rsp_q + 4'd1 >= req_i.fin_store_total_beats) begin
            // 末拍写响应到达即完成 tile 校验与 batch 行推进，省去 1 拍 FIN_FINISH 气泡。
            if (req_i.desc_last != (req_i.tile_index + 32'd1 == {17'd0, req_i.desc_total_tiles})) begin
              rsp_comb.status_q = NPU_STATUS_BAD_DESC;
              rsp_comb.state_q = DONE;
            end else begin
              rsp_comb.progress_q = req_i.progress_q + {59'd0, req_i.desc_tile_cols};
              if (!req_i.batch_row_last) begin
                rsp_comb.batch_row_q = req_i.batch_row_q + 2'd1;
                rsp_comb.activation_sum_cache_valid_q = 1'b0;
                rsp_comb.state_req_q = 3'd0;
                rsp_comb.state_rsp_q = 3'd0;
                rsp_comb.state_error_q = 1'b0;
                rsp_comb.state_q = STATE0;
              end else rsp_comb.state_q = DONE;
            end
          end
        end
      end

      FIN_COUNT_WR: rsp_comb.state_q = FIN_FINISH;

      FIN_FINISH: begin
        if (req_i.desc_last != (req_i.tile_index + 32'd1 == {17'd0, req_i.desc_total_tiles})) begin
          rsp_comb.status_q = NPU_STATUS_BAD_DESC;
          rsp_comb.state_q = DONE;
        end else begin
          rsp_comb.progress_q = req_i.progress_q + {59'd0, req_i.desc_tile_cols};
          if (!req_i.batch_row_last) begin
            rsp_comb.batch_row_q = req_i.batch_row_q + 2'd1;
            rsp_comb.activation_sum_cache_valid_q = 1'b0;
            rsp_comb.state_req_q = 3'd0;
            rsp_comb.state_rsp_q = 3'd0;
            rsp_comb.state_error_q = 1'b0;
            rsp_comb.state_q = STATE0;
          end else rsp_comb.state_q = DONE;
        end
      end

      DONE: if (req_i.done_ready_i) rsp_comb.state_q = IDLE;
      default: begin end
    endcase
  end
endmodule
