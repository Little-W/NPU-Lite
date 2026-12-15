// 跨tile幅度归约及公共输出scale。仅产生组合更新，任务控制寄存器保持集中提交。
// 采用流式 L1 读写与最高有效位两拍对齐跳转，消除 REDUCE 阶段单拍往返与逐位左移气泡。
module npu_matrix_group_requant_reduce_step (
  input  wire npu_matrix_group_requant_control_pkg::group_requant_reduce_step_req_t req_i,
  input  wire npu_matrix_group_requant_control_pkg::group_requant_control_state_t base_i,
  output wire npu_matrix_group_requant_control_pkg::group_requant_reduce_step_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_matrix_group_requant_control_pkg::*;
  group_requant_reduce_step_rsp_t rsp_comb;
  assign rsp_o = rsp_comb;

  // 保留完整的 9-bit 加法结果，校验无需生成通用 32-bit 算术。
  wire [8:0] shift_sum = {1'b0, req_i.activation_shift_q} + {1'b0, req_i.row_shift_q};

  // 采用固定步长（+32/+16/+8/+4/+2/+1）并行阈值比较，避免 95-bit 优先编码器与可变桶形移位器，
  // 在不恶化组合深度的前提下将 RED_MAX0 从最多 94 拍压缩至 <=7 拍，且严格无过冲。
  wire [94:0] thresh_sh32 = {req_i.scale_threshold_q[62:0], 32'd0};
  wire [94:0] thresh_sh16 = {req_i.scale_threshold_q[78:0], 16'd0};
  wire [94:0] thresh_sh8  = {req_i.scale_threshold_q[86:0], 8'd0};
  wire [94:0] thresh_sh4  = {req_i.scale_threshold_q[90:0], 4'd0};
  wire [94:0] thresh_sh2  = {req_i.scale_threshold_q[92:0], 2'd0};
  wire [94:0] thresh_sh1  = {req_i.scale_threshold_q[93:0], 1'b0};

  wire step32_ok = (req_i.output_shift_q <= 8'd48) && (req_i.scaled_max_q > thresh_sh32);
  wire step16_ok = (req_i.output_shift_q <= 8'd64) && (req_i.scaled_max_q > thresh_sh16);
  wire step8_ok  = (req_i.output_shift_q <= 8'd72) && (req_i.scaled_max_q > thresh_sh8);
  wire step4_ok  = (req_i.output_shift_q <= 8'd76) && (req_i.scaled_max_q > thresh_sh4);
  wire step2_ok  = (req_i.output_shift_q <= 8'd78) && (req_i.scaled_max_q > thresh_sh2);

  // RED0 在途请求计数更新：请求发射 +1、响应返回 -1。
  wire [3:0] red_next_outstanding =
    req_i.accum_meta_req_q + {3'd0, req_i.red_read_req_fire} - {3'd0, req_i.red_read_rsp_fire};

  logic red_had_err;

  always_comb begin
    rsp_comb.accum_meta_error_q = base_i.accum_meta_error_q;
    rsp_comb.accum_meta_req_q = base_i.accum_meta_req_q;
    rsp_comb.accum_meta_rsp_q = base_i.accum_meta_rsp_q;
    rsp_comb.activation_sum_cache_valid_q = base_i.activation_sum_cache_valid_q;
    rsp_comb.batch_row_q = base_i.batch_row_q;
    rsp_comb.beat_q = base_i.beat_q;
    rsp_comb.fault_q = base_i.fault_q;
    rsp_comb.global_max_q = base_i.global_max_q;
    rsp_comb.global_shift_q = base_i.global_shift_q;
    rsp_comb.mem_addr_q = base_i.mem_addr_q;
    rsp_comb.mem_resume_q = base_i.mem_resume_q;
    rsp_comb.mem_wdata_q = base_i.mem_wdata_q;
    rsp_comb.mem_write_q = base_i.mem_write_q;
    rsp_comb.mem_wstrb_q = base_i.mem_wstrb_q;
    rsp_comb.output_scale_bits_q = base_i.output_scale_bits_q;
    rsp_comb.output_shift_q = base_i.output_shift_q;
    rsp_comb.progress_q = base_i.progress_q;
    rsp_comb.red_align_existing_q = base_i.red_align_existing_q;
    rsp_comb.red_existing_q = base_i.red_existing_q;
    rsp_comb.red_incoming_q = base_i.red_incoming_q;
    rsp_comb.red_overflow_q = base_i.red_overflow_q;
    rsp_comb.red_req_beat_q = base_i.red_req_beat_q;
    rsp_comb.red_req_tile_q = base_i.red_req_tile_q;
    rsp_comb.reduce_tile_q = base_i.reduce_tile_q;
    rsp_comb.row_shift_q = base_i.row_shift_q;
    rsp_comb.scale_threshold_q = base_i.scale_threshold_q;
    rsp_comb.scaled_max_q = base_i.scaled_max_q;
    rsp_comb.state_error_q = base_i.state_error_q;
    rsp_comb.state_q = base_i.state_q;
    rsp_comb.state_req_q = base_i.state_req_q;
    rsp_comb.state_rsp_q = base_i.state_rsp_q;
    rsp_comb.status_q = base_i.status_q;
    rsp_comb.summary_shift_q = base_i.summary_shift_q;
    rsp_comb.summary_value_q = base_i.summary_value_q;
    rsp_comb.tile_align_amount_q = base_i.tile_align_amount_q;
    rsp_comb.tile_align_operand_q = base_i.tile_align_operand_q;
    red_had_err = req_i.state_error_q;

    case (req_i.state_q)
      RED_CHECK: begin
        if (req_i.accum_count_q != {17'd0, req_i.desc_total_tiles} ||
            !req_i.desc_first || !req_i.desc_last || shift_sum > 9'd126) begin
          rsp_comb.status_q = NPU_STATUS_BAD_DESC;
          rsp_comb.state_q = DONE;
        end else begin
          // 启动流式 summary 读取，按 1 beat/cycle 连续读取所有 tile 的 4 拍摘要。
          rsp_comb.beat_q = 4'd0;
          rsp_comb.reduce_tile_q = 16'd0;
          rsp_comb.red_req_tile_q = 16'd0;
          rsp_comb.red_req_beat_q = 2'd0;
          rsp_comb.accum_meta_req_q = 4'd0;
          rsp_comb.state_error_q = 1'b0;
          rsp_comb.global_shift_q = 8'd0;
          rsp_comb.global_max_q = 64'd0;
          rsp_comb.red_existing_q = 64'd0;
          rsp_comb.red_incoming_q = 64'd0;
          rsp_comb.red_overflow_q = 1'b0;
          rsp_comb.mem_write_q = 1'b0;
          rsp_comb.mem_addr_q = req_i.summary_addr;
          rsp_comb.state_q = RED0;
        end
      end

      RED0: begin
        // 流式读取全部 tile summary，Beat 2 触发对齐、Beat 3 利用 capture_base 结果直接合并。
        rsp_comb.accum_meta_req_q = red_next_outstanding;
        if (req_i.red_read_req_fire) begin
          rsp_comb.mem_addr_q = base_i.mem_addr_q + 21'd8;
          if (req_i.red_req_beat_q == 2'd3) begin
            rsp_comb.red_req_beat_q = 2'd0;
            rsp_comb.red_req_tile_q = req_i.red_req_tile_q + 16'd1;
          end else begin
            rsp_comb.red_req_beat_q = req_i.red_req_beat_q + 2'd1;
          end
        end
        if (req_i.red_read_rsp_fire) begin
          if (!req_i.state_error_q) begin
            if (req_i.l1_rsp_status_i != 3'd0) begin
              red_had_err = 1'b1;
              rsp_comb.state_error_q = 1'b1;
              rsp_comb.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
              rsp_comb.fault_q = {27'd0, req_i.summary_addr +
                ({5'd0, req_i.reduce_tile_q} << 5) + {16'd0, req_i.beat_q[1:0], 3'b000}};
            end else begin
              case (req_i.beat_q[1:0])
                2'd0: begin
                  if (req_i.l1_rsp_rdata_i[31:0] != ({16'd0, req_i.reduce_tile_q} << 4)) begin
                    red_had_err = 1'b1;
                    rsp_comb.state_error_q = 1'b1;
                    rsp_comb.status_q = NPU_STATUS_BAD_DESC;
                  end
                end
                2'd1: begin
                  rsp_comb.summary_shift_q = req_i.l1_rsp_rdata_i[7:0];
                end
                2'd2: begin
                  rsp_comb.summary_value_q[63:0] = req_i.l1_rsp_rdata_i;
                  rsp_comb.red_existing_q = req_i.global_max_q;
                  rsp_comb.red_incoming_q = req_i.l1_rsp_rdata_i;
                  rsp_comb.red_align_existing_q = req_i.summary_shift_q > req_i.global_shift_q;
                  if (req_i.summary_shift_q > req_i.global_shift_q) begin
                    rsp_comb.tile_align_operand_q[0] = req_i.global_max_q;
                    rsp_comb.tile_align_amount_q[0] = 4'(req_i.summary_shift_q - req_i.global_shift_q);
                    rsp_comb.red_overflow_q = (req_i.summary_shift_q - req_i.global_shift_q) > 8'd15;
                  end else begin
                    rsp_comb.tile_align_operand_q[0] = req_i.l1_rsp_rdata_i;
                    rsp_comb.tile_align_amount_q[0] = 4'(req_i.global_shift_q - req_i.summary_shift_q);
                    rsp_comb.red_overflow_q = (req_i.global_shift_q - req_i.summary_shift_q) > 8'd15;
                  end
                end
                default: begin
                  if (req_i.l1_rsp_rdata_i != 64'd0) begin
                    red_had_err = 1'b1;
                    rsp_comb.state_error_q = 1'b1;
                    rsp_comb.status_q = NPU_STATUS_NUMERIC_EXCEPTION;
                  end else if (req_i.reduce_tile_q == 16'd0) begin
                    rsp_comb.global_shift_q = req_i.summary_shift_q;
                    rsp_comb.global_max_q = req_i.summary_value_q;
                  end else if (base_i.red_overflow_q) begin
                    red_had_err = 1'b1;
                    rsp_comb.state_error_q = 1'b1;
                    rsp_comb.status_q = NPU_STATUS_NUMERIC_EXCEPTION;
                  end else begin
                    if (req_i.summary_shift_q > req_i.global_shift_q) begin
                      rsp_comb.global_shift_q = req_i.summary_shift_q;
                      rsp_comb.global_max_q = base_i.red_existing_q > req_i.summary_value_q
                        ? base_i.red_existing_q : req_i.summary_value_q;
                    end else if (base_i.red_incoming_q > req_i.global_max_q) begin
                      rsp_comb.global_max_q = base_i.red_incoming_q;
                    end
                  end
                  rsp_comb.reduce_tile_q = req_i.reduce_tile_q + 16'd1;
                end
              endcase
            end
            rsp_comb.beat_q = {2'd0, req_i.beat_q[1:0] + 2'd1};
          end
          if (red_had_err) begin
            if (red_next_outstanding == 4'd0)
              rsp_comb.state_q = DONE;
          end else if (req_i.beat_q[1:0] == 2'd3 &&
                       ({16'd0, req_i.reduce_tile_q} + 32'd1 >= {17'd0, req_i.desc_total_tiles})) begin
            rsp_comb.state_q = RED_MUL_REQ;
          end
        end
      end

      RED_MUL_REQ: begin
        if (req_i.mul_issue_ready) rsp_comb.state_q = RED_MUL_WAIT;
      end

      RED_MUL_WAIT: if (req_i.mul_response_valid) begin
        if (req_i.mul_overflow[0]) begin
          rsp_comb.status_q = NPU_STATUS_NUMERIC_EXCEPTION;
          rsp_comb.state_q = DONE;
        end else begin
          rsp_comb.scaled_max_q = req_i.mul_result[0];
          rsp_comb.scale_threshold_q = 95'd32767;
          rsp_comb.output_shift_q = 8'd0;
          rsp_comb.state_q = RED_MAX0;
        end
      end

      RED_MAX0: begin
        // 并行固定步长倍增缩放，每拍最多推进 32 位，无过冲且与逐位移位严格数值等价。
        if (req_i.scaled_max_q > req_i.scale_threshold_q && req_i.output_shift_q < 8'd94) begin
          if (step32_ok) begin
            rsp_comb.scale_threshold_q = thresh_sh32;
            rsp_comb.output_shift_q = req_i.output_shift_q + 8'd32;
          end else if (step16_ok) begin
            rsp_comb.scale_threshold_q = thresh_sh16;
            rsp_comb.output_shift_q = req_i.output_shift_q + 8'd16;
          end else if (step8_ok) begin
            rsp_comb.scale_threshold_q = thresh_sh8;
            rsp_comb.output_shift_q = req_i.output_shift_q + 8'd8;
          end else if (step4_ok) begin
            rsp_comb.scale_threshold_q = thresh_sh4;
            rsp_comb.output_shift_q = req_i.output_shift_q + 8'd4;
          end else if (step2_ok) begin
            rsp_comb.scale_threshold_q = thresh_sh2;
            rsp_comb.output_shift_q = req_i.output_shift_q + 8'd2;
          end else begin
            rsp_comb.scale_threshold_q = thresh_sh1;
            rsp_comb.output_shift_q = req_i.output_shift_q + 8'd1;
          end
        end else if (req_i.scaled_max_q > req_i.scale_threshold_q ||
            {1'b0, req_i.global_shift_q} + {1'b0, req_i.activation_shift_q} > 9'd126 ||
            req_i.scale_align_rsp.output_exponent < -11'sd126 ||
            req_i.scale_align_rsp.output_exponent > 11'sd127) begin
          rsp_comb.status_q = NPU_STATUS_NUMERIC_EXCEPTION;
          rsp_comb.state_q = DONE;
        end else begin
          // 进入流式 7 拍状态与输出 scale 写回，消除 7 次单拍 MEM_REQ/MEM_WAIT 往返。
          rsp_comb.row_shift_q = req_i.global_shift_q;
          rsp_comb.output_scale_bits_q = req_i.scale_align_rsp.output_scale;
          rsp_comb.accum_meta_req_q = 4'd0;
          rsp_comb.accum_meta_rsp_q = 4'd0;
          rsp_comb.accum_meta_error_q = 1'b0;
          rsp_comb.state_q = RED_MAX1;
        end
      end

      RED_MAX1: begin
        // 连续流式写回 7 拍 REDUCE 状态与 output_scale，错误时排空在途写响应。
        if (req_i.red_wr_req_fire)
          rsp_comb.accum_meta_req_q = req_i.accum_meta_req_q + 4'd1;
        if (req_i.red_wr_rsp_fire) begin
          rsp_comb.accum_meta_rsp_q = req_i.accum_meta_rsp_q + 4'd1;
          if (!req_i.accum_meta_error_q && req_i.l1_rsp_status_i != 3'd0) begin
            rsp_comb.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
            rsp_comb.fault_q = {27'd0, req_i.red_wr_rsp_addr};
            rsp_comb.accum_meta_error_q = 1'b1;
          end
          if (req_i.accum_meta_error_q || req_i.l1_rsp_status_i != 3'd0) begin
            if (req_i.accum_meta_rsp_q + 4'd1 ==
                req_i.accum_meta_req_q + {3'd0, req_i.red_wr_req_fire})
              rsp_comb.state_q = DONE;
          end else if (req_i.accum_meta_rsp_q + 4'd1 >= 4'd7) begin
            // 末拍写响应到达即提交进度并推进 batch 行，省去 1 拍 RED_FINISH 气泡。
            rsp_comb.progress_q = req_i.progress_q + {49'd0, req_i.desc_total_tiles};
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

      RED_FINISH: begin
        rsp_comb.progress_q = req_i.progress_q + {49'd0, req_i.desc_total_tiles};
        if (!req_i.batch_row_last) begin
          rsp_comb.batch_row_q = req_i.batch_row_q + 2'd1;
          rsp_comb.activation_sum_cache_valid_q = 1'b0;
          rsp_comb.state_req_q = 3'd0;
          rsp_comb.state_rsp_q = 3'd0;
          rsp_comb.state_error_q = 1'b0;
          rsp_comb.state_q = STATE0;
        end else rsp_comb.state_q = DONE;
      end

      default: begin end
    endcase
  end
endmodule
