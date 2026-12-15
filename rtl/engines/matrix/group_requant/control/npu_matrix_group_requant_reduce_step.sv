// 跨tile幅度归约及公共输出scale。仅产生组合更新，任务控制寄存器保持集中提交。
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
  wire [8:0] shift_sum = {1'b0,req_i.activation_shift_q}+{1'b0,req_i.row_shift_q};
  always_comb begin
    rsp_comb.activation_sum_cache_valid_q = base_i.activation_sum_cache_valid_q;
    rsp_comb.batch_row_q = base_i.batch_row_q;
    rsp_comb.beat_q = base_i.beat_q;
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
    case (req_i.state_q)
        RED_CHECK: begin
          if (req_i.accum_count_q != {17'd0,req_i.desc_total_tiles} || !req_i.desc_first || !req_i.desc_last ||
              shift_sum > 9'd126) begin
            rsp_comb.status_q = NPU_STATUS_BAD_DESC;
            rsp_comb.state_q = DONE;
          end else begin
            rsp_comb.beat_q = 0;
            rsp_comb.reduce_tile_q = 0;
      rsp_comb.global_shift_q = 0;
      rsp_comb.global_max_q = 0;
      rsp_comb.red_existing_q = 0;
      rsp_comb.red_incoming_q = 0;
      rsp_comb.red_overflow_q = 1'b0;
            rsp_comb.mem_write_q = 0;
            rsp_comb.mem_addr_q = req_i.summary_addr;
            rsp_comb.mem_resume_q = RED0;
            rsp_comb.state_q = MEM_REQ;
          end
        end
        RED0: begin
          if (req_i.mem_rdata_q[31:0] != ({16'd0,req_i.reduce_tile_q}<<4)) begin
            rsp_comb.status_q = NPU_STATUS_BAD_DESC; rsp_comb.state_q = DONE;
          end else begin
            rsp_comb.mem_addr_q = req_i.summary_addr+({5'd0,req_i.reduce_tile_q}<<5)+21'd8;
            rsp_comb.mem_resume_q = RED1;
            rsp_comb.state_q = MEM_REQ;
          end
        end
        RED1: begin
          rsp_comb.summary_shift_q = req_i.mem_rdata_q[7:0];
          rsp_comb.mem_addr_q = req_i.summary_addr+({5'd0,req_i.reduce_tile_q}<<5)+21'd16;
          rsp_comb.mem_resume_q = RED2;
          rsp_comb.state_q = MEM_REQ;
        end
        RED2: begin
          rsp_comb.summary_value_q[63:0] = req_i.mem_rdata_q;
          rsp_comb.red_existing_q = req_i.global_max_q;
          rsp_comb.red_incoming_q = req_i.mem_rdata_q;
          rsp_comb.red_align_existing_q = req_i.summary_shift_q > req_i.global_shift_q;
          if (req_i.summary_shift_q > req_i.global_shift_q) begin
            rsp_comb.tile_align_operand_q[0] = req_i.global_max_q;
            rsp_comb.tile_align_amount_q[0] = 4'(req_i.summary_shift_q-req_i.global_shift_q);
            rsp_comb.red_overflow_q = req_i.summary_shift_q-req_i.global_shift_q > 8'd15;
          end else begin
            rsp_comb.tile_align_operand_q[0] = req_i.mem_rdata_q;
            rsp_comb.tile_align_amount_q[0] = 4'(req_i.global_shift_q-req_i.summary_shift_q);
            rsp_comb.red_overflow_q = req_i.global_shift_q-req_i.summary_shift_q > 8'd15;
          end
          rsp_comb.mem_addr_q = req_i.summary_addr+({5'd0,req_i.reduce_tile_q}<<5)+21'd24;
          rsp_comb.mem_resume_q = RED3;
          rsp_comb.state_q = MEM_REQ;
        end
        RED3: begin
          if (req_i.mem_rdata_q != 0) begin
            rsp_comb.status_q = NPU_STATUS_NUMERIC_EXCEPTION;
            rsp_comb.state_q = DONE;
          end else if (req_i.reduce_tile_q == 0) begin
            rsp_comb.global_shift_q = req_i.summary_shift_q;
            rsp_comb.global_max_q = req_i.summary_value_q;
            if ({16'd0,req_i.reduce_tile_q}+1'b1 >= req_i.desc_total_tiles)
              rsp_comb.state_q = RED_MUL_REQ;
            else begin
              rsp_comb.reduce_tile_q = req_i.reduce_tile_q+1'b1;
              rsp_comb.mem_addr_q = req_i.summary_addr+
                ({5'd0,req_i.reduce_tile_q+16'd1}<<5);
              rsp_comb.mem_resume_q = RED0;
              rsp_comb.state_q = MEM_REQ;
            end
          end else if (req_i.red_overflow_q) begin
            rsp_comb.status_q = NPU_STATUS_NUMERIC_EXCEPTION;
            rsp_comb.state_q = DONE;
          end else begin
            if (req_i.summary_shift_q > req_i.global_shift_q) begin
              rsp_comb.global_shift_q = req_i.summary_shift_q;
              rsp_comb.global_max_q = req_i.red_existing_q > req_i.summary_value_q
                ? req_i.red_existing_q : req_i.summary_value_q;
            end else if (req_i.red_incoming_q > req_i.global_max_q)
              rsp_comb.global_max_q = req_i.red_incoming_q;
            if ({16'd0,req_i.reduce_tile_q}+1'b1 >= req_i.desc_total_tiles)
              rsp_comb.state_q = RED_MUL_REQ;
            else begin
              rsp_comb.reduce_tile_q = req_i.reduce_tile_q+1'b1;
              rsp_comb.mem_addr_q = req_i.summary_addr+
                ({5'd0,req_i.reduce_tile_q+16'd1}<<5);
              rsp_comb.mem_resume_q = RED0;
              rsp_comb.state_q = MEM_REQ;
            end
          end
        end
        RED_MUL_REQ: begin
          if (req_i.mul_issue_ready) rsp_comb.state_q = RED_MUL_WAIT;
        end
        RED_MUL_WAIT: if (req_i.mul_response_valid) begin
          if (req_i.mul_overflow[0]) begin
            rsp_comb.status_q = NPU_STATUS_NUMERIC_EXCEPTION; rsp_comb.state_q = DONE;
          end else begin
            rsp_comb.scaled_max_q = req_i.mul_result[0];
            rsp_comb.scale_threshold_q = 95'd32767;
            rsp_comb.output_shift_q = 0;
            rsp_comb.state_q = RED_MAX0;
          end
        end
        RED_MAX0: begin
          if (req_i.scaled_max_q > req_i.scale_threshold_q && req_i.output_shift_q < 8'd94) begin
            rsp_comb.scale_threshold_q = req_i.scale_threshold_q << 1;
            rsp_comb.output_shift_q = req_i.output_shift_q+1'b1;
          end else if (req_i.scaled_max_q > req_i.scale_threshold_q ||
              {1'b0,req_i.global_shift_q}+{1'b0,req_i.activation_shift_q} > 9'd126 ||
              req_i.scale_align_rsp.output_exponent < -11'sd126 ||
              req_i.scale_align_rsp.output_exponent > 11'sd127) begin
            rsp_comb.status_q = NPU_STATUS_NUMERIC_EXCEPTION; rsp_comb.state_q = DONE;
          end else begin
            rsp_comb.row_shift_q = req_i.global_shift_q;
            rsp_comb.output_scale_bits_q = req_i.scale_align_rsp.output_scale;
            rsp_comb.mem_write_q = 1;
            rsp_comb.mem_wstrb_q = 8'hff;
            rsp_comb.mem_addr_q = req_i.state_addr+20'd32;
            rsp_comb.mem_wdata_q = req_i.scaled_max_q[63:0];
            rsp_comb.mem_resume_q = RED_MAX1;
            rsp_comb.state_q = MEM_REQ;
          end
        end
        RED_MAX1: begin
          rsp_comb.mem_addr_q = req_i.state_addr+20'd40;
          rsp_comb.mem_wdata_q = {{33{1'b0}},req_i.scaled_max_q[94:64]};
          rsp_comb.mem_resume_q = RED_CONTROL;
          rsp_comb.state_q = MEM_REQ;
        end
        RED_CONTROL: begin
          rsp_comb.mem_addr_q = req_i.state_addr+20'd24;
          rsp_comb.mem_wdata_q = (req_i.control_beat_q & 64'hff00_00ff_ffff_ffff) |
                         ({56'd0,req_i.global_shift_q} << 40) |
                         ({56'd0,req_i.output_shift_q} << 48);
          rsp_comb.mem_resume_q = RED_COUNTS;
          rsp_comb.state_q = MEM_REQ;
        end
        RED_COUNTS: begin
          rsp_comb.mem_addr_q = req_i.state_addr+21'd48;
          rsp_comb.mem_wdata_q = {17'd0,req_i.desc_total_tiles,req_i.accum_count_q};
          rsp_comb.mem_resume_q = RED_FLAGS;
          rsp_comb.state_q = MEM_REQ;
        end
        RED_FLAGS: begin
          rsp_comb.mem_addr_q = req_i.state_addr+20'd8;
          rsp_comb.mem_wdata_q = {req_i.state_total_q,req_i.state_flags_q|M4TS_REDUCED};
          rsp_comb.mem_resume_q = RED_STATE_SCALE;
          rsp_comb.state_q = MEM_REQ;
        end
        RED_STATE_SCALE: begin
          rsp_comb.mem_addr_q = req_i.state_addr+20'd56;
          rsp_comb.mem_wdata_q = {req_i.output_scale_bits_q,req_i.final_count_q};
          rsp_comb.mem_resume_q = RED_OUTPUT_SCALE;
          rsp_comb.state_q = MEM_REQ;
        end
        RED_OUTPUT_SCALE: begin
          rsp_comb.mem_addr_q = {req_i.output_scale_addr[20:3],3'd0};
          rsp_comb.mem_wdata_q = 64'(req_i.output_scale_bits_q) <<
                         (req_i.output_scale_addr[2:0]*8);
          rsp_comb.mem_wstrb_q = 8'h0f << req_i.output_scale_addr[2:0];
          rsp_comb.mem_resume_q = RED_FINISH;
          rsp_comb.state_q = MEM_REQ;
        end
        RED_FINISH: begin
          rsp_comb.progress_q = req_i.progress_q+{49'd0,req_i.desc_total_tiles};
          if (!req_i.batch_row_last) begin
            rsp_comb.batch_row_q = req_i.batch_row_q+1'b1;
            rsp_comb.activation_sum_cache_valid_q = 1'b0;
            rsp_comb.state_req_q = 0;
            rsp_comb.state_rsp_q = 0;
            rsp_comb.state_error_q = 1'b0;
            rsp_comb.state_q = STATE0;
          end else rsp_comb.state_q = DONE;
        end

      default: begin end
    endcase
  end
endmodule
