// 任务校验、L1事务桥与状态记录读取。仅产生组合更新，任务控制寄存器保持集中提交。
module npu_matrix_group_requant_setup_step #(parameter bit DIRECT_RESULT_BYPASS = 1'b0) (
  input npu_matrix_group_requant_control_pkg::group_requant_setup_step_req_t req_i,
  input npu_matrix_group_requant_control_pkg::group_requant_control_state_t base_i,
  output npu_matrix_group_requant_control_pkg::group_requant_setup_step_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_matrix_group_requant_control_pkg::*;
  always_comb begin
    rsp_o.accum_count_q = base_i.accum_count_q;
    rsp_o.activation_multiplier_q = base_i.activation_multiplier_q;
    rsp_o.activation_shift_q = base_i.activation_shift_q;
    rsp_o.batch_row_q = base_i.batch_row_q;
    rsp_o.context_before_scratch_q = base_i.context_before_scratch_q;
    rsp_o.control_beat_q = base_i.control_beat_q;
    rsp_o.desc_valid_q = base_i.desc_valid_q;
    rsp_o.fault_q = base_i.fault_q;
    rsp_o.final_count_q = base_i.final_count_q;
    rsp_o.group_count_q = base_i.group_count_q;
    rsp_o.mem_rdata_q = base_i.mem_rdata_q;
    rsp_o.mem_write_q = base_i.mem_write_q;
    rsp_o.output_scale_bits_q = base_i.output_scale_bits_q;
    rsp_o.output_shift_q = base_i.output_shift_q;
    rsp_o.pipe_direct_done_q = base_i.pipe_direct_done_q;
    rsp_o.pipe_direct_inflight_q = base_i.pipe_direct_inflight_q;
    rsp_o.pipe_direct_pending_q = base_i.pipe_direct_pending_q;
    rsp_o.profile_addr_q = base_i.profile_addr_q;
    rsp_o.profile_bytes_q = base_i.profile_bytes_q;
    rsp_o.profile_complete_q = base_i.profile_complete_q;
    rsp_o.profile_entry_count_q = base_i.profile_entry_count_q;
    rsp_o.profile_prefetch_q = base_i.profile_prefetch_q;
    rsp_o.profile_tile_cols_q = base_i.profile_tile_cols_q;
    rsp_o.progress_q = base_i.progress_q;
    rsp_o.reduce_count_q = base_i.reduce_count_q;
    rsp_o.required_profile_bytes_compact_q = base_i.required_profile_bytes_compact_q;
    rsp_o.required_profile_bytes_legacy_q = base_i.required_profile_bytes_legacy_q;
    rsp_o.row_shift_q = base_i.row_shift_q;
    rsp_o.state_error_q = base_i.state_error_q;
    rsp_o.state_flags_q = base_i.state_flags_q;
    rsp_o.state_q = base_i.state_q;
    rsp_o.state_req_q = base_i.state_req_q;
    rsp_o.state_rsp_q = base_i.state_rsp_q;
    rsp_o.state_total_q = base_i.state_total_q;
    rsp_o.status_q = base_i.status_q;
    case (req_i.state_q)
        IDLE: begin
          rsp_o.status_q = NPU_STATUS_SUCCESS;
          rsp_o.fault_q = '0;
          rsp_o.progress_q = '0;
          rsp_o.mem_write_q = 1'b0;
          rsp_o.pipe_direct_pending_q = 1'b0;
          rsp_o.pipe_direct_inflight_q = 1'b0;
          rsp_o.pipe_direct_done_q = 1'b0;
          rsp_o.context_before_scratch_q = 1'b0;
          rsp_o.profile_prefetch_q = 1'b0;
          rsp_o.profile_complete_q = 1'b0;
          rsp_o.batch_row_q = 0;
          if (req_i.task_fire) begin
            rsp_o.desc_valid_q = req_i.desc_valid;
            rsp_o.state_q = CHECK;
          end
        end
        CHECK: begin
          /* Capture derived profile sizes after the accepted descriptor's
           * validity result has been registered at the task handshake. */
          rsp_o.group_count_q = req_i.desc_k[12:7];
          rsp_o.profile_bytes_q = req_i.profile_bytes;
          rsp_o.profile_entry_count_q =
            req_i.desc_k[12:7] * req_i.desc_tile_cols[4:0];
          rsp_o.profile_tile_cols_q = req_i.desc_tile_cols[4:0];
          rsp_o.profile_addr_q = req_i.profile_addr;
          rsp_o.batch_row_q = 0;
          rsp_o.state_q = VALIDATE;
        end
        VALIDATE: begin
          /* Profile length is checked several dozen cycles after descriptor
           * capture. Compute both wire formats here so the header-response
           * FSM only sees a registered size and a compare. */
          rsp_o.required_profile_bytes_compact_q = 14'd64 +
            (({8'd0,req_i.group_count_q}*
              {9'd0,((req_i.profile_tile_cols_q+5'd1)>>1)})<<3);
          rsp_o.required_profile_bytes_legacy_q =
            14'd64 + {req_i.profile_entry_count_q,3'b000};
          if (!req_i.desc_valid_q) begin
            rsp_o.status_q = NPU_STATUS_BAD_DESC;
            rsp_o.state_q = DONE;
          end else begin
            rsp_o.state_req_q = 0;
            rsp_o.state_rsp_q = 0;
            rsp_o.state_error_q = 1'b0;
            rsp_o.state_q = STATE0;
          end
        end
        MEM_REQ: if (req_i.l1_req_ready_i) rsp_o.state_q = MEM_WAIT;
        MEM_WAIT: if (req_i.l1_rsp_valid_i) begin
          if (req_i.l1_rsp_status_i != 0) begin
            rsp_o.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
            rsp_o.fault_q = {28'd0,req_i.mem_addr_q};
            if (req_i.pipe_direct_pending_q || req_i.pipe_direct_inflight_q) begin
              rsp_o.pipe_direct_pending_q = 1'b0;
              rsp_o.state_q = PIPE_ABORT;
            end else rsp_o.state_q = DONE;
          end else begin
            rsp_o.mem_rdata_q = req_i.l1_rsp_rdata_i;
            rsp_o.state_q = req_i.mem_resume_q;
          end
        end
        STATE0: begin
          if (req_i.state_req_fire)
            rsp_o.state_req_q = req_i.state_req_q+1'b1;
          if (req_i.state_rsp_fire) begin
            rsp_o.state_rsp_q = req_i.state_rsp_q+1'b1;
            if (!req_i.state_error_q) begin
              if (req_i.l1_rsp_status_i != 0) begin
                rsp_o.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
                rsp_o.fault_q = {28'd0,req_i.state_addr+
                  ((req_i.state_rsp_q == 0 ? 20'd0 :
                    req_i.state_rsp_q == 1 ? 20'd1 :
                    req_i.state_rsp_q == 2 ? 20'd3 :
                    req_i.state_rsp_q == 3 ? 20'd6 : 20'd7)<<3)};
                rsp_o.state_error_q = 1'b1;
              end else if (req_i.state_header_invalid) begin
                rsp_o.status_q = NPU_STATUS_BAD_DESC;
                rsp_o.state_error_q = 1'b1;
              end else begin
                case (req_i.state_rsp_q)
                  1: begin
                    rsp_o.state_flags_q = req_i.l1_rsp_rdata_i[31:0];
                    rsp_o.state_total_q = req_i.l1_rsp_rdata_i[63:32];
                  end
                  2: begin
                    rsp_o.control_beat_q = req_i.l1_rsp_rdata_i;
                    rsp_o.activation_multiplier_q = req_i.l1_rsp_rdata_i[30:0];
                    rsp_o.activation_shift_q = req_i.l1_rsp_rdata_i[39:32];
                    rsp_o.row_shift_q = req_i.l1_rsp_rdata_i[47:40];
                    rsp_o.output_shift_q = req_i.l1_rsp_rdata_i[55:48];
                  end
                  3: begin
                    rsp_o.accum_count_q = req_i.l1_rsp_rdata_i[31:0];
                    rsp_o.reduce_count_q = req_i.l1_rsp_rdata_i[63:32];
                  end
                  4: begin
                    rsp_o.final_count_q = req_i.l1_rsp_rdata_i[31:0];
                    rsp_o.output_scale_bits_q = req_i.l1_rsp_rdata_i[63:32];
                  end
                  default: begin end
                endcase
              end
            end
            if (req_i.state_error_q || req_i.l1_rsp_status_i != 0 ||
                req_i.state_header_invalid) begin
              if (req_i.state_rsp_q+1'b1 ==
                  req_i.state_req_q+{2'd0,req_i.state_req_fire}) begin
                if (req_i.pipe_direct_pending_q || req_i.pipe_direct_inflight_q) begin
                  rsp_o.pipe_direct_pending_q = 1'b0;
                  rsp_o.state_q = PIPE_ABORT;
                end else rsp_o.state_q = DONE;
              end
            end else if (req_i.state_rsp_q == 3'd4) begin
              case (req_i.desc_phase)
                2'd1: rsp_o.state_q = ACC_CHECK;
                2'd2: rsp_o.state_q = RED_CHECK;
                2'd3: rsp_o.state_q = FIN_CHECK;
                default: begin
                  rsp_o.status_q = NPU_STATUS_BAD_DESC;
                  rsp_o.state_q = DONE;
                end
              endcase
            end
          end
        end

      default: begin end
    endcase
  end
endmodule
