// Profile有序响应退休与故障排空；只更新控制快照，不保存重复状态/数据RAM。
// 与主控制器的Direct/对齐响应捕获串接，保留同拍更新的原优先级。
module npu_matrix_group_requant_profile_retire_step #(
  parameter bit DIRECT_RESULT_BYPASS = 1'b1
) (
  input  wire npu_matrix_group_requant_control_pkg::group_requant_control_state_t state_i,base_i,
  input  wire direct_sum_capable_i,
  input  wire active_i,request_fire_i,response_fire_i,entry_invalid_i,
  input  wire [2:0] response_status_i,
  output wire npu_matrix_group_requant_control_pkg::group_requant_control_state_t result_o
);
  import npu_engine_pkg::*;
  import npu_matrix_group_requant_control_pkg::*;
  group_requant_control_state_t result_comb;
  assign result_o = result_comb;
  always_comb begin
    result_comb=base_i;
      if (active_i) begin
          if (request_fire_i)
            result_comb.profile_req_q = state_i.profile_req_q+1'b1;
          if (response_fire_i) begin
            result_comb.profile_rsp_q = state_i.profile_rsp_q+1'b1;
            if (!state_i.profile_error_q) begin
              if (response_status_i != 0) begin
                result_comb.status_q = memory_status_to_task(response_status_i);
                result_comb.fault_q = {27'd0,state_i.profile_group_addr_q+
                  ({16'd0,state_i.profile_rsp_q}<<3)};
                result_comb.profile_error_q = 1'b1;
              end else if (entry_invalid_i) begin
                result_comb.status_q = NPU_STATUS_BAD_DESC;
                result_comb.profile_error_q = 1'b1;
              end
            end

            /* A bad response may coincide with one final accepted request.
             * Stop issuing immediately after that edge and drain every already
             * accepted response before DONE, preserving the shared L1 stream. */
            if (state_i.profile_error_q || response_status_i != 0 ||
                entry_invalid_i) begin
              if (state_i.profile_rsp_q+1'b1 ==
                  state_i.profile_req_q+{4'd0,request_fire_i}) begin
                if (state_i.state_q == PROF_ENTRY) begin
                  if (state_i.pipe_direct_pending_q || state_i.pipe_direct_inflight_q) begin
                    result_comb.pipe_direct_pending_q = 1'b0;
                    result_comb.state_q = PIPE_ABORT;
                  end else result_comb.state_q = DONE;
                end
              end
            end else if (state_i.profile_rsp_q+5'd1 >= state_i.profile_beat_count_q) begin
              result_comb.profile_complete_q = 1'b1;
              if (state_i.state_q == PROF_ENTRY) begin
              result_comb.column_q = 0;
              result_comb.beat_q = 0;
              if(direct_sum_capable_i)begin
                result_comb.context_before_scratch_q=0;
                // 若预发射的 Direct 已完成，跳过 PIPE_WAIT 与 ACC_PREP 直接捕获结果并进入 ACC_PIPE。
                if (state_i.context_before_scratch_q && DIRECT_RESULT_BYPASS && state_i.pipe_direct_done_q) begin
                  result_comb.pipe_direct_done_q = 1'b0;
                  if (state_i.pipe_direct_status_q != NPU_STATUS_SUCCESS) begin
                    result_comb.status_q = state_i.pipe_direct_status_q;
                    result_comb.fault_q = state_i.pipe_direct_fault_q;
                    result_comb.state_q = DONE;
                  end else begin
                    result_comb.activation_sum_q = state_i.pipe_direct_activation_sum_q;
                    if (state_i.direct_group_q + 1'b1 < state_i.group_count_q) begin
                      result_comb.direct_group_q = state_i.direct_group_q + 1'b1;
                      result_comb.pipe_direct_pending_q = 1'b1;
                    end
                    result_comb.mem_write_q = 1'b0;
                    for (integer lane = 0; lane < 16; lane = lane + 1)
                      result_comb.partial_q[lane] =
                        $signed(state_i.pipe_direct_result_q[lane*32 +: 32]);
                    result_comb.profile_prefetch_q = 1'b0;
                    result_comb.profile_complete_q = 1'b0;
                    if (state_i.group_q + 1'b1 < state_i.group_count_q) begin
                      result_comb.profile_prefetch_q = 1'b1;
                      result_comb.profile_group_addr_q = state_i.profile_group_addr_q +
                          ({16'd0, state_i.profile_beat_count_q} << 3);
                      result_comb.profile_req_q = 0;
                      result_comb.profile_rsp_q = 0;
                      result_comb.profile_error_q = 1'b0;
                    end
                    result_comb.state_q = ACC_PIPE;
                  end
                end else begin
                  result_comb.state_q = state_i.context_before_scratch_q ? PIPE_WAIT : DIRECT_REQ;
                end
              end else if (state_i.activation_sum_cache_hit_q) begin
                result_comb.state_q = CACHE_SUM;
              end else begin
                result_comb.activation_sum_q = 0;
                result_comb.activation_req_q = 0;
                result_comb.activation_rsp_q = 0;
                result_comb.activation_error_q = 1'b0;
                result_comb.state_q = ACT_SUM;
              end
              end
            end
          end
      end
  end
endmodule
