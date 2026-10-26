// 仿真专用：按互斥控制状态统计 Online PV 周期，另列并行预取与向量操作。
// 状态驻留包含握手等待，不能把这些计数当作物理 FMA 的有效发射率。
module npu_complex_online_pipeline_monitor #(
  parameter int LANES=4,
  parameter int BANK_BITS=$clog2(LANES),
  parameter int GROUPS=64/LANES
) (
  input wire clk_i, reset_n, task_start, done_valid_o, done_ready_i,
  input wire [4:0] state_q,
  input wire [7:0] length_i, valid_length_q,
  input wire [1:0] mode_q,
  input wire [7:0] done_status_o,
  input wire [3:0] math_context_q,
  input wire value_prefetch_q,
  input wire [4:0] vector_pending_q,
  input wire math_inflight_q,
  input wire sum_req,sum_rsp_ready,vec_retire_fire,old_rescale_q,
  input wire vector_operands_valid_q,value_store_ready,value_stream_beat,value_stream_owner,
  input wire [GROUPS-1:0] numerator_pending_q,
  input wire [5:0] vector_base_q,
  input wire vec_fma_issue, vec_fma_all_ready,
  input wire math_req_valid_o, math_req_ready_i,
  input wire l1_req_valid_o, l1_req_ready_i, l1_req_write_o
);
  integer state_cycles [0:20];
  integer math_wait_cycles [0:9];
  integer total, vector_elements, math_requests, reads, writes, prefetch_cycles;
  integer vector_pending_cycles,math_vector_overlap,value_vector_overlap;
  integer sum_background_requests,sum_background_wait,value_guard_stalls,value_beats;
  integer operand_wait,numerator_wait,pv_first_issue,pv_last_retire,pv_elements;
  logic active;
  always @(posedge clk_i) begin
    if (!reset_n || task_start) begin
      for (integer s=0; s<21; s++) state_cycles[s]=0;
      for (integer s=0; s<10; s++) math_wait_cycles[s]=0;
      total=0; vector_elements=0; math_requests=0;
      reads=0; writes=0; prefetch_cycles=0;
      vector_pending_cycles=0;math_vector_overlap=0;value_vector_overlap=0;
      sum_background_requests=0;sum_background_wait=0;value_guard_stalls=0;value_beats=0;
      operand_wait=0;numerator_wait=0;pv_first_issue=-1;pv_last_retire=-1;pv_elements=0;
      active=reset_n && task_start;
    end else if (active) begin
      if (state_q>=21) $fatal(1,"Online PV monitor state definition is stale");
      state_cycles[state_q]++;
      if (state_q==4) begin
        if (math_context_q>=10) $fatal(1,"Online PV math context definition is stale");
        math_wait_cycles[math_context_q]++;
      end
      total++;
      if (vec_fma_issue && vec_fma_all_ready) vector_elements+=LANES;
      if(vec_fma_issue && vec_fma_all_ready && !old_rescale_q)begin
        if(pv_first_issue<0)pv_first_issue=total;
        pv_elements+=LANES;
      end
      if(vec_retire_fire && !old_rescale_q)pv_last_retire=total;
      if(sum_req && math_req_ready_i)sum_background_requests++;
      if(sum_rsp_ready)sum_background_wait++;
      if(value_stream_owner && value_stream_beat)begin
        if(value_store_ready)value_beats++;else value_guard_stalls++;
      end
      if(state_q==8 && !vector_operands_valid_q)operand_wait++;
      if((state_q==7 || (state_q==8 && !vector_operands_valid_q)) &&
          numerator_pending_q[vector_base_q[5:BANK_BITS]])numerator_wait++;
      if (math_req_valid_o && math_req_ready_i) math_requests++;
      if (l1_req_valid_o && l1_req_ready_i) begin
        if (l1_req_write_o) writes++; else reads++;
      end
      if (value_prefetch_q) prefetch_cycles++;
      if(vector_pending_q!=0)begin
        vector_pending_cycles++;
        if(math_inflight_q)math_vector_overlap++;
        if(value_prefetch_q)value_vector_overlap++;
      end
      if (done_valid_o && done_ready_i) begin
        // 独立数学工作量检查，避免8-lane仍按4元素计数而低报利用率。
        // FINAL只归一化64项分子，不是另一轮score×value更新。
        if(done_status_o==0 && mode_q!=2 && pv_elements!=64*int'(valid_length_q))
          $fatal(1,"PV useful work mismatch lanes=%0d got=%0d expected=%0d",
            LANES,pv_elements,64*int'(valid_length_q));
        $display("ONLINE_PV_STATE_PROFILE mode=%0d length=%0d valid_length=%0d total=%0d read_req=%0d read_rsp=%0d math_req=%0d math_rsp=%0d write_req=%0d write_rsp=%0d vector_prime=%0d vector_issue=%0d vector_wait=%0d output_prime=%0d output_start=%0d max_drain=%0d merge_max=%0d done=%0d value_commit=%0d value_wait=%0d math_drain=%0d weight_prime=%0d weight_stream=%0d weight_use=%0d vector_elements=%0d math_requests=%0d l1_reads=%0d l1_writes=%0d concurrent_prefetch_cycles=%0d",
          mode_q,length_i,valid_length_q,total,
          state_cycles[1],state_cycles[2],state_cycles[3],state_cycles[4],
          state_cycles[5],state_cycles[6],state_cycles[7],state_cycles[8],
          state_cycles[9],state_cycles[10],state_cycles[11],state_cycles[12],
          state_cycles[13],state_cycles[14],state_cycles[15],state_cycles[16],
          state_cycles[17],state_cycles[18],state_cycles[19],state_cycles[20],vector_elements,math_requests,reads,writes,prefetch_cycles);
        $display("ONLINE_PV_MATH_PROFILE mode=%0d valid_length=%0d exp_wait=%0d sub_wait=%0d sum_add_wait=%0d sum_scale_wait=%0d reciprocal_wait=%0d unclassified_wait=%0d",
          mode_q,valid_length_q,
          math_wait_cycles[2]+math_wait_cycles[4]+math_wait_cycles[7],
          math_wait_cycles[1]+math_wait_cycles[3]+math_wait_cycles[6],
          math_wait_cycles[8],math_wait_cycles[5],math_wait_cycles[9],
          math_wait_cycles[0]);
        $display("ONLINE_PV_OVERLAP_PROFILE mode=%0d valid_length=%0d vector_pending_cycles=%0d math_vector_overlap=%0d value_vector_overlap=%0d",
          mode_q,valid_length_q,vector_pending_cycles,math_vector_overlap,value_vector_overlap);
        $display("ONLINE_PV_ROW_PIPELINE_PROFILE mode=%0d valid_length=%0d sum_background_requests=%0d sum_background_wait=%0d value_beats=%0d value_guard_stalls=%0d operand_wait=%0d numerator_wait=%0d pv_elements=%0d pv_window_cycles=%0d",
          mode_q,valid_length_q,sum_background_requests,sum_background_wait,value_beats,
          value_guard_stalls,operand_wait,numerator_wait,pv_elements,
          pv_first_issue<0 ? 0 : pv_last_retire-pv_first_issue+1);
        $display("ONLINE_PV_USEFUL_PROFILE lanes=%0d mode=%0d valid_length=%0d elements=%0d window_cycles=%0d window_util_percent=%0.6f",
          LANES,mode_q,valid_length_q,pv_elements,
          pv_first_issue<0 ? 0 : pv_last_retire-pv_first_issue+1,
          pv_first_issue<0 ? 0.0 : 100.0*pv_elements/(LANES*(pv_last_retire-pv_first_issue+1)));
        active=0;
      end
    end
  end
endmodule

bind npu_complex_online_softmax_pv npu_complex_online_pipeline_monitor #(.LANES(LANES)) u_online_pipeline_monitor(.*);
