// group/Direct GEMM、profile预取和宽整数部分和累加。仅产生组合更新，任务控制寄存器保持集中提交。
module npu_matrix_group_requant_accum_step #(parameter bit DIRECT_RESULT_BYPASS = 1'b0) (
  input npu_matrix_group_requant_control_pkg::group_requant_accum_step_req_t req_i,
  input npu_matrix_group_requant_control_pkg::group_requant_control_state_t base_i,
  output npu_matrix_group_requant_control_pkg::group_requant_accum_step_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_matrix_group_requant_control_pkg::*;
  always_comb begin
    rsp_o.accum_meta_error_q = base_i.accum_meta_error_q;
    rsp_o.accum_meta_req_q = base_i.accum_meta_req_q;
    rsp_o.accum_meta_rsp_q = base_i.accum_meta_rsp_q;
    rsp_o.activation_error_q = base_i.activation_error_q;
    rsp_o.activation_req_q = base_i.activation_req_q;
    rsp_o.activation_rsp_q = base_i.activation_rsp_q;
    rsp_o.activation_sum_cache_hit_q = base_i.activation_sum_cache_hit_q;
    rsp_o.activation_sum_cache_k_q = base_i.activation_sum_cache_k_q;
    rsp_o.activation_sum_cache_valid_q = base_i.activation_sum_cache_valid_q;
    rsp_o.activation_sum_q = base_i.activation_sum_q;
    rsp_o.align_overflow_q = base_i.align_overflow_q;
    rsp_o.aligned_magnitude_q = base_i.aligned_magnitude_q;
    rsp_o.batch_row_q = base_i.batch_row_q;
    rsp_o.beat_q = base_i.beat_q;
    rsp_o.column_q = base_i.column_q;
    rsp_o.common_shift_q = base_i.common_shift_q;
    rsp_o.context_before_scratch_q = base_i.context_before_scratch_q;
    rsp_o.direct_group_q = base_i.direct_group_q;
    rsp_o.fault_q = base_i.fault_q;
    rsp_o.group_q = base_i.group_q;
    rsp_o.mem_write_q = base_i.mem_write_q;
    rsp_o.partial_q = base_i.partial_q;
    rsp_o.pipe_direct_done_q = base_i.pipe_direct_done_q;
    rsp_o.pipe_direct_pending_q = base_i.pipe_direct_pending_q;
    rsp_o.profile_base_shift_q = base_i.profile_base_shift_q;
    rsp_o.profile_beat_count_q = base_i.profile_beat_count_q;
    rsp_o.profile_compact_q = base_i.profile_compact_q;
    rsp_o.profile_complete_q = base_i.profile_complete_q;
    rsp_o.profile_error_q = base_i.profile_error_q;
    rsp_o.profile_group_addr_q = base_i.profile_group_addr_q;
    rsp_o.profile_header_error_q = base_i.profile_header_error_q;
    rsp_o.profile_header_req_q = base_i.profile_header_req_q;
    rsp_o.profile_header_rsp_q = base_i.profile_header_rsp_q;
    rsp_o.profile_prefetch_q = base_i.profile_prefetch_q;
    rsp_o.profile_req_q = base_i.profile_req_q;
    rsp_o.profile_rsp_q = base_i.profile_rsp_q;
    rsp_o.progress_q = base_i.progress_q;
    rsp_o.reduce_tile_q = base_i.reduce_tile_q;
    rsp_o.scratch_error_q = base_i.scratch_error_q;
    rsp_o.scratch_req_q = base_i.scratch_req_q;
    rsp_o.scratch_rsp_q = base_i.scratch_rsp_q;
    rsp_o.state_error_q = base_i.state_error_q;
    rsp_o.state_q = base_i.state_q;
    rsp_o.state_req_q = base_i.state_req_q;
    rsp_o.state_rsp_q = base_i.state_rsp_q;
    rsp_o.status_q = base_i.status_q;
    rsp_o.tile_align_amount_q = base_i.tile_align_amount_q;
    rsp_o.tile_align_operand_q = base_i.tile_align_operand_q;
    rsp_o.tile_align_range_error_q = base_i.tile_align_range_error_q;
    rsp_o.tile_max_q = base_i.tile_max_q;
    rsp_o.tile_shift_q = base_i.tile_shift_q;
    rsp_o.wide_error_q = base_i.wide_error_q;
    rsp_o.wide_req_q = base_i.wide_req_q;
    rsp_o.wide_rsp_q = base_i.wide_rsp_q;
    case (req_i.state_q)
        ACC_CHECK: begin
          if (req_i.accum_count_q != req_i.tile_index ||
              req_i.desc_first != (req_i.tile_index == 0)) begin
            rsp_o.status_q = NPU_STATUS_BAD_DESC;
            rsp_o.state_q = DONE;
          end else begin
            rsp_o.activation_sum_cache_hit_q =
              !req_i.desc_first && req_i.activation_sum_cache_valid_q &&
              req_i.activation_sum_cache_k_q == req_i.desc_k;
            if (req_i.desc_first || req_i.activation_sum_cache_k_q != req_i.desc_k) begin
              rsp_o.activation_sum_cache_valid_q = 1'b0;
              rsp_o.activation_sum_cache_k_q = req_i.desc_k;
            end
            rsp_o.group_q = 0;
            rsp_o.column_q = 0;
            rsp_o.tile_shift_q = 0;
            rsp_o.profile_header_req_q = 0;
            rsp_o.profile_header_rsp_q = 0;
            rsp_o.profile_header_error_q = 1'b0;
            rsp_o.state_q = PROF_HEAD;
          end
        end
        PROF_HEAD: begin
          if (req_i.profile_header_req_fire)
            rsp_o.profile_header_req_q = req_i.profile_header_req_q+1'b1;
          if (req_i.profile_header_rsp_fire) begin
            rsp_o.profile_header_rsp_q = req_i.profile_header_rsp_q+1'b1;
            if (!req_i.profile_header_error_q) begin
              if (req_i.l1_rsp_status_i != 0) begin
                rsp_o.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
                rsp_o.fault_q = {28'd0,req_i.profile_addr_q+
                  ({16'd0,req_i.profile_header_rsp_q}<<3)};
                rsp_o.profile_header_error_q = 1'b1;
              end else if (req_i.profile_header_invalid) begin
                rsp_o.status_q = NPU_STATUS_BAD_DESC;
                rsp_o.profile_header_error_q = 1'b1;
              end else begin
                if (req_i.profile_header_rsp_q == 0)
                  rsp_o.profile_compact_q = req_i.l1_rsp_rdata_i[63:32] == 32'd3;
                if (req_i.profile_header_rsp_q == 2)
                  rsp_o.profile_base_shift_q = req_i.l1_rsp_rdata_i[39:32];
              end
            end
            if (req_i.profile_header_error_q || req_i.l1_rsp_status_i != 0 ||
                req_i.profile_header_invalid) begin
              if (req_i.profile_header_rsp_q+1'b1 ==
                  req_i.profile_header_req_q+{3'd0,req_i.profile_header_req_fire}) begin
                if (req_i.pipe_direct_pending_q || req_i.pipe_direct_inflight_q) begin
                  rsp_o.pipe_direct_pending_q = 1'b0;
                  rsp_o.state_q = PIPE_ABORT;
                end else rsp_o.state_q = DONE;
              end
            end else if (req_i.profile_header_rsp_q == 4'd7) begin
              rsp_o.profile_req_q = 0;
              rsp_o.profile_rsp_q = 0;
              rsp_o.profile_error_q = 1'b0;
              rsp_o.profile_beat_count_q = req_i.profile_compact_q
                ? ((req_i.profile_tile_cols_q+5'd1)>>1) : req_i.profile_tile_cols_q;
              rsp_o.profile_group_addr_q = req_i.profile_addr_q+20'd64;
              rsp_o.state_q = PROF_ENTRY;
            end
          end
        end
        PROF_ENTRY: begin end /* Shared stream capture runs above the FSM. */
        ACT_SUM: begin
          if (req_i.activation_req_fire)
            rsp_o.activation_req_q = req_i.activation_req_q+1'b1;
          if (req_i.activation_rsp_fire) begin
            rsp_o.activation_rsp_q = req_i.activation_rsp_q+1'b1;
            if (!req_i.activation_error_q && req_i.l1_rsp_status_i == 0)
              rsp_o.activation_sum_q = req_i.activation_sum_q+req_i.activation_beat_sum;
            if (req_i.l1_rsp_status_i != 0) begin
              rsp_o.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
              rsp_o.fault_q = {28'd0,req_i.activation_addr+
                          {7'd0,req_i.group_q,req_i.activation_rsp_q[3:0],3'b000}};
              rsp_o.activation_error_q = 1'b1;
            end
            if (req_i.activation_error_q || req_i.l1_rsp_status_i != 0) begin
              if (req_i.activation_rsp_q+1'b1 ==
                  req_i.activation_req_q+{4'd0,req_i.activation_req_fire}) begin
                if (req_i.pipe_direct_pending_q || req_i.pipe_direct_inflight_q) begin
                  rsp_o.pipe_direct_pending_q = 1'b0;
                  rsp_o.state_q = PIPE_ABORT;
                end else rsp_o.state_q = DONE;
              end
            end else if (req_i.activation_rsp_q == 5'd15) begin
              if (req_i.context_before_scratch_q) begin
                rsp_o.context_before_scratch_q = 1'b0;
                rsp_o.state_q = PIPE_WAIT;
              end else rsp_o.state_q = DIRECT_REQ;
            end
          end
        end
        CACHE_SUM: begin
          rsp_o.activation_sum_q = req_i.activation_sum_cache_rdata;
          if (req_i.context_before_scratch_q) begin
            rsp_o.context_before_scratch_q = 1'b0;
            rsp_o.state_q = PIPE_WAIT;
          end else rsp_o.state_q = DIRECT_REQ;
        end
        DIRECT_REQ: if (req_i.direct_task_ready_i) rsp_o.state_q = DIRECT_WAIT;
        DIRECT_WAIT: if (req_i.direct_done_valid_i) begin
          if (req_i.direct_done_status_i != NPU_STATUS_SUCCESS) begin
            rsp_o.status_q = req_i.direct_done_status_i;
            rsp_o.fault_q = req_i.direct_done_fault_addr_i;
            rsp_o.state_q = DONE;
          end else begin
            if(req_i.direct_activation_sum_valid_i)rsp_o.activation_sum_q=req_i.direct_activation_sum_i;
            if ((DIRECT_RESULT_BYPASS || req_i.double_scratch) &&
                req_i.group_q+1'b1 < req_i.group_count_q) begin
              rsp_o.direct_group_q = req_i.group_q+1'b1;
              rsp_o.pipe_direct_pending_q = 1'b1;
            end
            rsp_o.reduce_tile_q = 0;
            rsp_o.mem_write_q = 0;
            if (DIRECT_RESULT_BYPASS) begin
              /* The Direct result is already registered and narrowed at the
               * array boundary.  Capture it before launching the next group,
               * removing eight scratch reads and their L1 arbitration from
               * every 128-element W4A8 group. */
              for (integer lane=0; lane<16; lane=lane+1)
                rsp_o.partial_q[lane] =
                  $signed(req_i.direct_result_i[lane*32 +: 32]);
              rsp_o.column_q = 0;
              rsp_o.state_q = ACC_PREP;
            end else begin
              /* Compatibility path for integrations that exchange partials
               * through ordinary L1 scratch memory. */
              rsp_o.scratch_req_q = 0;
              rsp_o.scratch_rsp_q = 0;
              rsp_o.scratch_error_q = 1'b0;
              rsp_o.state_q = SCRATCH;
            end
          end
        end
        SCRATCH: begin
          if (req_i.scratch_req_fire)
            rsp_o.scratch_req_q = req_i.scratch_req_q+1'b1;
          if (req_i.scratch_rsp_fire) begin
            rsp_o.scratch_rsp_q = req_i.scratch_rsp_q+1'b1;
            if (!req_i.scratch_error_q && req_i.l1_rsp_status_i == 0) begin
              rsp_o.partial_q[{req_i.scratch_rsp_q[2:0],1'b0}] =
                $signed(req_i.l1_rsp_rdata_i[31:0]);
              rsp_o.partial_q[{req_i.scratch_rsp_q[2:0],1'b0}+1'b1] =
                $signed(req_i.l1_rsp_rdata_i[63:32]);
            end
            if (req_i.l1_rsp_status_i != 0) begin
              rsp_o.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
              rsp_o.fault_q = {28'd0,req_i.output_addr+
                (req_i.double_scratch ? ({19'd0,req_i.group_q[0]}<<6) : 20'd0)+
                ({16'd0,req_i.scratch_rsp_q}<<3)};
              rsp_o.scratch_error_q = 1'b1;
            end
            if (req_i.scratch_error_q || req_i.l1_rsp_status_i != 0) begin
              if (req_i.scratch_rsp_q+1'b1 ==
                  req_i.scratch_req_q+{3'd0,req_i.scratch_req_fire}) begin
                if (req_i.pipe_direct_pending_q || req_i.pipe_direct_inflight_q) begin
                  rsp_o.pipe_direct_pending_q = 1'b0;
                  rsp_o.state_q = PIPE_ABORT;
                end else rsp_o.state_q = DONE;
              end
            end else if (req_i.scratch_rsp_q == 4'd7) begin
              rsp_o.column_q = 0;
              if (!req_i.double_scratch && req_i.group_q+1'b1 < req_i.group_count_q) begin
                rsp_o.direct_group_q = req_i.group_q+1'b1;
                rsp_o.pipe_direct_pending_q = 1'b1;
              end
              rsp_o.state_q = ACC_PREP;
            end
          end
        end
        ACC_PREP: begin
          rsp_o.profile_prefetch_q = 1'b0;
          rsp_o.profile_complete_q = 1'b0;
          rsp_o.state_q = ACC_PIPE;
        end
        ACC_PIPE: begin
          /* Every old-group operand and metadata is captured after the last
           * multiply issue. Refill the same profile registers while those
           * accepted products retire; no second register bank is required. */
          if (req_i.acc_released && !req_i.profile_prefetch_q &&
              req_i.group_q+1'b1 < req_i.group_count_q) begin
            rsp_o.profile_prefetch_q = 1'b1;
            rsp_o.profile_group_addr_q = req_i.profile_group_addr_q+
                ({15'd0,req_i.profile_beat_count_q}<<3);
            rsp_o.profile_req_q = 0;
            rsp_o.profile_rsp_q = 0;
            rsp_o.profile_error_q = 1'b0;
          end
          // 每路提交不同列；同拍多路的 tile shift 必须取最大值。
          for (integer lane=0;lane<ACCUM_LANES;lane++) begin
            if (req_i.acc_commit_valid[lane]) begin
              rsp_o.common_shift_q[req_i.acc_commit_column[lane]] = req_i.acc_commit_shift[lane];
              if (req_i.acc_commit_shift[lane] > rsp_o.tile_shift_q)
                rsp_o.tile_shift_q = req_i.acc_commit_shift[lane];
            end
          end
          if (req_i.acc_done) begin
            if (req_i.acc_error || req_i.profile_error_q ||
                (req_i.profile_rsp_fire && (req_i.l1_rsp_status_i != 0 || req_i.profile_entry_invalid))) begin
              if (req_i.acc_error && !req_i.profile_error_q) rsp_o.status_q = NPU_STATUS_NUMERIC_EXCEPTION;
              rsp_o.profile_error_q = 1'b1;
              /* Both accepted streams must be drained on failure. The profile
               * FSM already drains outstanding L1 responses before Direct. */
              if (req_i.profile_prefetch_q &&
                  req_i.profile_rsp_q+{4'd0,req_i.profile_rsp_fire} !=
                  req_i.profile_req_q+{4'd0,req_i.profile_req_fire}) rsp_o.state_q = PROF_ENTRY;
              else if (req_i.pipe_direct_pending_q || req_i.pipe_direct_inflight_q) begin
                rsp_o.pipe_direct_pending_q = 1'b0;
                rsp_o.state_q = PIPE_ABORT;
              end else rsp_o.state_q = DONE;
            end else begin
              if (req_i.group_q+1'b1 >= req_i.group_count_q) begin
                if (!req_i.activation_sum_cache_hit_q)
                  rsp_o.activation_sum_cache_valid_q = 1'b1;
                rsp_o.column_q = 0;
                rsp_o.tile_max_q = 0;
                rsp_o.state_q = TILE_MAX_SHIFT_PREP;
              end else begin
                rsp_o.group_q = req_i.group_q+1'b1;
                rsp_o.column_q = 0;
                rsp_o.context_before_scratch_q = 1'b1;
                if (!req_i.profile_prefetch_q) begin
                  rsp_o.profile_group_addr_q = req_i.profile_group_addr_q+
                      ({15'd0,req_i.profile_beat_count_q}<<3);
                  rsp_o.profile_req_q = 0;
                  rsp_o.profile_rsp_q = 0;
                  rsp_o.profile_error_q = 1'b0;
                  rsp_o.state_q = PROF_ENTRY;
                end else if (req_i.profile_complete_q ||
                    (req_i.profile_rsp_fire && req_i.profile_rsp_q+5'd1 >= req_i.profile_beat_count_q)) begin
                  rsp_o.beat_q = 0;
                  if(req_i.direct_activation_sum_capable_i)begin
                    rsp_o.context_before_scratch_q=0;rsp_o.state_q=PIPE_WAIT;
                  end else if (req_i.activation_sum_cache_hit_q) rsp_o.state_q = CACHE_SUM;
                  else begin
                    rsp_o.activation_sum_q = 0;
                    rsp_o.activation_req_q = 0;
                    rsp_o.activation_rsp_q = 0;
                    rsp_o.activation_error_q = 1'b0;
                    rsp_o.state_q = ACT_SUM;
                  end
                end else rsp_o.state_q = PROF_ENTRY;
              end
            end
          end
        end
        PIPE_WAIT: begin
          if (req_i.pipe_direct_done_q) begin
            if (req_i.pipe_direct_status_q != NPU_STATUS_SUCCESS) begin
              rsp_o.status_q = req_i.pipe_direct_status_q;
              rsp_o.fault_q = req_i.pipe_direct_fault_q;
              rsp_o.pipe_direct_done_q = 1'b0;
              rsp_o.state_q = DONE;
            end else begin
              if(req_i.direct_activation_sum_capable_i)
                rsp_o.activation_sum_q=req_i.pipe_direct_activation_sum_q;
              if ((DIRECT_RESULT_BYPASS || req_i.double_scratch) &&
                  req_i.direct_group_q+1'b1 < req_i.group_count_q) begin
                rsp_o.direct_group_q = req_i.direct_group_q+1'b1;
                rsp_o.pipe_direct_pending_q = 1'b1;
              end
              rsp_o.mem_write_q = 0;
              rsp_o.pipe_direct_done_q = 1'b0;
              if (DIRECT_RESULT_BYPASS) begin
                for (integer lane=0; lane<16; lane=lane+1)
                  rsp_o.partial_q[lane] =
                    $signed(req_i.pipe_direct_result_q[lane*32 +: 32]);
                rsp_o.column_q = 0;
                rsp_o.state_q = ACC_PREP;
              end else begin
                rsp_o.scratch_req_q = 0;
                rsp_o.scratch_rsp_q = 0;
                rsp_o.scratch_error_q = 1'b0;
                rsp_o.state_q = SCRATCH;
              end
            end
          end
        end
        /* Once a child task has been accepted it must be retired even when
         * concurrent context/scale work fails.  The original failure remains
         * authoritative; the child completion is drained only to restore the
         * shared Direct/L1 boundary before publishing DONE. */
        PIPE_ABORT: begin
          rsp_o.pipe_direct_pending_q = 1'b0;
          if (!req_i.pipe_direct_inflight_q) begin
            rsp_o.pipe_direct_done_q = 1'b0;
            rsp_o.state_q = DONE;
          end
        end
        TILE_MAX_SHIFT_PREP: begin
          for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
            if ({27'd0,req_i.column_q} + 32'(lane) < req_i.desc_tile_cols) begin
              rsp_o.tile_align_operand_q[lane] = req_i.scale_align_rsp.input_magnitude;
              if (req_i.tile_shift_q > req_i.common_shift_q[req_i.column_q+4'(lane)] &&
                  req_i.tile_shift_q-req_i.common_shift_q[req_i.column_q+4'(lane)] > 8'd15) begin
                rsp_o.tile_align_amount_q[lane] = 0;
                rsp_o.tile_align_range_error_q[lane] = 1'b1;
              end else begin
                rsp_o.tile_align_amount_q[lane] = req_i.tile_shift_q >
                  req_i.common_shift_q[req_i.column_q+4'(lane)]
                  ? 4'(req_i.tile_shift_q-req_i.common_shift_q[req_i.column_q+4'(lane)])
                  : 4'd0;
                rsp_o.tile_align_range_error_q[lane] = 1'b0;
              end
            end else begin
              rsp_o.tile_align_operand_q[lane] = 0;
              rsp_o.tile_align_amount_q[lane] = 0;
              rsp_o.tile_align_range_error_q[lane] = 1'b0;
            end
          rsp_o.state_q = TILE_MAX_PREP;
        end
        TILE_MAX_PREP: begin
          for (integer lane=0; lane<SCALE_LANES; lane=lane+1)
            if ({27'd0,req_i.column_q} + 32'(lane) < req_i.desc_tile_cols) begin
              rsp_o.aligned_magnitude_q[lane] = req_i.scale_align_rsp.tile_magnitude;
              rsp_o.align_overflow_q[lane] = req_i.scale_align_rsp.tile_overflow;
            end else begin
              rsp_o.aligned_magnitude_q[lane] = 0;
              rsp_o.align_overflow_q[lane] = 0;
            end
          /* The shared scale path has one lane. Keep the alignment register
           * boundary, then update the tile maximum directly; no lane tree or
           * additional batch registers are needed. */
          rsp_o.state_q = TILE_MAX_COMMIT;
        end
        TILE_MAX_COMMIT: begin
          if (|req_i.align_overflow_q) begin
            rsp_o.status_q = NPU_STATUS_NUMERIC_EXCEPTION; rsp_o.state_q = DONE;
          end else begin
            if (req_i.aligned_magnitude_q[0] > req_i.tile_max_q)
              rsp_o.tile_max_q = req_i.aligned_magnitude_q[0];
            if ({27'd0,req_i.column_q} + {27'd0,SCALE_LANE_COUNT} >= req_i.desc_tile_cols) begin
              rsp_o.column_q = 0;
              rsp_o.mem_write_q = 1;
              rsp_o.wide_req_q = 0;
              rsp_o.wide_rsp_q = 0;
              rsp_o.wide_error_q = 1'b0;
              rsp_o.state_q = WIDE_LO;
            end else begin
              rsp_o.column_q = req_i.column_q+SCALE_LANE_COUNT;
              rsp_o.state_q = TILE_MAX_SHIFT_PREP;
            end
          end
        end
        WIDE_LO: begin
          if (req_i.wide_req_fire)
            rsp_o.wide_req_q = req_i.wide_req_q+1'b1;
          if (req_i.wide_rsp_fire) begin
            rsp_o.wide_rsp_q = req_i.wide_rsp_q+1'b1;
            if (req_i.l1_rsp_status_i != 0) begin
              rsp_o.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
              rsp_o.fault_q = {28'd0,req_i.wide_addr+({14'd0,req_i.wide_rsp_q}<<3)};
              rsp_o.wide_error_q = 1'b1;
            end
            if (req_i.wide_error_q || req_i.l1_rsp_status_i != 0) begin
              if (req_i.wide_rsp_q+1'b1 ==
                  req_i.wide_req_q+{5'd0,req_i.wide_req_fire}) begin
                if (req_i.pipe_direct_pending_q || req_i.pipe_direct_inflight_q) begin
                  rsp_o.pipe_direct_pending_q = 1'b0;
                  rsp_o.state_q = PIPE_ABORT;
                end else rsp_o.state_q = DONE;
              end
            end else if (req_i.wide_rsp_q+1'b1 >= req_i.wide_beat_count) begin
              rsp_o.column_q = 0;
              rsp_o.accum_meta_req_q = 0;
              rsp_o.accum_meta_rsp_q = 0;
              rsp_o.accum_meta_error_q = 1'b0;
              rsp_o.state_q = SHIFT_WR;
            end
          end
        end
        SHIFT_WR: begin
          /* Publish the one/two packed shifts, four summary beats and the
           * updated tile count through one ordered request/response stream.
           * Keeping independent counters lets L1 accept the next beat while
           * the previous response is returning. */
          if (req_i.accum_meta_req_fire)
            rsp_o.accum_meta_req_q = req_i.accum_meta_req_q+1'b1;
          if (req_i.accum_meta_rsp_fire) begin
            rsp_o.accum_meta_rsp_q = req_i.accum_meta_rsp_q+1'b1;
            if (req_i.l1_rsp_status_i != 0) begin
              rsp_o.status_q = memory_status_to_task(req_i.l1_rsp_status_i);
              rsp_o.fault_q = {28'd0,req_i.accum_meta_rsp_addr};
              rsp_o.accum_meta_error_q = 1'b1;
            end
            if (req_i.accum_meta_error_q || req_i.l1_rsp_status_i != 0) begin
              if (req_i.accum_meta_rsp_q+1'b1 ==
                  req_i.accum_meta_req_q+{3'd0,req_i.accum_meta_req_fire}) begin
                if (req_i.pipe_direct_pending_q || req_i.pipe_direct_inflight_q) begin
                  rsp_o.pipe_direct_pending_q = 1'b0;
                  rsp_o.state_q = PIPE_ABORT;
                end else rsp_o.state_q = DONE;
              end
            end else if (req_i.accum_meta_rsp_q+1'b1 >= req_i.accum_meta_beat_count)
              rsp_o.state_q = ACC_FINISH;
          end
        end
        ACC_FINISH: begin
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

      default: begin end
    endcase
  end
endmodule
