// GROUP_REQUANT 架构状态统一提交。复位值沿用原控制器，状态数组不引入额外端口。
module npu_matrix_group_requant_control_registers (
  input logic clk_i, input logic reset_n,
  input npu_matrix_group_requant_control_pkg::group_requant_control_state_t next_i,
  output npu_matrix_group_requant_control_pkg::group_requant_control_state_t state_o
);
  import npu_engine_pkg::*;
  import npu_matrix_group_requant_control_pkg::*;
  group_requant_control_state_t control_q;
  assign state_o = control_q;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      control_q.state_q <= IDLE;
      control_q.profile_prefetch_q <= 1'b0;
      control_q.profile_complete_q <= 1'b0;
      control_q.red_alignment_pending_q <= 1'b0;
      control_q.red_align_existing_q <= 1'b0;
      control_q.mem_resume_q <= IDLE;
      control_q.desc_valid_q <= 1'b0;
      control_q.mem_write_q <= 1'b0;
      control_q.mem_addr_q <= '0;
      control_q.mem_wdata_q <= '0;
      control_q.mem_wstrb_q <= '0;
      control_q.mem_rdata_q <= '0;
      control_q.status_q <= NPU_STATUS_SUCCESS;
      control_q.fault_q <= '0;
      control_q.progress_q <= '0;
      control_q.state_flags_q <= '0;
      control_q.state_total_q <= '0;
      control_q.accum_count_q <= '0;
      control_q.reduce_count_q <= '0;
      control_q.final_count_q <= '0;
      control_q.output_scale_bits_q <= '0;
      control_q.shift_second_q <= 1'b0;
      control_q.control_beat_q <= '0;
      control_q.activation_multiplier_q <= '0;
      control_q.activation_shift_q <= '0;
      control_q.row_shift_q <= '0;
      control_q.output_shift_q <= '0;
      control_q.group_count_q <= '0;
      control_q.group_q <= '0;
      control_q.direct_group_q <= '0;
      control_q.pipe_direct_pending_q <= 1'b0;
      control_q.pipe_direct_inflight_q <= 1'b0;
      control_q.pipe_direct_done_q <= 1'b0;
      control_q.pipe_direct_status_q <= NPU_STATUS_SUCCESS;
      control_q.pipe_direct_fault_q <= '0;
      control_q.pipe_direct_result_q <= '0;
      control_q.pipe_direct_activation_sum_q <= '0;
      control_q.context_before_scratch_q <= 1'b0;
      control_q.column_q <= '0;
      control_q.profile_req_q <= '0;
      control_q.profile_rsp_q <= '0;
      control_q.profile_error_q <= 1'b0;
      control_q.profile_header_req_q <= '0;
      control_q.profile_header_rsp_q <= '0;
      control_q.profile_header_error_q <= 1'b0;
      control_q.state_req_q <= '0;
      control_q.state_rsp_q <= '0;
      control_q.state_error_q <= 1'b0;
      control_q.activation_req_q <= '0;
      control_q.activation_rsp_q <= '0;
      control_q.activation_error_q <= 1'b0;
      control_q.scratch_req_q <= '0;
      control_q.scratch_rsp_q <= '0;
      control_q.scratch_error_q <= 1'b0;
      control_q.wide_req_q <= '0;
      control_q.wide_rsp_q <= '0;
      control_q.wide_error_q <= 1'b0;
      control_q.final_wide_req_q <= '0;
      control_q.final_wide_rsp_q <= '0;
      control_q.final_wide_error_q <= 1'b0;
      control_q.accum_meta_req_q <= '0;
      control_q.accum_meta_rsp_q <= '0;
      control_q.accum_meta_error_q <= 1'b0;
      control_q.profile_compact_q <= 1'b0;
      control_q.profile_base_shift_q <= '0;
      control_q.profile_bytes_q <= '0;
      control_q.profile_entry_count_q <= '0;
      control_q.required_profile_bytes_compact_q <= 14'd64;
      control_q.required_profile_bytes_legacy_q <= 14'd64;
      control_q.profile_tile_cols_q <= '0;
      control_q.profile_beat_count_q <= '0;
      control_q.profile_addr_q <= '0;
      control_q.profile_group_addr_q <= '0;
      control_q.beat_q <= '0;
      control_q.reduce_tile_q <= '0;
      control_q.activation_sum_q <= '0;
      control_q.activation_sum_cache_k_q <= '0;
      control_q.activation_sum_cache_valid_q <= 1'b0;
      control_q.activation_sum_cache_hit_q <= 1'b0;
      control_q.tile_shift_q <= '0;
      control_q.summary_shift_q <= '0;
      control_q.global_shift_q <= '0;
      control_q.tile_max_q <= '0;
      control_q.summary_value_q <= '0;
      control_q.global_max_q <= '0;
      control_q.scaled_max_q <= '0;
      control_q.scale_threshold_q <= '0;
      for (integer lane=0; lane<16; lane=lane+1) begin
        control_q.partial_q[lane] <= '0;
        control_q.common_shift_q[lane] <= '0;
        control_q.output_code_q[lane] <= '0;
      end
      control_q.align_overflow_q <= '0;
      control_q.final_align_overflow_q <= '0;
      control_q.tile_align_range_error_q <= '0;
      for (integer lane=0; lane<SCALE_LANES; lane=lane+1) begin
        control_q.aligned_magnitude_q[lane] <= '0;
        control_q.tile_align_operand_q[lane] <= '0;
        control_q.tile_align_amount_q[lane] <= '0;
        control_q.final_aligned_q[lane] <= '0;
      end
    end else control_q <= next_i;
  end
endmodule
