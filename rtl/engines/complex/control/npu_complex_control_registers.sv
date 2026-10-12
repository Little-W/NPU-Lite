// 标量 Complex 控制寄存器组。复位控制与数据载荷独立存储，输出统一状态快照。
module npu_complex_control_registers (
  input logic clk_i,
  input logic reset_n,
  input npu_complex_control_step_pkg::complex_control_registers_t next_i,
  output npu_complex_control_step_pkg::complex_control_registers_t state_o
);
  import npu_engine_pkg::*;
  import npu_complex_controller_pkg::*;
  import npu_complex_control_step_pkg::*;
  complex_control_reset_registers_t reset_state_q;
  complex_control_payload_registers_t payload_state_q;
  complex_control_write_phase_t write_phase;
  // 只由已注册状态驱动 CE；没有新增状态或流水拍。
  always_comb begin
    write_phase = '0;
    case (reset_state_q.state_q)
      ST_IDLE, ST_CHECK, ST_CHECK_FUNCTION, ST_CHECK_MISC, ST_CHECK_ADDR, ST_CHECK_MODE, ST_CHECK_SLICE, ST_QPARAM_REQ, ST_QPARAM_RSP, ST_QPARAM_CHECK, ST_QPARAM_CHECK_ACT, ST_QPARAM_ACT_CACHE, ST_QACT_LUT_PRELOAD, ST_QPARAM_CHECK_ADD, ST_QPARAM_CHECK_NORM, ST_ROW_INIT: write_phase.admission = 1'b1;
      ST_VLEN_CHECK, ST_VLEN_REQ, ST_VLEN_RSP, ST_ELEMENT_BEGIN, ST_ADDR_PREP, ST_MASK_REQ, ST_MASK_RSP, ST_SRC0_REQ, ST_SRC0_RSP, ST_SRC1_REQ, ST_SRC1_RSP, ST_SRC2_REQ, ST_SRC2_RSP, ST_ROPE_CAPTURE, ST_ROPE_ENQUEUE, ST_ROPE_RESULT: write_phase.load = 1'b1;
      ST_COMPUTE, ST_STAT_FINISH, ST_QPREP, ST_QMULT, ST_QHIGH_INCREMENT, ST_QROUND, ST_QCLAMP, ST_STAT_SQUARE, ST_STAT_ACCUM: write_phase.compute = 1'b1;
      ST_MATH_REQ, ST_MATH_RSP, ST_F2I_WAIT, ST_QACT_LUT_STORE: write_phase.math = 1'b1;
      ST_ADVANCE, ST_WRITE_REQ, ST_WRITE_RSP, ST_DONE: write_phase.retire = 1'b1;
      default: write_phase = '0;
    endcase
  end

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      reset_state_q.state_q <= ST_IDLE;
      reset_state_q.phase_q <= PH_ELEMENT;
      reset_state_q.status_q <= NPU_STATUS_SUCCESS;
      reset_state_q.fault_addr_q <= 48'd0;
      reset_state_q.progress_q <= '0;
      reset_state_q.qparam_index_q <= 4'd0;
      reset_state_q.qparam_addr_q <= 21'd0;
      reset_state_q.qfp32_recip_scale_q <= 32'h3f80_0000;
      reset_state_q.qact_lut_build_active_q <= 1'b0;
      reset_state_q.qact_lut_build_index_q <= 8'd0;
      reset_state_q.qact_lut_preload_word_q <= 6'd0;
      reset_state_q.qact_lut_preload_outstanding_q <= 1'b0;
      reset_state_q.qact_lut_cache_valid_q <= 1'b0;
      reset_state_q.qact_lut_cache_params_addr_q <= 20'd0;
      for (int index = 0; index < 7; index++)
        reset_state_q.qact_lut_cache_key_q[index] <= 32'd0;
      reset_state_q.causal_query_position_q <= 32'd0;
      reset_state_q.src0_row_addr_q <= 21'd0;
      reset_state_q.src1_row_addr_q <= 21'd0;
      reset_state_q.src2_row_addr_q <= 21'd0;
      reset_state_q.dst_row_addr_q <= 21'd0;
      reset_state_q.mask_row_addr_q <= 21'd0;
      reset_state_q.valid_length_row_addr_q <= 21'd0;
      reset_state_q.src0_addr_q <= 21'd0;
      reset_state_q.src1_addr_q <= 21'd0;
      reset_state_q.src2_addr_q <= 21'd0;
      reset_state_q.current_dst_addr_q <= 21'd0;
      reset_state_q.mask_addr_q <= 21'd0;
      reset_state_q.current_valid_length_addr_q <= 21'd0;
      reset_state_q.derived_mask_valid_q <= 1'b0;
      reset_state_q.slice_active_q <= 1'b0;
      reset_state_q.slice_opcode_q <= 8'd0;
      reset_state_q.slice_function_q <= 32'd0;
      reset_state_q.slice_dtype_tuple_q <= 8'd0;
      reset_state_q.slice_argmax_fp32_q <= 1'b0;
      reset_state_q.slice_argmax_tiled_c_q <= 1'b0;
      reset_state_q.slice_qparams_addr_q <= 20'd0;
      reset_state_q.slice_phase_q <= SLICE_PHASE_REDUCE0;
      reset_state_q.slice_total_count_q <= 32'd0;
      reset_state_q.slice_phase_count_q <= 32'd0;
      reset_state_q.slice_output_count_q <= 32'd0;
      reset_state_q.norm_source_cache_valid_q <= 1'b0;
      reset_state_q.rope_read_step_q <= 2'd0;
      reset_state_q.rope_write_second_q <= 1'b0;
      reset_state_q.rope_loading_done_q <= 1'b0;
      reset_state_q.rope_enqueue_pending_q <= 1'b0;
      reset_state_q.rope_submitted_q <= 32'd0;
      reset_state_q.rope_completed_q <= 32'd0;
      reset_state_q.int4_low_result_q <= 4'd0;
    end else begin
      reset_state_q.state_q <= next_i.state_q;
      reset_state_q.status_q <= next_i.status_q;
      reset_state_q.fault_addr_q <= next_i.fault_addr_q;
      if (write_phase.admission || write_phase.load || write_phase.retire) reset_state_q.src0_row_addr_q <= next_i.src0_row_addr_q;
      if (write_phase.admission || write_phase.load || write_phase.retire) reset_state_q.src1_row_addr_q <= next_i.src1_row_addr_q;
      if (write_phase.admission || write_phase.retire) reset_state_q.src2_row_addr_q <= next_i.src2_row_addr_q;
      if (write_phase.admission || write_phase.load || write_phase.retire) reset_state_q.dst_row_addr_q <= next_i.dst_row_addr_q;
      if (write_phase.admission || write_phase.retire) reset_state_q.mask_row_addr_q <= next_i.mask_row_addr_q;
      if (write_phase.admission || write_phase.retire) reset_state_q.valid_length_row_addr_q <= next_i.valid_length_row_addr_q;
      if (write_phase.admission || write_phase.retire) reset_state_q.causal_query_position_q <= next_i.causal_query_position_q;
      if (write_phase.admission || write_phase.compute || write_phase.math || write_phase.retire) reset_state_q.phase_q <= next_i.phase_q;
      if (write_phase.admission || write_phase.retire) reset_state_q.progress_q <= next_i.progress_q;
      if (write_phase.admission) reset_state_q.qparam_index_q <= next_i.qparam_index_q;
      if (write_phase.admission) reset_state_q.qparam_addr_q <= next_i.qparam_addr_q;
      if (write_phase.math) reset_state_q.qfp32_recip_scale_q <= next_i.qfp32_recip_scale_q;
      if (write_phase.admission || write_phase.math) reset_state_q.qact_lut_build_active_q <= next_i.qact_lut_build_active_q;
      if (write_phase.admission || write_phase.math) reset_state_q.qact_lut_build_index_q <= next_i.qact_lut_build_index_q;
      if (write_phase.admission) reset_state_q.qact_lut_preload_word_q <= next_i.qact_lut_preload_word_q;
      if (write_phase.admission) reset_state_q.qact_lut_preload_outstanding_q <= next_i.qact_lut_preload_outstanding_q;
      if (write_phase.admission || write_phase.math) reset_state_q.qact_lut_cache_valid_q <= next_i.qact_lut_cache_valid_q;
      if (write_phase.admission || write_phase.math) reset_state_q.qact_lut_cache_params_addr_q <= next_i.qact_lut_cache_params_addr_q;
      for (int index = 0; index < 7; index++)
        if (write_phase.admission || write_phase.math) reset_state_q.qact_lut_cache_key_q[index] <= next_i.qact_lut_cache_key_q[index];
      if (write_phase.load) reset_state_q.src0_addr_q <= next_i.src0_addr_q;
      if (write_phase.load) reset_state_q.src1_addr_q <= next_i.src1_addr_q;
      if (write_phase.load) reset_state_q.src2_addr_q <= next_i.src2_addr_q;
      if (write_phase.load || write_phase.compute || write_phase.retire) reset_state_q.current_dst_addr_q <= next_i.current_dst_addr_q;
      if (write_phase.load) reset_state_q.mask_addr_q <= next_i.mask_addr_q;
      if (write_phase.admission) reset_state_q.current_valid_length_addr_q <= next_i.current_valid_length_addr_q;
      if (write_phase.load) reset_state_q.derived_mask_valid_q <= next_i.derived_mask_valid_q;
      if (write_phase.admission || write_phase.retire) reset_state_q.slice_active_q <= next_i.slice_active_q;
      if (write_phase.admission) reset_state_q.slice_opcode_q <= next_i.slice_opcode_q;
      if (write_phase.admission) reset_state_q.slice_function_q <= next_i.slice_function_q;
      if (write_phase.admission) reset_state_q.slice_dtype_tuple_q <= next_i.slice_dtype_tuple_q;
      if (write_phase.admission) reset_state_q.slice_argmax_fp32_q <= next_i.slice_argmax_fp32_q;
      if (write_phase.admission) reset_state_q.slice_argmax_tiled_c_q <= next_i.slice_argmax_tiled_c_q;
      if (write_phase.admission) reset_state_q.slice_qparams_addr_q <= next_i.slice_qparams_addr_q;
      if (write_phase.admission || write_phase.math || write_phase.retire) reset_state_q.slice_phase_q <= next_i.slice_phase_q;
      if (write_phase.admission || write_phase.compute || write_phase.retire) reset_state_q.slice_total_count_q <= next_i.slice_total_count_q;
      if (write_phase.admission || write_phase.math || write_phase.retire) reset_state_q.slice_phase_count_q <= next_i.slice_phase_count_q;
      if (write_phase.admission || write_phase.math || write_phase.retire) reset_state_q.slice_output_count_q <= next_i.slice_output_count_q;
      if (write_phase.admission || write_phase.retire) reset_state_q.norm_source_cache_valid_q <= next_i.norm_source_cache_valid_q;
      if (write_phase.load) reset_state_q.rope_read_step_q <= next_i.rope_read_step_q;
      if (write_phase.load || write_phase.retire) reset_state_q.rope_write_second_q <= next_i.rope_write_second_q;
      if (write_phase.admission || write_phase.load) reset_state_q.rope_loading_done_q <= next_i.rope_loading_done_q;
      if (write_phase.admission || write_phase.load) reset_state_q.rope_enqueue_pending_q <= next_i.rope_enqueue_pending_q;
      if (write_phase.admission || write_phase.load) reset_state_q.rope_submitted_q <= next_i.rope_submitted_q;
      if (write_phase.admission || write_phase.retire) reset_state_q.rope_completed_q <= next_i.rope_completed_q;
      if (write_phase.retire) reset_state_q.int4_low_result_q <= next_i.int4_low_result_q;
    end
  end

  always_ff @(posedge clk_i) begin
    begin
      if (write_phase.admission || write_phase.compute || write_phase.math || write_phase.retire) payload_state_q.math_action_q <= next_i.math_action_q;
      if (write_phase.admission || write_phase.compute || write_phase.math) payload_state_q.math_force_zero_q <= next_i.math_force_zero_q;
      if (write_phase.admission || write_phase.load || write_phase.retire) payload_state_q.row_q <= next_i.row_q;
      if (write_phase.admission || write_phase.load || write_phase.math || write_phase.retire) payload_state_q.col_q <= next_i.col_q;
      if (write_phase.admission || write_phase.retire) payload_state_q.stat_dst_addr_q <= next_i.stat_dst_addr_q;
      payload_state_q.desc_storage_q <= next_i.desc_storage_q;
      payload_state_q.opcode_storage_q <= next_i.opcode_storage_q;
      for (int index = 0; index < 16; index++) if (write_phase.admission) payload_state_q.qparam_q[index] <= next_i.qparam_q[index];
      if (write_phase.admission || write_phase.math) payload_state_q.valid_seen_q <= next_i.valid_seen_q;
      if (write_phase.admission || write_phase.compute) payload_state_q.stat_sum_q <= next_i.stat_sum_q;
      if (write_phase.admission || write_phase.compute) payload_state_q.stat_sumsq_q <= next_i.stat_sumsq_q;
      if (write_phase.admission || write_phase.compute) payload_state_q.stat_max_q <= next_i.stat_max_q;
      if (write_phase.admission || write_phase.compute) payload_state_q.stat_argmax_index_q <= next_i.stat_argmax_index_q;
      if (write_phase.admission || write_phase.compute) payload_state_q.stat_sumsq_overflow_q <= next_i.stat_sumsq_overflow_q;
      if (write_phase.admission || write_phase.math || write_phase.retire) payload_state_q.fp_row_sum_q <= next_i.fp_row_sum_q;
      if (write_phase.admission || write_phase.math) payload_state_q.fp_row_sumsq_q <= next_i.fp_row_sumsq_q;
      for (int index = 0; index < 4; index++) if (write_phase.admission || write_phase.math || write_phase.retire) payload_state_q.fp_lane_sum_q[index] <= next_i.fp_lane_sum_q[index];
      if (write_phase.admission || write_phase.compute || write_phase.math) payload_state_q.fp_row_max_q <= next_i.fp_row_max_q;
      if (write_phase.admission || write_phase.math) payload_state_q.fp_row_mean_q <= next_i.fp_row_mean_q;
      if (write_phase.admission || write_phase.math) payload_state_q.fp_row_invstd_q <= next_i.fp_row_invstd_q;
      if (write_phase.admission || write_phase.math) payload_state_q.fp_row_inverse_q <= next_i.fp_row_inverse_q;
      if (write_phase.admission || write_phase.compute || write_phase.math) payload_state_q.fp_src0_q <= next_i.fp_src0_q;
      if (write_phase.admission || write_phase.compute || write_phase.math) payload_state_q.fp_src1_q <= next_i.fp_src1_q;
      if (write_phase.admission || write_phase.compute || write_phase.math) payload_state_q.fp_src2_q <= next_i.fp_src2_q;
      if (write_phase.admission || write_phase.math) payload_state_q.fp_active_inverse_q <= next_i.fp_active_inverse_q;
      if (write_phase.admission || write_phase.compute || write_phase.math) payload_state_q.fp_tmp0_q <= next_i.fp_tmp0_q;
      if (write_phase.admission || write_phase.math) payload_state_q.fp_tmp1_q <= next_i.fp_tmp1_q;
      if (write_phase.admission || write_phase.math || write_phase.retire) payload_state_q.fp_tmp2_q <= next_i.fp_tmp2_q;
      if (write_phase.admission || write_phase.load) payload_state_q.row_key_length_q <= next_i.row_key_length_q;
      if (write_phase.load || write_phase.compute || write_phase.math || write_phase.retire) payload_state_q.result_q <= next_i.result_q;
      if (write_phase.load) payload_state_q.rope_x0_q <= next_i.rope_x0_q;
      if (write_phase.load) payload_state_q.rope_x1_q <= next_i.rope_x1_q;
      if (write_phase.load) payload_state_q.rope_cos_q <= next_i.rope_cos_q;
      if (write_phase.load) payload_state_q.rope_sin_q <= next_i.rope_sin_q;
      if (write_phase.load) payload_state_q.rope_output1_q <= next_i.rope_output1_q;
      if (write_phase.load) payload_state_q.rope_output1_addr_q <= next_i.rope_output1_addr_q;
      if (write_phase.compute) payload_state_q.qvalue0_q <= next_i.qvalue0_q;
      if (write_phase.compute) payload_state_q.qvalue1_q <= next_i.qvalue1_q;
      if (write_phase.compute) payload_state_q.qstep_q <= next_i.qstep_q;
      if (write_phase.compute) payload_state_q.qraw_q <= next_i.qraw_q;
      if (write_phase.compute) payload_state_q.qoffset_q <= next_i.qoffset_q;
      if (write_phase.compute) payload_state_q.qmin_q <= next_i.qmin_q;
      if (write_phase.compute) payload_state_q.qmax_q <= next_i.qmax_q;
      if (write_phase.load || write_phase.compute) payload_state_q.qleft_q <= next_i.qleft_q;
      if (write_phase.load || write_phase.compute) payload_state_q.qright_q <= next_i.qright_q;
      if (write_phase.compute) payload_state_q.qexponent_q <= next_i.qexponent_q;

      if (write_phase.compute) payload_state_q.qhigh_q <= next_i.qhigh_q;
      if (write_phase.compute) payload_state_q.qhigh_increment_q <= next_i.qhigh_increment_q;

      if (write_phase.compute) payload_state_q.qoutput_q <= next_i.qoutput_q;
      if (write_phase.compute) payload_state_q.stat_square_q <= next_i.stat_square_q;
      if (write_phase.compute) payload_state_q.stat_square_last_q <= next_i.stat_square_last_q;
      if (write_phase.compute) payload_state_q.stat_square_overflow_mode_q <= next_i.stat_square_overflow_mode_q;
      if (write_phase.math) payload_state_q.f2i_dst_dtype_q <= next_i.f2i_dst_dtype_q;
      if (write_phase.math) payload_state_q.f2i_overflow_mode_q <= next_i.f2i_overflow_mode_q;
      if (write_phase.math) payload_state_q.f2i_phase_q <= next_i.f2i_phase_q;
      if (write_phase.math) payload_state_q.f2i_dst_addr_q <= next_i.f2i_dst_addr_q;
    end
  end
  // 合并是纯连线；控制和载荷不能由相异复位进程驱动同一个 packed 变量。
  assign state_o = '{
    state_q:reset_state_q.state_q,
    status_q:reset_state_q.status_q,
    fault_addr_q:reset_state_q.fault_addr_q,
    src0_row_addr_q:reset_state_q.src0_row_addr_q,
    src1_row_addr_q:reset_state_q.src1_row_addr_q,
    src2_row_addr_q:reset_state_q.src2_row_addr_q,
    dst_row_addr_q:reset_state_q.dst_row_addr_q,
    mask_row_addr_q:reset_state_q.mask_row_addr_q,
    valid_length_row_addr_q:reset_state_q.valid_length_row_addr_q,
    causal_query_position_q:reset_state_q.causal_query_position_q,
    phase_q:reset_state_q.phase_q,
    progress_q:reset_state_q.progress_q,
    qparam_index_q:reset_state_q.qparam_index_q,
    qparam_addr_q:reset_state_q.qparam_addr_q,
    qfp32_recip_scale_q:reset_state_q.qfp32_recip_scale_q,
    qact_lut_build_active_q:reset_state_q.qact_lut_build_active_q,
    qact_lut_build_index_q:reset_state_q.qact_lut_build_index_q,
    qact_lut_preload_word_q:reset_state_q.qact_lut_preload_word_q,
    qact_lut_preload_outstanding_q:reset_state_q.qact_lut_preload_outstanding_q,
    qact_lut_cache_valid_q:reset_state_q.qact_lut_cache_valid_q,
    qact_lut_cache_params_addr_q:reset_state_q.qact_lut_cache_params_addr_q,
    qact_lut_cache_key_q:reset_state_q.qact_lut_cache_key_q,
    src0_addr_q:reset_state_q.src0_addr_q,
    src1_addr_q:reset_state_q.src1_addr_q,
    src2_addr_q:reset_state_q.src2_addr_q,
    current_dst_addr_q:reset_state_q.current_dst_addr_q,
    mask_addr_q:reset_state_q.mask_addr_q,
    current_valid_length_addr_q:reset_state_q.current_valid_length_addr_q,
    derived_mask_valid_q:reset_state_q.derived_mask_valid_q,
    slice_active_q:reset_state_q.slice_active_q,
    slice_opcode_q:reset_state_q.slice_opcode_q,
    slice_function_q:reset_state_q.slice_function_q,
    slice_dtype_tuple_q:reset_state_q.slice_dtype_tuple_q,
    slice_argmax_fp32_q:reset_state_q.slice_argmax_fp32_q,
    slice_argmax_tiled_c_q:reset_state_q.slice_argmax_tiled_c_q,
    slice_qparams_addr_q:reset_state_q.slice_qparams_addr_q,
    slice_phase_q:reset_state_q.slice_phase_q,
    slice_total_count_q:reset_state_q.slice_total_count_q,
    slice_phase_count_q:reset_state_q.slice_phase_count_q,
    slice_output_count_q:reset_state_q.slice_output_count_q,
    norm_source_cache_valid_q:reset_state_q.norm_source_cache_valid_q,
    rope_read_step_q:reset_state_q.rope_read_step_q,
    rope_write_second_q:reset_state_q.rope_write_second_q,
    rope_loading_done_q:reset_state_q.rope_loading_done_q,
    rope_enqueue_pending_q:reset_state_q.rope_enqueue_pending_q,
    rope_submitted_q:reset_state_q.rope_submitted_q,
    rope_completed_q:reset_state_q.rope_completed_q,
    int4_low_result_q:reset_state_q.int4_low_result_q,
    math_action_q:payload_state_q.math_action_q,
    math_force_zero_q:payload_state_q.math_force_zero_q,
    row_q:payload_state_q.row_q,
    col_q:payload_state_q.col_q,
    stat_dst_addr_q:payload_state_q.stat_dst_addr_q,
    desc_storage_q:payload_state_q.desc_storage_q,
    opcode_storage_q:payload_state_q.opcode_storage_q,
    qparam_q:payload_state_q.qparam_q,
    valid_seen_q:payload_state_q.valid_seen_q,
    stat_sum_q:payload_state_q.stat_sum_q,
    stat_sumsq_q:payload_state_q.stat_sumsq_q,
    stat_max_q:payload_state_q.stat_max_q,
    stat_argmax_index_q:payload_state_q.stat_argmax_index_q,
    stat_sumsq_overflow_q:payload_state_q.stat_sumsq_overflow_q,
    fp_row_sum_q:payload_state_q.fp_row_sum_q,
    fp_row_sumsq_q:payload_state_q.fp_row_sumsq_q,
    fp_lane_sum_q:payload_state_q.fp_lane_sum_q,
    fp_row_max_q:payload_state_q.fp_row_max_q,
    fp_row_mean_q:payload_state_q.fp_row_mean_q,
    fp_row_invstd_q:payload_state_q.fp_row_invstd_q,
    fp_row_inverse_q:payload_state_q.fp_row_inverse_q,
    fp_src0_q:payload_state_q.fp_src0_q,
    fp_src1_q:payload_state_q.fp_src1_q,
    fp_src2_q:payload_state_q.fp_src2_q,
    fp_active_inverse_q:payload_state_q.fp_active_inverse_q,
    fp_tmp0_q:payload_state_q.fp_tmp0_q,
    fp_tmp1_q:payload_state_q.fp_tmp1_q,
    fp_tmp2_q:payload_state_q.fp_tmp2_q,
    row_key_length_q:payload_state_q.row_key_length_q,
    result_q:payload_state_q.result_q,
    rope_x0_q:payload_state_q.rope_x0_q,
    rope_x1_q:payload_state_q.rope_x1_q,
    rope_cos_q:payload_state_q.rope_cos_q,
    rope_sin_q:payload_state_q.rope_sin_q,
    rope_output1_q:payload_state_q.rope_output1_q,
    rope_output1_addr_q:payload_state_q.rope_output1_addr_q,
    qvalue0_q:payload_state_q.qvalue0_q,
    qvalue1_q:payload_state_q.qvalue1_q,
    qstep_q:payload_state_q.qstep_q,
    qraw_q:payload_state_q.qraw_q,
    qoffset_q:payload_state_q.qoffset_q,
    qmin_q:payload_state_q.qmin_q,
    qmax_q:payload_state_q.qmax_q,
    qleft_q:payload_state_q.qleft_q,
    qright_q:payload_state_q.qright_q,
    qexponent_q:payload_state_q.qexponent_q,
    qhigh_q:payload_state_q.qhigh_q,
    qhigh_increment_q:payload_state_q.qhigh_increment_q,
    qoutput_q:payload_state_q.qoutput_q,
    stat_square_q:payload_state_q.stat_square_q,
    stat_square_last_q:payload_state_q.stat_square_last_q,
    stat_square_overflow_mode_q:payload_state_q.stat_square_overflow_mode_q,
    f2i_dst_dtype_q:payload_state_q.f2i_dst_dtype_q,
    f2i_overflow_mode_q:payload_state_q.f2i_overflow_mode_q,
    f2i_phase_q:payload_state_q.f2i_phase_q,
    f2i_dst_addr_q:payload_state_q.f2i_dst_addr_q
  };
endmodule
