// 与冻结旧阶段比较：实际写值一致，未写字段等于输入旧值；全部状态编码均覆盖。
module tb_npu_complex_field_write_contract;
  import npu_engine_pkg::*;
  import npu_complex_controller_pkg::*;
  import npu_complex_control_step_pkg::*;
  logic [63:0] rng=64'hbc45ab129c30577f;
  integer checks=0,sample_q,state_q;
  task automatic advance_rng;
    rng=rng^(rng<<13);rng=rng^(rng>>7);rng=rng^(rng<<17);
  endtask
  task automatic check(input logic equal_value,input string field_name);
    if(equal_value!==1'b1)
      $fatal(1,"field contract mismatch %s state=%0d sample=%0d",field_name,state_q,sample_q);
    checks++;
  endtask
  complex_admission_step_req_t admission_req;
  complex_admission_step_rsp_t admission_rsp,admission_reference;
  npu_complex_control_admission_step u_admission(.req_i(admission_req),.rsp_o(admission_rsp));
  npu_complex_control_admission_step_reference u_admission_reference(.req_i(admission_req),.rsp_o(admission_reference));
  complex_load_step_req_t load_req;
  complex_load_step_rsp_t load_rsp,load_reference;
  npu_complex_control_load_step u_load(.req_i(load_req),.rsp_o(load_rsp));
  npu_complex_control_load_step_reference u_load_reference(.req_i(load_req),.rsp_o(load_reference));
  complex_compute_step_req_t compute_req;
  complex_compute_step_rsp_t compute_rsp,compute_reference;
  npu_complex_control_compute_step u_compute(.req_i(compute_req),.rsp_o(compute_rsp));
  npu_complex_control_compute_step_reference u_compute_reference(.req_i(compute_req),.rsp_o(compute_reference));
  complex_math_step_req_t math_req;
  complex_math_step_rsp_t math_rsp,math_reference;
  npu_complex_control_math_step u_math(.req_i(math_req),.rsp_o(math_rsp));
  npu_complex_control_math_step_reference u_math_reference(.req_i(math_req),.rsp_o(math_reference));
  complex_retire_step_req_t retire_req;
  complex_retire_step_rsp_t retire_rsp,retire_reference;
  npu_complex_control_retire_step u_retire(.req_i(retire_req),.rsp_o(retire_rsp));
  npu_complex_control_retire_step_reference u_retire_reference(.req_i(retire_req),.rsp_o(retire_reference));
  initial begin
    for(sample_q=0;sample_q<256;sample_q++)begin
      for(integer bit_index=0;bit_index<$bits(admission_req);bit_index++)begin
        advance_rng;admission_req[bit_index]=rng[0];
      end
      for(integer bit_index=0;bit_index<$bits(load_req);bit_index++)begin
        advance_rng;load_req[bit_index]=rng[0];
      end
      for(integer bit_index=0;bit_index<$bits(compute_req);bit_index++)begin
        advance_rng;compute_req[bit_index]=rng[0];
      end
      for(integer bit_index=0;bit_index<$bits(math_req);bit_index++)begin
        advance_rng;math_req[bit_index]=rng[0];
      end
      for(integer bit_index=0;bit_index<$bits(retire_req);bit_index++)begin
        advance_rng;retire_req[bit_index]=rng[0];
      end
      for(state_q=0;state_q<64;state_q++)begin
        admission_req.state_q=state_t'(state_q);
        load_req.state_q=state_t'(state_q);
        compute_req.state_q=state_t'(state_q);
        math_req.state_q=state_t'(state_q);
        retire_req.state_q=state_t'(state_q);
        #1;
        for(integer index=0;index<4;index++)
        check(admission_rsp.write_mask.fp_lane_sum_q[index]
          ? admission_rsp.fp_lane_sum_d[index]===admission_reference.fp_lane_sum_d[index]
          : admission_reference.fp_lane_sum_d[index]===admission_req.fp_lane_sum_q[index],"admission.fp_lane_sum_q");
        for(integer index=0;index<7;index++)
        check(admission_rsp.write_mask.qact_lut_cache_key_q[index]
          ? admission_rsp.qact_lut_cache_key_d[index]===admission_reference.qact_lut_cache_key_d[index]
          : admission_reference.qact_lut_cache_key_d[index]===admission_req.qact_lut_cache_key_q[index],"admission.qact_lut_cache_key_q");
        for(integer index=0;index<16;index++)
        check(admission_rsp.write_mask.qparam_q[index]
          ? admission_rsp.qparam_d[index]===admission_reference.qparam_d[index]
          : admission_reference.qparam_d[index]===admission_req.qparam_q[index],"admission.qparam_q");
        check(admission_rsp.write_mask.causal_query_position_q
          ? admission_rsp.causal_query_position_d===admission_reference.causal_query_position_d
          : admission_reference.causal_query_position_d===admission_req.causal_query_position_q,"admission.causal_query_position_q");
        check(admission_rsp.write_mask.col_q
          ? admission_rsp.col_d===admission_reference.col_d
          : admission_reference.col_d===admission_req.col_q,"admission.col_q");
        check(admission_rsp.write_mask.current_valid_length_addr_q
          ? admission_rsp.current_valid_length_addr_d===admission_reference.current_valid_length_addr_d
          : admission_reference.current_valid_length_addr_d===admission_req.current_valid_length_addr_q,"admission.current_valid_length_addr_q");
        check(admission_rsp.write_mask.dst_row_addr_q
          ? admission_rsp.dst_row_addr_d===admission_reference.dst_row_addr_d
          : admission_reference.dst_row_addr_d===admission_req.dst_row_addr_q,"admission.dst_row_addr_q");
        check(admission_rsp.write_mask.fp_active_inverse_q
          ? admission_rsp.fp_active_inverse_d===admission_reference.fp_active_inverse_d
          : admission_reference.fp_active_inverse_d===admission_req.fp_active_inverse_q,"admission.fp_active_inverse_q");
        check(admission_rsp.write_mask.fp_row_inverse_q
          ? admission_rsp.fp_row_inverse_d===admission_reference.fp_row_inverse_d
          : admission_reference.fp_row_inverse_d===admission_req.fp_row_inverse_q,"admission.fp_row_inverse_q");
        check(admission_rsp.write_mask.fp_row_invstd_q
          ? admission_rsp.fp_row_invstd_d===admission_reference.fp_row_invstd_d
          : admission_reference.fp_row_invstd_d===admission_req.fp_row_invstd_q,"admission.fp_row_invstd_q");
        check(admission_rsp.write_mask.fp_row_max_q
          ? admission_rsp.fp_row_max_d===admission_reference.fp_row_max_d
          : admission_reference.fp_row_max_d===admission_req.fp_row_max_q,"admission.fp_row_max_q");
        check(admission_rsp.write_mask.fp_row_mean_q
          ? admission_rsp.fp_row_mean_d===admission_reference.fp_row_mean_d
          : admission_reference.fp_row_mean_d===admission_req.fp_row_mean_q,"admission.fp_row_mean_q");
        check(admission_rsp.write_mask.fp_row_sum_q
          ? admission_rsp.fp_row_sum_d===admission_reference.fp_row_sum_d
          : admission_reference.fp_row_sum_d===admission_req.fp_row_sum_q,"admission.fp_row_sum_q");
        check(admission_rsp.write_mask.fp_row_sumsq_q
          ? admission_rsp.fp_row_sumsq_d===admission_reference.fp_row_sumsq_d
          : admission_reference.fp_row_sumsq_d===admission_req.fp_row_sumsq_q,"admission.fp_row_sumsq_q");
        check(admission_rsp.write_mask.fp_src0_q
          ? admission_rsp.fp_src0_d===admission_reference.fp_src0_d
          : admission_reference.fp_src0_d===admission_req.fp_src0_q,"admission.fp_src0_q");
        check(admission_rsp.write_mask.fp_src1_q
          ? admission_rsp.fp_src1_d===admission_reference.fp_src1_d
          : admission_reference.fp_src1_d===admission_req.fp_src1_q,"admission.fp_src1_q");
        check(admission_rsp.write_mask.fp_src2_q
          ? admission_rsp.fp_src2_d===admission_reference.fp_src2_d
          : admission_reference.fp_src2_d===admission_req.fp_src2_q,"admission.fp_src2_q");
        check(admission_rsp.write_mask.fp_tmp0_q
          ? admission_rsp.fp_tmp0_d===admission_reference.fp_tmp0_d
          : admission_reference.fp_tmp0_d===admission_req.fp_tmp0_q,"admission.fp_tmp0_q");
        check(admission_rsp.write_mask.fp_tmp1_q
          ? admission_rsp.fp_tmp1_d===admission_reference.fp_tmp1_d
          : admission_reference.fp_tmp1_d===admission_req.fp_tmp1_q,"admission.fp_tmp1_q");
        check(admission_rsp.write_mask.fp_tmp2_q
          ? admission_rsp.fp_tmp2_d===admission_reference.fp_tmp2_d
          : admission_reference.fp_tmp2_d===admission_req.fp_tmp2_q,"admission.fp_tmp2_q");
        check(admission_rsp.write_mask.mask_row_addr_q
          ? admission_rsp.mask_row_addr_d===admission_reference.mask_row_addr_d
          : admission_reference.mask_row_addr_d===admission_req.mask_row_addr_q,"admission.mask_row_addr_q");
        check(admission_rsp.write_mask.math_action_q
          ? admission_rsp.math_action_d===admission_reference.math_action_d
          : admission_reference.math_action_d===admission_req.math_action_q,"admission.math_action_q");
        check(admission_rsp.write_mask.math_force_zero_q
          ? admission_rsp.math_force_zero_d===admission_reference.math_force_zero_d
          : admission_reference.math_force_zero_d===admission_req.math_force_zero_q,"admission.math_force_zero_q");
        check(admission_rsp.write_mask.norm_source_cache_valid_q
          ? admission_rsp.norm_source_cache_valid_d===admission_reference.norm_source_cache_valid_d
          : admission_reference.norm_source_cache_valid_d===admission_req.norm_source_cache_valid_q,"admission.norm_source_cache_valid_q");
        check(admission_rsp.write_mask.phase_q
          ? admission_rsp.phase_d===admission_reference.phase_d
          : admission_reference.phase_d===admission_req.phase_q,"admission.phase_q");
        check(admission_rsp.write_mask.progress_q
          ? admission_rsp.progress_d===admission_reference.progress_d
          : admission_reference.progress_d===admission_req.progress_q,"admission.progress_q");
        check(admission_rsp.write_mask.qact_lut_build_active_q
          ? admission_rsp.qact_lut_build_active_d===admission_reference.qact_lut_build_active_d
          : admission_reference.qact_lut_build_active_d===admission_req.qact_lut_build_active_q,"admission.qact_lut_build_active_q");
        check(admission_rsp.write_mask.qact_lut_build_index_q
          ? admission_rsp.qact_lut_build_index_d===admission_reference.qact_lut_build_index_d
          : admission_reference.qact_lut_build_index_d===admission_req.qact_lut_build_index_q,"admission.qact_lut_build_index_q");
        check(admission_rsp.write_mask.qact_lut_cache_params_addr_q
          ? admission_rsp.qact_lut_cache_params_addr_d===admission_reference.qact_lut_cache_params_addr_d
          : admission_reference.qact_lut_cache_params_addr_d===admission_req.qact_lut_cache_params_addr_q,"admission.qact_lut_cache_params_addr_q");
        check(admission_rsp.write_mask.qact_lut_cache_valid_q
          ? admission_rsp.qact_lut_cache_valid_d===admission_reference.qact_lut_cache_valid_d
          : admission_reference.qact_lut_cache_valid_d===admission_req.qact_lut_cache_valid_q,"admission.qact_lut_cache_valid_q");
        check(admission_rsp.write_mask.qact_lut_preload_outstanding_q
          ? admission_rsp.qact_lut_preload_outstanding_d===admission_reference.qact_lut_preload_outstanding_d
          : admission_reference.qact_lut_preload_outstanding_d===admission_req.qact_lut_preload_outstanding_q,"admission.qact_lut_preload_outstanding_q");
        check(admission_rsp.write_mask.qact_lut_preload_word_q
          ? admission_rsp.qact_lut_preload_word_d===admission_reference.qact_lut_preload_word_d
          : admission_reference.qact_lut_preload_word_d===admission_req.qact_lut_preload_word_q,"admission.qact_lut_preload_word_q");
        check(admission_rsp.write_mask.qparam_addr_q
          ? admission_rsp.qparam_addr_d===admission_reference.qparam_addr_d
          : admission_reference.qparam_addr_d===admission_req.qparam_addr_q,"admission.qparam_addr_q");
        check(admission_rsp.write_mask.qparam_index_q
          ? admission_rsp.qparam_index_d===admission_reference.qparam_index_d
          : admission_reference.qparam_index_d===admission_req.qparam_index_q,"admission.qparam_index_q");
        check(admission_rsp.write_mask.rope_completed_q
          ? admission_rsp.rope_completed_d===admission_reference.rope_completed_d
          : admission_reference.rope_completed_d===admission_req.rope_completed_q,"admission.rope_completed_q");
        check(admission_rsp.write_mask.rope_enqueue_pending_q
          ? admission_rsp.rope_enqueue_pending_d===admission_reference.rope_enqueue_pending_d
          : admission_reference.rope_enqueue_pending_d===admission_req.rope_enqueue_pending_q,"admission.rope_enqueue_pending_q");
        check(admission_rsp.write_mask.rope_loading_done_q
          ? admission_rsp.rope_loading_done_d===admission_reference.rope_loading_done_d
          : admission_reference.rope_loading_done_d===admission_req.rope_loading_done_q,"admission.rope_loading_done_q");
        check(admission_rsp.write_mask.rope_submitted_q
          ? admission_rsp.rope_submitted_d===admission_reference.rope_submitted_d
          : admission_reference.rope_submitted_d===admission_req.rope_submitted_q,"admission.rope_submitted_q");
        check(admission_rsp.write_mask.row_q
          ? admission_rsp.row_d===admission_reference.row_d
          : admission_reference.row_d===admission_req.row_q,"admission.row_q");
        check(admission_rsp.write_mask.row_key_length_q
          ? admission_rsp.row_key_length_d===admission_reference.row_key_length_d
          : admission_reference.row_key_length_d===admission_req.row_key_length_q,"admission.row_key_length_q");
        check(admission_rsp.write_mask.slice_active_q
          ? admission_rsp.slice_active_d===admission_reference.slice_active_d
          : admission_reference.slice_active_d===admission_req.slice_active_q,"admission.slice_active_q");
        check(admission_rsp.write_mask.slice_argmax_fp32_q
          ? admission_rsp.slice_argmax_fp32_d===admission_reference.slice_argmax_fp32_d
          : admission_reference.slice_argmax_fp32_d===admission_req.slice_argmax_fp32_q,"admission.slice_argmax_fp32_q");
        check(admission_rsp.write_mask.slice_argmax_tiled_c_q
          ? admission_rsp.slice_argmax_tiled_c_d===admission_reference.slice_argmax_tiled_c_d
          : admission_reference.slice_argmax_tiled_c_d===admission_req.slice_argmax_tiled_c_q,"admission.slice_argmax_tiled_c_q");
        check(admission_rsp.write_mask.slice_dtype_tuple_q
          ? admission_rsp.slice_dtype_tuple_d===admission_reference.slice_dtype_tuple_d
          : admission_reference.slice_dtype_tuple_d===admission_req.slice_dtype_tuple_q,"admission.slice_dtype_tuple_q");
        check(admission_rsp.write_mask.slice_function_q
          ? admission_rsp.slice_function_d===admission_reference.slice_function_d
          : admission_reference.slice_function_d===admission_req.slice_function_q,"admission.slice_function_q");
        check(admission_rsp.write_mask.slice_opcode_q
          ? admission_rsp.slice_opcode_d===admission_reference.slice_opcode_d
          : admission_reference.slice_opcode_d===admission_req.slice_opcode_q,"admission.slice_opcode_q");
        check(admission_rsp.write_mask.slice_output_count_q
          ? admission_rsp.slice_output_count_d===admission_reference.slice_output_count_d
          : admission_reference.slice_output_count_d===admission_req.slice_output_count_q,"admission.slice_output_count_q");
        check(admission_rsp.write_mask.slice_phase_count_q
          ? admission_rsp.slice_phase_count_d===admission_reference.slice_phase_count_d
          : admission_reference.slice_phase_count_d===admission_req.slice_phase_count_q,"admission.slice_phase_count_q");
        check(admission_rsp.write_mask.slice_phase_q
          ? admission_rsp.slice_phase_d===admission_reference.slice_phase_d
          : admission_reference.slice_phase_d===admission_req.slice_phase_q,"admission.slice_phase_q");
        check(admission_rsp.write_mask.slice_qparams_addr_q
          ? admission_rsp.slice_qparams_addr_d===admission_reference.slice_qparams_addr_d
          : admission_reference.slice_qparams_addr_d===admission_req.slice_qparams_addr_q,"admission.slice_qparams_addr_q");
        check(admission_rsp.write_mask.slice_total_count_q
          ? admission_rsp.slice_total_count_d===admission_reference.slice_total_count_d
          : admission_reference.slice_total_count_d===admission_req.slice_total_count_q,"admission.slice_total_count_q");
        check(admission_rsp.write_mask.src0_row_addr_q
          ? admission_rsp.src0_row_addr_d===admission_reference.src0_row_addr_d
          : admission_reference.src0_row_addr_d===admission_req.src0_row_addr_q,"admission.src0_row_addr_q");
        check(admission_rsp.write_mask.src1_row_addr_q
          ? admission_rsp.src1_row_addr_d===admission_reference.src1_row_addr_d
          : admission_reference.src1_row_addr_d===admission_req.src1_row_addr_q,"admission.src1_row_addr_q");
        check(admission_rsp.write_mask.src2_row_addr_q
          ? admission_rsp.src2_row_addr_d===admission_reference.src2_row_addr_d
          : admission_reference.src2_row_addr_d===admission_req.src2_row_addr_q,"admission.src2_row_addr_q");
        check(admission_rsp.write_mask.stat_argmax_index_q
          ? admission_rsp.stat_argmax_index_d===admission_reference.stat_argmax_index_d
          : admission_reference.stat_argmax_index_d===admission_req.stat_argmax_index_q,"admission.stat_argmax_index_q");
        check(admission_rsp.write_mask.stat_dst_addr_q
          ? admission_rsp.stat_dst_addr_d===admission_reference.stat_dst_addr_d
          : admission_reference.stat_dst_addr_d===admission_req.stat_dst_addr_q,"admission.stat_dst_addr_q");
        check(admission_rsp.write_mask.stat_max_q
          ? admission_rsp.stat_max_d===admission_reference.stat_max_d
          : admission_reference.stat_max_d===admission_req.stat_max_q,"admission.stat_max_q");
        check(admission_rsp.write_mask.stat_sum_q
          ? admission_rsp.stat_sum_d===admission_reference.stat_sum_d
          : admission_reference.stat_sum_d===admission_req.stat_sum_q,"admission.stat_sum_q");
        check(admission_rsp.write_mask.stat_sumsq_q
          ? admission_rsp.stat_sumsq_d===admission_reference.stat_sumsq_d
          : admission_reference.stat_sumsq_d===admission_req.stat_sumsq_q,"admission.stat_sumsq_q");
        check(admission_rsp.write_mask.stat_sumsq_overflow_q
          ? admission_rsp.stat_sumsq_overflow_d===admission_reference.stat_sumsq_overflow_d
          : admission_reference.stat_sumsq_overflow_d===admission_req.stat_sumsq_overflow_q,"admission.stat_sumsq_overflow_q");
        check(admission_rsp.write_mask.valid_length_row_addr_q
          ? admission_rsp.valid_length_row_addr_d===admission_reference.valid_length_row_addr_d
          : admission_reference.valid_length_row_addr_d===admission_req.valid_length_row_addr_q,"admission.valid_length_row_addr_q");
        check(admission_rsp.write_mask.valid_seen_q
          ? admission_rsp.valid_seen_d===admission_reference.valid_seen_d
          : admission_reference.valid_seen_d===admission_req.valid_seen_q,"admission.valid_seen_q");
        check(admission_rsp.desc_d===admission_reference.desc_d,"admission.desc_d");
        check(admission_rsp.fault_addr_d===admission_reference.fault_addr_d,"admission.fault_addr_d");
        check(admission_rsp.opcode_d===admission_reference.opcode_d,"admission.opcode_d");
        check(admission_rsp.state_d===admission_reference.state_d,"admission.state_d");
        check(admission_rsp.status_d===admission_reference.status_d,"admission.status_d");
        check(load_rsp.write_mask.col_q
          ? load_rsp.col_d===load_reference.col_d
          : load_reference.col_d===load_req.col_q,"load.col_q");
        check(load_rsp.write_mask.current_dst_addr_q
          ? load_rsp.current_dst_addr_d===load_reference.current_dst_addr_d
          : load_reference.current_dst_addr_d===load_req.current_dst_addr_q,"load.current_dst_addr_q");
        check(load_rsp.write_mask.derived_mask_valid_q
          ? load_rsp.derived_mask_valid_d===load_reference.derived_mask_valid_d
          : load_reference.derived_mask_valid_d===load_req.derived_mask_valid_q,"load.derived_mask_valid_q");
        check(load_rsp.write_mask.dst_row_addr_q
          ? load_rsp.dst_row_addr_d===load_reference.dst_row_addr_d
          : load_reference.dst_row_addr_d===load_req.dst_row_addr_q,"load.dst_row_addr_q");
        check(load_rsp.write_mask.mask_addr_q
          ? load_rsp.mask_addr_d===load_reference.mask_addr_d
          : load_reference.mask_addr_d===load_req.mask_addr_q,"load.mask_addr_q");
        check(load_rsp.write_mask.qleft_q
          ? load_rsp.qleft_d===load_reference.qleft_d
          : load_reference.qleft_d===load_req.qleft_q,"load.qleft_q");
        check(load_rsp.write_mask.qright_q
          ? load_rsp.qright_d===load_reference.qright_d
          : load_reference.qright_d===load_req.qright_q,"load.qright_q");
        check(load_rsp.write_mask.result_q
          ? load_rsp.result_d===load_reference.result_d
          : load_reference.result_d===load_req.result_q,"load.result_q");
        check(load_rsp.write_mask.rope_cos_q
          ? load_rsp.rope_cos_d===load_reference.rope_cos_d
          : load_reference.rope_cos_d===load_req.rope_cos_q,"load.rope_cos_q");
        check(load_rsp.write_mask.rope_enqueue_pending_q
          ? load_rsp.rope_enqueue_pending_d===load_reference.rope_enqueue_pending_d
          : load_reference.rope_enqueue_pending_d===load_req.rope_enqueue_pending_q,"load.rope_enqueue_pending_q");
        check(load_rsp.write_mask.rope_loading_done_q
          ? load_rsp.rope_loading_done_d===load_reference.rope_loading_done_d
          : load_reference.rope_loading_done_d===load_req.rope_loading_done_q,"load.rope_loading_done_q");
        check(load_rsp.write_mask.rope_output1_addr_q
          ? load_rsp.rope_output1_addr_d===load_reference.rope_output1_addr_d
          : load_reference.rope_output1_addr_d===load_req.rope_output1_addr_q,"load.rope_output1_addr_q");
        check(load_rsp.write_mask.rope_output1_q
          ? load_rsp.rope_output1_d===load_reference.rope_output1_d
          : load_reference.rope_output1_d===load_req.rope_output1_q,"load.rope_output1_q");
        check(load_rsp.write_mask.rope_read_step_q
          ? load_rsp.rope_read_step_d===load_reference.rope_read_step_d
          : load_reference.rope_read_step_d===load_req.rope_read_step_q,"load.rope_read_step_q");
        check(load_rsp.write_mask.rope_sin_q
          ? load_rsp.rope_sin_d===load_reference.rope_sin_d
          : load_reference.rope_sin_d===load_req.rope_sin_q,"load.rope_sin_q");
        check(load_rsp.write_mask.rope_submitted_q
          ? load_rsp.rope_submitted_d===load_reference.rope_submitted_d
          : load_reference.rope_submitted_d===load_req.rope_submitted_q,"load.rope_submitted_q");
        check(load_rsp.write_mask.rope_write_second_q
          ? load_rsp.rope_write_second_d===load_reference.rope_write_second_d
          : load_reference.rope_write_second_d===load_req.rope_write_second_q,"load.rope_write_second_q");
        check(load_rsp.write_mask.rope_x0_q
          ? load_rsp.rope_x0_d===load_reference.rope_x0_d
          : load_reference.rope_x0_d===load_req.rope_x0_q,"load.rope_x0_q");
        check(load_rsp.write_mask.rope_x1_q
          ? load_rsp.rope_x1_d===load_reference.rope_x1_d
          : load_reference.rope_x1_d===load_req.rope_x1_q,"load.rope_x1_q");
        check(load_rsp.write_mask.row_q
          ? load_rsp.row_d===load_reference.row_d
          : load_reference.row_d===load_req.row_q,"load.row_q");
        check(load_rsp.write_mask.row_key_length_q
          ? load_rsp.row_key_length_d===load_reference.row_key_length_d
          : load_reference.row_key_length_d===load_req.row_key_length_q,"load.row_key_length_q");
        check(load_rsp.write_mask.src0_addr_q
          ? load_rsp.src0_addr_d===load_reference.src0_addr_d
          : load_reference.src0_addr_d===load_req.src0_addr_q,"load.src0_addr_q");
        check(load_rsp.write_mask.src0_row_addr_q
          ? load_rsp.src0_row_addr_d===load_reference.src0_row_addr_d
          : load_reference.src0_row_addr_d===load_req.src0_row_addr_q,"load.src0_row_addr_q");
        check(load_rsp.write_mask.src1_addr_q
          ? load_rsp.src1_addr_d===load_reference.src1_addr_d
          : load_reference.src1_addr_d===load_req.src1_addr_q,"load.src1_addr_q");
        check(load_rsp.write_mask.src1_row_addr_q
          ? load_rsp.src1_row_addr_d===load_reference.src1_row_addr_d
          : load_reference.src1_row_addr_d===load_req.src1_row_addr_q,"load.src1_row_addr_q");
        check(load_rsp.write_mask.src2_addr_q
          ? load_rsp.src2_addr_d===load_reference.src2_addr_d
          : load_reference.src2_addr_d===load_req.src2_addr_q,"load.src2_addr_q");
        check(load_rsp.fault_addr_d===load_reference.fault_addr_d,"load.fault_addr_d");
        check(load_rsp.state_d===load_reference.state_d,"load.state_d");
        check(load_rsp.status_d===load_reference.status_d,"load.status_d");
        check(compute_rsp.write_mask.current_dst_addr_q
          ? compute_rsp.current_dst_addr_d===compute_reference.current_dst_addr_d
          : compute_reference.current_dst_addr_d===compute_req.current_dst_addr_q,"compute.current_dst_addr_q");
        check(compute_rsp.write_mask.fp_row_max_q
          ? compute_rsp.fp_row_max_d===compute_reference.fp_row_max_d
          : compute_reference.fp_row_max_d===compute_req.fp_row_max_q,"compute.fp_row_max_q");
        check(compute_rsp.write_mask.fp_src0_q
          ? compute_rsp.fp_src0_d===compute_reference.fp_src0_d
          : compute_reference.fp_src0_d===compute_req.fp_src0_q,"compute.fp_src0_q");
        check(compute_rsp.write_mask.fp_src1_q
          ? compute_rsp.fp_src1_d===compute_reference.fp_src1_d
          : compute_reference.fp_src1_d===compute_req.fp_src1_q,"compute.fp_src1_q");
        check(compute_rsp.write_mask.fp_src2_q
          ? compute_rsp.fp_src2_d===compute_reference.fp_src2_d
          : compute_reference.fp_src2_d===compute_req.fp_src2_q,"compute.fp_src2_q");
        check(compute_rsp.write_mask.fp_tmp0_q
          ? compute_rsp.fp_tmp0_d===compute_reference.fp_tmp0_d
          : compute_reference.fp_tmp0_d===compute_req.fp_tmp0_q,"compute.fp_tmp0_q");
        check(compute_rsp.write_mask.math_action_q
          ? compute_rsp.math_action_d===compute_reference.math_action_d
          : compute_reference.math_action_d===compute_req.math_action_q,"compute.math_action_q");
        check(compute_rsp.write_mask.math_force_zero_q
          ? compute_rsp.math_force_zero_d===compute_reference.math_force_zero_d
          : compute_reference.math_force_zero_d===compute_req.math_force_zero_q,"compute.math_force_zero_q");
        check(compute_rsp.write_mask.phase_q
          ? compute_rsp.phase_d===compute_reference.phase_d
          : compute_reference.phase_d===compute_req.phase_q,"compute.phase_q");
        check(compute_rsp.write_mask.qexponent_q
          ? compute_rsp.qexponent_d===compute_reference.qexponent_d
          : compute_reference.qexponent_d===compute_req.qexponent_q,"compute.qexponent_q");
        check(compute_rsp.write_mask.qhigh_q
          ? compute_rsp.qhigh_d===compute_reference.qhigh_d
          : compute_reference.qhigh_d===compute_req.qhigh_q,"compute.qhigh_q");
        check(compute_rsp.write_mask.qhigh_increment_q
          ? compute_rsp.qhigh_increment_d===compute_reference.qhigh_increment_d
          : compute_reference.qhigh_increment_d===compute_req.qhigh_increment_q,"compute.qhigh_increment_q");
        check(compute_rsp.write_mask.qleft_q
          ? compute_rsp.qleft_d===compute_reference.qleft_d
          : compute_reference.qleft_d===compute_req.qleft_q,"compute.qleft_q");
        check(compute_rsp.write_mask.qmax_q
          ? compute_rsp.qmax_d===compute_reference.qmax_d
          : compute_reference.qmax_d===compute_req.qmax_q,"compute.qmax_q");
        check(compute_rsp.write_mask.qmin_q
          ? compute_rsp.qmin_d===compute_reference.qmin_d
          : compute_reference.qmin_d===compute_req.qmin_q,"compute.qmin_q");
        check(compute_rsp.write_mask.qoffset_q
          ? compute_rsp.qoffset_d===compute_reference.qoffset_d
          : compute_reference.qoffset_d===compute_req.qoffset_q,"compute.qoffset_q");
        check(compute_rsp.write_mask.qoutput_q
          ? compute_rsp.qoutput_d===compute_reference.qoutput_d
          : compute_reference.qoutput_d===compute_req.qoutput_q,"compute.qoutput_q");
        check(compute_rsp.write_mask.qraw_q
          ? compute_rsp.qraw_d===compute_reference.qraw_d
          : compute_reference.qraw_d===compute_req.qraw_q,"compute.qraw_q");
        check(compute_rsp.write_mask.qright_q
          ? compute_rsp.qright_d===compute_reference.qright_d
          : compute_reference.qright_d===compute_req.qright_q,"compute.qright_q");
        check(compute_rsp.write_mask.qstep_q
          ? compute_rsp.qstep_d===compute_reference.qstep_d
          : compute_reference.qstep_d===compute_req.qstep_q,"compute.qstep_q");
        check(compute_rsp.write_mask.qvalue0_q
          ? compute_rsp.qvalue0_d===compute_reference.qvalue0_d
          : compute_reference.qvalue0_d===compute_req.qvalue0_q,"compute.qvalue0_q");
        check(compute_rsp.write_mask.qvalue1_q
          ? compute_rsp.qvalue1_d===compute_reference.qvalue1_d
          : compute_reference.qvalue1_d===compute_req.qvalue1_q,"compute.qvalue1_q");
        check(compute_rsp.write_mask.result_q
          ? compute_rsp.result_d===compute_reference.result_d
          : compute_reference.result_d===compute_req.result_q,"compute.result_q");
        check(compute_rsp.write_mask.slice_total_count_q
          ? compute_rsp.slice_total_count_d===compute_reference.slice_total_count_d
          : compute_reference.slice_total_count_d===compute_req.slice_total_count_q,"compute.slice_total_count_q");
        check(compute_rsp.write_mask.stat_argmax_index_q
          ? compute_rsp.stat_argmax_index_d===compute_reference.stat_argmax_index_d
          : compute_reference.stat_argmax_index_d===compute_req.stat_argmax_index_q,"compute.stat_argmax_index_q");
        check(compute_rsp.write_mask.stat_max_q
          ? compute_rsp.stat_max_d===compute_reference.stat_max_d
          : compute_reference.stat_max_d===compute_req.stat_max_q,"compute.stat_max_q");
        check(compute_rsp.write_mask.stat_square_q
          ? compute_rsp.stat_square_d===compute_reference.stat_square_d
          : compute_reference.stat_square_d===compute_req.stat_square_q,"compute.stat_square_q");
        check(compute_rsp.write_mask.stat_square_last_q
          ? compute_rsp.stat_square_last_d===compute_reference.stat_square_last_d
          : compute_reference.stat_square_last_d===compute_req.stat_square_last_q,"compute.stat_square_last_q");
        check(compute_rsp.write_mask.stat_square_overflow_mode_q
          ? compute_rsp.stat_square_overflow_mode_d===compute_reference.stat_square_overflow_mode_d
          : compute_reference.stat_square_overflow_mode_d===compute_req.stat_square_overflow_mode_q,"compute.stat_square_overflow_mode_q");
        check(compute_rsp.write_mask.stat_sum_q
          ? compute_rsp.stat_sum_d===compute_reference.stat_sum_d
          : compute_reference.stat_sum_d===compute_req.stat_sum_q,"compute.stat_sum_q");
        check(compute_rsp.write_mask.stat_sumsq_q
          ? compute_rsp.stat_sumsq_d===compute_reference.stat_sumsq_d
          : compute_reference.stat_sumsq_d===compute_req.stat_sumsq_q,"compute.stat_sumsq_q");
        check(compute_rsp.write_mask.stat_sumsq_overflow_q
          ? compute_rsp.stat_sumsq_overflow_d===compute_reference.stat_sumsq_overflow_d
          : compute_reference.stat_sumsq_overflow_d===compute_req.stat_sumsq_overflow_q,"compute.stat_sumsq_overflow_q");
        check(compute_rsp.fault_addr_d===compute_reference.fault_addr_d,"compute.fault_addr_d");
        check(compute_rsp.state_d===compute_reference.state_d,"compute.state_d");
        check(compute_rsp.status_d===compute_reference.status_d,"compute.status_d");
        for(integer index=0;index<4;index++)
        check(math_rsp.write_mask.fp_lane_sum_q[index]
          ? math_rsp.fp_lane_sum_d[index]===math_reference.fp_lane_sum_d[index]
          : math_reference.fp_lane_sum_d[index]===math_req.fp_lane_sum_q[index],"math.fp_lane_sum_q");
        for(integer index=0;index<7;index++)
        check(math_rsp.write_mask.qact_lut_cache_key_q[index]
          ? math_rsp.qact_lut_cache_key_d[index]===math_reference.qact_lut_cache_key_d[index]
          : math_reference.qact_lut_cache_key_d[index]===math_req.qact_lut_cache_key_q[index],"math.qact_lut_cache_key_q");
        check(math_rsp.write_mask.col_q
          ? math_rsp.col_d===math_reference.col_d
          : math_reference.col_d===math_req.col_q,"math.col_q");
        check(math_rsp.write_mask.f2i_dst_addr_q
          ? math_rsp.f2i_dst_addr_d===math_reference.f2i_dst_addr_d
          : math_reference.f2i_dst_addr_d===math_req.f2i_dst_addr_q,"math.f2i_dst_addr_q");
        check(math_rsp.write_mask.f2i_dst_dtype_q
          ? math_rsp.f2i_dst_dtype_d===math_reference.f2i_dst_dtype_d
          : math_reference.f2i_dst_dtype_d===math_req.f2i_dst_dtype_q,"math.f2i_dst_dtype_q");
        check(math_rsp.write_mask.f2i_overflow_mode_q
          ? math_rsp.f2i_overflow_mode_d===math_reference.f2i_overflow_mode_d
          : math_reference.f2i_overflow_mode_d===math_req.f2i_overflow_mode_q,"math.f2i_overflow_mode_q");
        check(math_rsp.write_mask.f2i_phase_q
          ? math_rsp.f2i_phase_d===math_reference.f2i_phase_d
          : math_reference.f2i_phase_d===math_req.f2i_phase_q,"math.f2i_phase_q");
        check(math_rsp.write_mask.fp_active_inverse_q
          ? math_rsp.fp_active_inverse_d===math_reference.fp_active_inverse_d
          : math_reference.fp_active_inverse_d===math_req.fp_active_inverse_q,"math.fp_active_inverse_q");
        check(math_rsp.write_mask.fp_row_inverse_q
          ? math_rsp.fp_row_inverse_d===math_reference.fp_row_inverse_d
          : math_reference.fp_row_inverse_d===math_req.fp_row_inverse_q,"math.fp_row_inverse_q");
        check(math_rsp.write_mask.fp_row_invstd_q
          ? math_rsp.fp_row_invstd_d===math_reference.fp_row_invstd_d
          : math_reference.fp_row_invstd_d===math_req.fp_row_invstd_q,"math.fp_row_invstd_q");
        check(math_rsp.write_mask.fp_row_max_q
          ? math_rsp.fp_row_max_d===math_reference.fp_row_max_d
          : math_reference.fp_row_max_d===math_req.fp_row_max_q,"math.fp_row_max_q");
        check(math_rsp.write_mask.fp_row_mean_q
          ? math_rsp.fp_row_mean_d===math_reference.fp_row_mean_d
          : math_reference.fp_row_mean_d===math_req.fp_row_mean_q,"math.fp_row_mean_q");
        check(math_rsp.write_mask.fp_row_sum_q
          ? math_rsp.fp_row_sum_d===math_reference.fp_row_sum_d
          : math_reference.fp_row_sum_d===math_req.fp_row_sum_q,"math.fp_row_sum_q");
        check(math_rsp.write_mask.fp_row_sumsq_q
          ? math_rsp.fp_row_sumsq_d===math_reference.fp_row_sumsq_d
          : math_reference.fp_row_sumsq_d===math_req.fp_row_sumsq_q,"math.fp_row_sumsq_q");
        check(math_rsp.write_mask.fp_src0_q
          ? math_rsp.fp_src0_d===math_reference.fp_src0_d
          : math_reference.fp_src0_d===math_req.fp_src0_q,"math.fp_src0_q");
        check(math_rsp.write_mask.fp_src1_q
          ? math_rsp.fp_src1_d===math_reference.fp_src1_d
          : math_reference.fp_src1_d===math_req.fp_src1_q,"math.fp_src1_q");
        check(math_rsp.write_mask.fp_src2_q
          ? math_rsp.fp_src2_d===math_reference.fp_src2_d
          : math_reference.fp_src2_d===math_req.fp_src2_q,"math.fp_src2_q");
        check(math_rsp.write_mask.fp_tmp0_q
          ? math_rsp.fp_tmp0_d===math_reference.fp_tmp0_d
          : math_reference.fp_tmp0_d===math_req.fp_tmp0_q,"math.fp_tmp0_q");
        check(math_rsp.write_mask.fp_tmp1_q
          ? math_rsp.fp_tmp1_d===math_reference.fp_tmp1_d
          : math_reference.fp_tmp1_d===math_req.fp_tmp1_q,"math.fp_tmp1_q");
        check(math_rsp.write_mask.fp_tmp2_q
          ? math_rsp.fp_tmp2_d===math_reference.fp_tmp2_d
          : math_reference.fp_tmp2_d===math_req.fp_tmp2_q,"math.fp_tmp2_q");
        check(math_rsp.write_mask.math_action_q
          ? math_rsp.math_action_d===math_reference.math_action_d
          : math_reference.math_action_d===math_req.math_action_q,"math.math_action_q");
        check(math_rsp.write_mask.math_force_zero_q
          ? math_rsp.math_force_zero_d===math_reference.math_force_zero_d
          : math_reference.math_force_zero_d===math_req.math_force_zero_q,"math.math_force_zero_q");
        check(math_rsp.write_mask.phase_q
          ? math_rsp.phase_d===math_reference.phase_d
          : math_reference.phase_d===math_req.phase_q,"math.phase_q");
        check(math_rsp.write_mask.qact_lut_build_active_q
          ? math_rsp.qact_lut_build_active_d===math_reference.qact_lut_build_active_d
          : math_reference.qact_lut_build_active_d===math_req.qact_lut_build_active_q,"math.qact_lut_build_active_q");
        check(math_rsp.write_mask.qact_lut_build_index_q
          ? math_rsp.qact_lut_build_index_d===math_reference.qact_lut_build_index_d
          : math_reference.qact_lut_build_index_d===math_req.qact_lut_build_index_q,"math.qact_lut_build_index_q");
        check(math_rsp.write_mask.qact_lut_cache_params_addr_q
          ? math_rsp.qact_lut_cache_params_addr_d===math_reference.qact_lut_cache_params_addr_d
          : math_reference.qact_lut_cache_params_addr_d===math_req.qact_lut_cache_params_addr_q,"math.qact_lut_cache_params_addr_q");
        check(math_rsp.write_mask.qact_lut_cache_valid_q
          ? math_rsp.qact_lut_cache_valid_d===math_reference.qact_lut_cache_valid_d
          : math_reference.qact_lut_cache_valid_d===math_req.qact_lut_cache_valid_q,"math.qact_lut_cache_valid_q");
        check(math_rsp.write_mask.qfp32_recip_scale_q
          ? math_rsp.qfp32_recip_scale_d===math_reference.qfp32_recip_scale_d
          : math_reference.qfp32_recip_scale_d===math_req.qfp32_recip_scale_q,"math.qfp32_recip_scale_q");
        check(math_rsp.write_mask.result_q
          ? math_rsp.result_d===math_reference.result_d
          : math_reference.result_d===math_req.result_q,"math.result_q");
        check(math_rsp.write_mask.slice_output_count_q
          ? math_rsp.slice_output_count_d===math_reference.slice_output_count_d
          : math_reference.slice_output_count_d===math_req.slice_output_count_q,"math.slice_output_count_q");
        check(math_rsp.write_mask.slice_phase_count_q
          ? math_rsp.slice_phase_count_d===math_reference.slice_phase_count_d
          : math_reference.slice_phase_count_d===math_req.slice_phase_count_q,"math.slice_phase_count_q");
        check(math_rsp.write_mask.slice_phase_q
          ? math_rsp.slice_phase_d===math_reference.slice_phase_d
          : math_reference.slice_phase_d===math_req.slice_phase_q,"math.slice_phase_q");
        check(math_rsp.write_mask.valid_seen_q
          ? math_rsp.valid_seen_d===math_reference.valid_seen_d
          : math_reference.valid_seen_d===math_req.valid_seen_q,"math.valid_seen_q");
        check(math_rsp.fault_addr_d===math_reference.fault_addr_d,"math.fault_addr_d");
        check(math_rsp.qact_lut_store_d===math_reference.qact_lut_store_d,"math.qact_lut_store_d");
        check(math_rsp.qact_lut_store_index_d===math_reference.qact_lut_store_index_d,"math.qact_lut_store_index_d");
        check(math_rsp.qact_lut_store_value_d===math_reference.qact_lut_store_value_d,"math.qact_lut_store_value_d");
        check(math_rsp.state_d===math_reference.state_d,"math.state_d");
        check(math_rsp.status_d===math_reference.status_d,"math.status_d");
        for(integer index=0;index<4;index++)
        check(retire_rsp.write_mask.fp_lane_sum_q[index]
          ? retire_rsp.fp_lane_sum_d[index]===retire_reference.fp_lane_sum_d[index]
          : retire_reference.fp_lane_sum_d[index]===retire_req.fp_lane_sum_q[index],"retire.fp_lane_sum_q");
        check(retire_rsp.write_mask.causal_query_position_q
          ? retire_rsp.causal_query_position_d===retire_reference.causal_query_position_d
          : retire_reference.causal_query_position_d===retire_req.causal_query_position_q,"retire.causal_query_position_q");
        check(retire_rsp.write_mask.col_q
          ? retire_rsp.col_d===retire_reference.col_d
          : retire_reference.col_d===retire_req.col_q,"retire.col_q");
        check(retire_rsp.write_mask.current_dst_addr_q
          ? retire_rsp.current_dst_addr_d===retire_reference.current_dst_addr_d
          : retire_reference.current_dst_addr_d===retire_req.current_dst_addr_q,"retire.current_dst_addr_q");
        check(retire_rsp.write_mask.dst_row_addr_q
          ? retire_rsp.dst_row_addr_d===retire_reference.dst_row_addr_d
          : retire_reference.dst_row_addr_d===retire_req.dst_row_addr_q,"retire.dst_row_addr_q");
        check(retire_rsp.write_mask.fp_row_sum_q
          ? retire_rsp.fp_row_sum_d===retire_reference.fp_row_sum_d
          : retire_reference.fp_row_sum_d===retire_req.fp_row_sum_q,"retire.fp_row_sum_q");
        check(retire_rsp.write_mask.fp_tmp2_q
          ? retire_rsp.fp_tmp2_d===retire_reference.fp_tmp2_d
          : retire_reference.fp_tmp2_d===retire_req.fp_tmp2_q,"retire.fp_tmp2_q");
        check(retire_rsp.write_mask.int4_low_result_q
          ? retire_rsp.int4_low_result_d===retire_reference.int4_low_result_d
          : retire_reference.int4_low_result_d===retire_req.int4_low_result_q,"retire.int4_low_result_q");
        check(retire_rsp.write_mask.mask_row_addr_q
          ? retire_rsp.mask_row_addr_d===retire_reference.mask_row_addr_d
          : retire_reference.mask_row_addr_d===retire_req.mask_row_addr_q,"retire.mask_row_addr_q");
        check(retire_rsp.write_mask.math_action_q
          ? retire_rsp.math_action_d===retire_reference.math_action_d
          : retire_reference.math_action_d===retire_req.math_action_q,"retire.math_action_q");
        check(retire_rsp.write_mask.norm_source_cache_valid_q
          ? retire_rsp.norm_source_cache_valid_d===retire_reference.norm_source_cache_valid_d
          : retire_reference.norm_source_cache_valid_d===retire_req.norm_source_cache_valid_q,"retire.norm_source_cache_valid_q");
        check(retire_rsp.write_mask.phase_q
          ? retire_rsp.phase_d===retire_reference.phase_d
          : retire_reference.phase_d===retire_req.phase_q,"retire.phase_q");
        check(retire_rsp.write_mask.progress_q
          ? retire_rsp.progress_d===retire_reference.progress_d
          : retire_reference.progress_d===retire_req.progress_q,"retire.progress_q");
        check(retire_rsp.write_mask.result_q
          ? retire_rsp.result_d===retire_reference.result_d
          : retire_reference.result_d===retire_req.result_q,"retire.result_q");
        check(retire_rsp.write_mask.rope_completed_q
          ? retire_rsp.rope_completed_d===retire_reference.rope_completed_d
          : retire_reference.rope_completed_d===retire_req.rope_completed_q,"retire.rope_completed_q");
        check(retire_rsp.write_mask.rope_write_second_q
          ? retire_rsp.rope_write_second_d===retire_reference.rope_write_second_d
          : retire_reference.rope_write_second_d===retire_req.rope_write_second_q,"retire.rope_write_second_q");
        check(retire_rsp.write_mask.row_q
          ? retire_rsp.row_d===retire_reference.row_d
          : retire_reference.row_d===retire_req.row_q,"retire.row_q");
        check(retire_rsp.write_mask.slice_active_q
          ? retire_rsp.slice_active_d===retire_reference.slice_active_d
          : retire_reference.slice_active_d===retire_req.slice_active_q,"retire.slice_active_q");
        check(retire_rsp.write_mask.slice_output_count_q
          ? retire_rsp.slice_output_count_d===retire_reference.slice_output_count_d
          : retire_reference.slice_output_count_d===retire_req.slice_output_count_q,"retire.slice_output_count_q");
        check(retire_rsp.write_mask.slice_phase_count_q
          ? retire_rsp.slice_phase_count_d===retire_reference.slice_phase_count_d
          : retire_reference.slice_phase_count_d===retire_req.slice_phase_count_q,"retire.slice_phase_count_q");
        check(retire_rsp.write_mask.slice_phase_q
          ? retire_rsp.slice_phase_d===retire_reference.slice_phase_d
          : retire_reference.slice_phase_d===retire_req.slice_phase_q,"retire.slice_phase_q");
        check(retire_rsp.write_mask.slice_total_count_q
          ? retire_rsp.slice_total_count_d===retire_reference.slice_total_count_d
          : retire_reference.slice_total_count_d===retire_req.slice_total_count_q,"retire.slice_total_count_q");
        check(retire_rsp.write_mask.src0_row_addr_q
          ? retire_rsp.src0_row_addr_d===retire_reference.src0_row_addr_d
          : retire_reference.src0_row_addr_d===retire_req.src0_row_addr_q,"retire.src0_row_addr_q");
        check(retire_rsp.write_mask.src1_row_addr_q
          ? retire_rsp.src1_row_addr_d===retire_reference.src1_row_addr_d
          : retire_reference.src1_row_addr_d===retire_req.src1_row_addr_q,"retire.src1_row_addr_q");
        check(retire_rsp.write_mask.src2_row_addr_q
          ? retire_rsp.src2_row_addr_d===retire_reference.src2_row_addr_d
          : retire_reference.src2_row_addr_d===retire_req.src2_row_addr_q,"retire.src2_row_addr_q");
        check(retire_rsp.write_mask.stat_dst_addr_q
          ? retire_rsp.stat_dst_addr_d===retire_reference.stat_dst_addr_d
          : retire_reference.stat_dst_addr_d===retire_req.stat_dst_addr_q,"retire.stat_dst_addr_q");
        check(retire_rsp.write_mask.valid_length_row_addr_q
          ? retire_rsp.valid_length_row_addr_d===retire_reference.valid_length_row_addr_d
          : retire_reference.valid_length_row_addr_d===retire_req.valid_length_row_addr_q,"retire.valid_length_row_addr_q");
        check(retire_rsp.fault_addr_d===retire_reference.fault_addr_d,"retire.fault_addr_d");
        check(retire_rsp.state_d===retire_reference.state_d,"retire.state_d");
        check(retire_rsp.status_d===retire_reference.status_d,"retire.status_d");
      end
    end
    $display("COMPLEX_FIELD_WRITE_CONTRACT_PASS checks=%0d requests=%0d",checks,256*64*5);
    $finish;
  end
endmodule
