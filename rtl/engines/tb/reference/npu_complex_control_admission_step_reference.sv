// 任务接收、描述符/分片校验、量化参数和行初始化。纯组合阶段，不增加请求延迟或寄存级。
module npu_complex_control_admission_step_reference (
  input npu_complex_control_step_pkg::complex_admission_step_req_t req_i,
  output npu_complex_control_step_pkg::complex_admission_step_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_complex_controller_pkg::*;
  import npu_complex_control_step_pkg::*;
  always_comb begin
    rsp_o.write_mask = '0; // 对照实现只验证旧数据/控制合同，不生成写事件。
    rsp_o.math_action_d = req_i.math_action_q;
    rsp_o.state_d = req_i.state_q;
    rsp_o.math_force_zero_d = req_i.math_force_zero_q;
    rsp_o.status_d = NPU_STATUS_SUCCESS;
    rsp_o.fault_addr_d = 48'd0;
    rsp_o.row_d = req_i.row_q;
    rsp_o.col_d = req_i.col_q;
    rsp_o.src0_row_addr_d = req_i.src0_row_addr_q;
    rsp_o.src1_row_addr_d = req_i.src1_row_addr_q;
    rsp_o.src2_row_addr_d = req_i.src2_row_addr_q;
    rsp_o.dst_row_addr_d = req_i.dst_row_addr_q;
    rsp_o.mask_row_addr_d = req_i.mask_row_addr_q;
    rsp_o.valid_length_row_addr_d = req_i.valid_length_row_addr_q;
    rsp_o.causal_query_position_d = req_i.causal_query_position_q;
    rsp_o.stat_dst_addr_d = req_i.stat_dst_addr_q;
    rsp_o.phase_d = req_i.phase_q;
    rsp_o.progress_d = req_i.progress_q;
    rsp_o.qparam_index_d = req_i.qparam_index_q;
    rsp_o.qparam_addr_d = req_i.qparam_addr_q;
    rsp_o.qact_lut_build_active_d = req_i.qact_lut_build_active_q;
    rsp_o.qact_lut_build_index_d = req_i.qact_lut_build_index_q;
    rsp_o.qact_lut_preload_word_d = req_i.qact_lut_preload_word_q;
    rsp_o.qact_lut_preload_outstanding_d = req_i.qact_lut_preload_outstanding_q;
    rsp_o.qact_lut_cache_valid_d = req_i.qact_lut_cache_valid_q;
    rsp_o.qact_lut_cache_params_addr_d = req_i.qact_lut_cache_params_addr_q;
    for (int index = 0; index < 7; index++)
      rsp_o.qact_lut_cache_key_d[index] = req_i.qact_lut_cache_key_q[index];
    rsp_o.current_valid_length_addr_d = req_i.current_valid_length_addr_q;
    rsp_o.desc_d = req_i.desc_q;
    rsp_o.opcode_d = req_i.opcode_q;
    for (int index = 0; index < 16; index++) rsp_o.qparam_d[index] = $signed(req_i.qparam_q[index]);
    rsp_o.valid_seen_d = req_i.valid_seen_q;
    rsp_o.stat_sum_d = req_i.stat_sum_q;
    rsp_o.stat_sumsq_d = req_i.stat_sumsq_q;
    rsp_o.stat_max_d = req_i.stat_max_q;
    rsp_o.stat_argmax_index_d = req_i.stat_argmax_index_q;
    rsp_o.stat_sumsq_overflow_d = req_i.stat_sumsq_overflow_q;
    rsp_o.fp_row_sum_d = req_i.fp_row_sum_q;
    rsp_o.fp_row_sumsq_d = req_i.fp_row_sumsq_q;
    for (int index = 0; index < 4; index++) rsp_o.fp_lane_sum_d[index] = req_i.fp_lane_sum_q[index];
    rsp_o.fp_row_max_d = req_i.fp_row_max_q;
    rsp_o.fp_row_mean_d = req_i.fp_row_mean_q;
    rsp_o.fp_row_invstd_d = req_i.fp_row_invstd_q;
    rsp_o.fp_row_inverse_d = req_i.fp_row_inverse_q;
    rsp_o.slice_active_d = req_i.slice_active_q;
    rsp_o.slice_opcode_d = req_i.slice_opcode_q;
    rsp_o.slice_function_d = req_i.slice_function_q;
    rsp_o.slice_dtype_tuple_d = req_i.slice_dtype_tuple_q;
    rsp_o.slice_argmax_fp32_d = req_i.slice_argmax_fp32_q;
    rsp_o.slice_argmax_tiled_c_d = req_i.slice_argmax_tiled_c_q;
    rsp_o.slice_qparams_addr_d = req_i.slice_qparams_addr_q;
    rsp_o.slice_phase_d = req_i.slice_phase_q;
    rsp_o.slice_total_count_d = req_i.slice_total_count_q;
    rsp_o.slice_phase_count_d = req_i.slice_phase_count_q;
    rsp_o.slice_output_count_d = req_i.slice_output_count_q;
    rsp_o.norm_source_cache_valid_d = req_i.norm_source_cache_valid_q;
    rsp_o.fp_src0_d = req_i.fp_src0_q;
    rsp_o.fp_src1_d = req_i.fp_src1_q;
    rsp_o.fp_src2_d = req_i.fp_src2_q;
    rsp_o.fp_active_inverse_d = req_i.fp_active_inverse_q;
    rsp_o.fp_tmp0_d = req_i.fp_tmp0_q;
    rsp_o.fp_tmp1_d = req_i.fp_tmp1_q;
    rsp_o.fp_tmp2_d = req_i.fp_tmp2_q;
    rsp_o.row_key_length_d = req_i.row_key_length_q;
    rsp_o.rope_loading_done_d = req_i.rope_loading_done_q;
    rsp_o.rope_enqueue_pending_d = req_i.rope_enqueue_pending_q;
    rsp_o.rope_submitted_d = req_i.rope_submitted_q;
    rsp_o.rope_completed_d = req_i.rope_completed_q;
    case (req_i.state_q)
        ST_IDLE: begin
          rsp_o.status_d = NPU_STATUS_SUCCESS;
          rsp_o.fault_addr_d = 48'd0;
          rsp_o.progress_d = '0;
          if (req_i.task_valid_i) begin
            rsp_o.desc_d = req_i.desc_i;
            rsp_o.opcode_d = req_i.opcode_i;
            rsp_o.state_d = ST_CHECK;
          end
        end

        ST_CHECK: begin
          if (req_i.validation_rsp.fail) begin
            rsp_o.status_d = req_i.validation_rsp.status;
            rsp_o.fault_addr_d = req_i.validation_rsp.fault_addr;
            rsp_o.state_d = ST_DONE;
          end else begin
            rsp_o.state_d = ST_CHECK_FUNCTION;
          end
        end

        ST_CHECK_FUNCTION: begin
          if (req_i.validation_rsp.fail) begin
            rsp_o.status_d = req_i.validation_rsp.status;
            rsp_o.fault_addr_d = req_i.validation_rsp.fault_addr;
            rsp_o.state_d = ST_DONE;
          end else begin
            rsp_o.state_d = ST_CHECK_MISC;
          end
        end

        ST_CHECK_MISC: begin
          if (req_i.validation_rsp.fail) begin
            rsp_o.status_d = req_i.validation_rsp.status;
            rsp_o.fault_addr_d = req_i.validation_rsp.fault_addr;
            rsp_o.state_d = ST_DONE;
          end else begin
            rsp_o.state_d = ST_CHECK_ADDR;
          end
        end

        ST_CHECK_ADDR: begin
          if (req_i.validation_rsp.fail) begin
            rsp_o.status_d = req_i.validation_rsp.status;
            rsp_o.fault_addr_d = req_i.validation_rsp.fault_addr;
            rsp_o.state_d = ST_DONE;
          end else begin
            rsp_o.state_d = ST_CHECK_MODE;
          end
        end

        ST_CHECK_MODE: begin
          if (req_i.validation_rsp.fail) begin
            rsp_o.status_d = req_i.validation_rsp.status;
            rsp_o.fault_addr_d = req_i.validation_rsp.fault_addr;
            rsp_o.state_d = ST_DONE;
          end else begin
            rsp_o.state_d = ST_CHECK_SLICE;
          end
        end

        ST_CHECK_SLICE: begin
          // Initialize task-local iterators in their own validation stage.
          // Invalid/empty commands never observe these payload registers, so
          // making the load unconditional removes descriptor predicates from
          // the row/address register enable cones.
          rsp_o.row_d = '0;
          rsp_o.col_d = '0;
          rsp_o.src0_row_addr_d = {1'b0, req_i.desc_fields.src0_base[19:0]};
          rsp_o.src1_row_addr_d = {1'b0, req_i.desc_fields.src1_base[19:0]};
          rsp_o.src2_row_addr_d = {1'b0, req_i.desc_fields.src2_base[19:0]};
          rsp_o.dst_row_addr_d = {1'b0, req_i.desc_fields.dst_base[19:0]};
          rsp_o.mask_row_addr_d = {1'b0, req_i.desc_fields.mask_base[19:0]};
          rsp_o.valid_length_row_addr_d = {1'b0, req_i.desc_fields.valid_length_base[19:0]};
          rsp_o.causal_query_position_d = req_i.desc_fields.query_position_base;
          rsp_o.stat_dst_addr_d = {1'b0, req_i.desc_fields.dst_base[19:0]};
          if (req_i.desc_q[16'hac * 8 + 3 +: 5] != 0 ||
                   req_i.desc_fields.slice_role > SLICE_OUTPUT_FINAL ||
                   (req_i.slice_mode && req_i.desc_fields.rows != 1) ||
                   (req_i.slice_mode &&
                   !req_i.generic_softmax_mode &&
                   req_i.opcode_q != NPU_COMPLEX_NORM &&
                    !req_i.generic_stat_mode &&
                    req_i.opcode_q != NPU_COMPLEX_ARGMAX) ||
                   (req_i.slice_mode && req_i.generic_softmax_mode &&
                    !req_i.qparam_mode) ||
                   (req_i.slice_mode && req_i.opcode_q == NPU_COMPLEX_NORM &&
                    !(req_i.qparam_mode || req_i.raw_fp32_norm)) ||
                   ((req_i.generic_stat_mode ||
                     req_i.opcode_q == NPU_COMPLEX_ARGMAX) &&
                    req_i.desc_fields.slice_role > SLICE_REDUCE0_FINAL) ||
                   (req_i.opcode_q == NPU_COMPLEX_NORM &&
                    req_i.desc_fields.function_mode == 6 &&
                    (req_i.desc_fields.slice_role == SLICE_REDUCE1_PARTIAL ||
                     req_i.desc_fields.slice_role == SLICE_REDUCE1_FINAL)))
            begin rsp_o.status_d = NPU_STATUS_BAD_DESC; rsp_o.fault_addr_d = 48'd0; rsp_o.state_d = ST_DONE; end
          else if ((req_i.desc_fields.slice_role == SLICE_SINGLE && req_i.slice_active_q) ||
                   (req_i.slice_mode && req_i.slice_active_q &&
                    (req_i.slice_opcode_q != req_i.opcode_q ||
                     req_i.slice_function_q != req_i.desc_fields.function_mode ||
                     req_i.slice_dtype_tuple_q !=
                       {req_i.src0_dtype, req_i.src1_dtype, req_i.src2_dtype, req_i.dst_dtype} ||
                     req_i.slice_argmax_fp32_q != req_i.internal_fp32_enable ||
                     req_i.slice_argmax_tiled_c_q != req_i.matrix_tiled_c_input ||
                     req_i.slice_qparams_addr_q != req_i.desc_fields.qparams_base[19:0] ||
                     req_i.slice_role_phase != req_i.slice_phase_q)) ||
                   (req_i.slice_mode && !req_i.slice_active_q &&
                    req_i.slice_role_phase != SLICE_PHASE_REDUCE0))
            begin rsp_o.status_d = NPU_STATUS_BAD_DESC; rsp_o.fault_addr_d = 48'd0; rsp_o.state_d = ST_DONE; end
          else if (req_i.slice_mode && req_i.slice_role_phase == SLICE_PHASE_REDUCE0 &&
                   req_i.opcode_q != NPU_COMPLEX_ARGMAX &&
                   ((req_i.slice_active_q ? req_i.slice_total_count_q : 32'd0) >
                      32'd4096 - req_i.desc_fields.length ||
                    (!req_i.slice_role_final &&
                     (req_i.slice_active_q ? req_i.slice_total_count_q : 32'd0) +
                       req_i.desc_fields.length >= 32'd4096)))
            begin rsp_o.status_d = NPU_STATUS_BAD_SHAPE; rsp_o.fault_addr_d = 48'd0; rsp_o.state_d = ST_DONE; end
          else if (req_i.slice_mode && req_i.slice_role_phase == SLICE_PHASE_REDUCE1 &&
                   (req_i.slice_phase_count_q > req_i.slice_total_count_q ||
                    req_i.desc_fields.length > req_i.slice_total_count_q - req_i.slice_phase_count_q ||
                    (req_i.slice_role_final &&
                     req_i.slice_phase_count_q + req_i.desc_fields.length != req_i.slice_total_count_q) ||
                    (!req_i.slice_role_final &&
                     req_i.slice_phase_count_q + req_i.desc_fields.length >= req_i.slice_total_count_q)))
            begin rsp_o.status_d = NPU_STATUS_BAD_SHAPE; rsp_o.fault_addr_d = 48'd0; rsp_o.state_d = ST_DONE; end
          else if (req_i.slice_mode && req_i.slice_role_phase == SLICE_PHASE_OUTPUT &&
                   (req_i.slice_output_count_q > req_i.slice_total_count_q ||
                    req_i.desc_fields.length > req_i.slice_total_count_q - req_i.slice_output_count_q ||
                    (req_i.slice_role_final &&
                     req_i.slice_output_count_q + req_i.desc_fields.length != req_i.slice_total_count_q) ||
                    (!req_i.slice_role_final &&
                     req_i.slice_output_count_q + req_i.desc_fields.length >= req_i.slice_total_count_q)))
            begin rsp_o.status_d = NPU_STATUS_BAD_SHAPE; rsp_o.fault_addr_d = 48'd0; rsp_o.state_d = ST_DONE; end
          else if (req_i.desc_fields.rows == 0 || req_i.desc_fields.length == 0) begin
            rsp_o.status_d = NPU_STATUS_SUCCESS;
            rsp_o.state_d = ST_DONE;
          end else begin
            if (req_i.opcode_q == NPU_COMPLEX_ROPE) begin
              rsp_o.rope_loading_done_d = 1'b0;
              rsp_o.rope_enqueue_pending_d = 1'b0;
              rsp_o.rope_submitted_d = 32'd0;
              rsp_o.rope_completed_d = 32'd0;
            end
            if (req_i.slice_mode && !req_i.slice_active_q) begin
              rsp_o.slice_active_d = 1'b1;
              rsp_o.slice_opcode_d = req_i.opcode_q;
              rsp_o.slice_function_d = req_i.desc_fields.function_mode;
              rsp_o.slice_dtype_tuple_d =
                {req_i.src0_dtype, req_i.src1_dtype, req_i.src2_dtype, req_i.dst_dtype};
              rsp_o.slice_argmax_fp32_d = req_i.internal_fp32_enable;
              rsp_o.slice_argmax_tiled_c_d = req_i.matrix_tiled_c_input;
              rsp_o.slice_qparams_addr_d = req_i.desc_fields.qparams_base[19:0];
              rsp_o.slice_phase_d = SLICE_PHASE_REDUCE0;
              rsp_o.slice_total_count_d = 32'd0;
              rsp_o.slice_phase_count_d = 32'd0;
              rsp_o.slice_output_count_d = 32'd0;
              rsp_o.norm_source_cache_valid_d = 1'b0;
            end
            if (req_i.qparam_mode) begin
              rsp_o.qparam_index_d = 0;
              rsp_o.qparam_addr_d = {1'b0, req_i.desc_fields.qparams_base[19:0]};
              rsp_o.state_d = ST_QPARAM_REQ;
            end else begin
              rsp_o.row_d = 0;
      rsp_o.col_d = 0;
      rsp_o.src0_row_addr_d = {1'b0, req_i.desc_fields.src0_base[19:0]};
      rsp_o.src1_row_addr_d = {1'b0, req_i.desc_fields.src1_base[19:0]};
      rsp_o.src2_row_addr_d = {1'b0, req_i.desc_fields.src2_base[19:0]};
      rsp_o.dst_row_addr_d = {1'b0, req_i.desc_fields.dst_base[19:0]};
      rsp_o.mask_row_addr_d = {1'b0, req_i.desc_fields.mask_base[19:0]};
      rsp_o.valid_length_row_addr_d = {1'b0, req_i.desc_fields.valid_length_base[19:0]};
      rsp_o.causal_query_position_d = req_i.desc_fields.query_position_base;
      rsp_o.stat_dst_addr_d = {1'b0, req_i.desc_fields.dst_base[19:0]};
      rsp_o.state_d = ST_ROW_INIT;
            end
          end
        end

        ST_QPARAM_REQ:
          if (req_i.mem_req_ready_i)
            rsp_o.state_d = ST_QPARAM_RSP;

        ST_QPARAM_RSP:
          if (req_i.mem_rsp_valid_i) begin
            if (req_i.mem_rsp_status_i != 0)
              begin rsp_o.status_d = memory_status_to_task(req_i.mem_rsp_status_i); rsp_o.fault_addr_d = {27'd0, req_i.qparam_addr_q}; rsp_o.state_d = ST_DONE; end
            else begin
              rsp_o.qparam_d[req_i.qparam_index_q] = req_i.mem_rsp_element_i[31:0];
              if (req_i.qparam_index_q == 15)
                rsp_o.state_d = ST_QPARAM_CHECK;
              else begin
                rsp_o.qparam_index_d = req_i.qparam_index_q + 1'b1;
                rsp_o.qparam_addr_d = req_i.qparam_addr_q + 21'd4;
                rsp_o.state_d = ST_QPARAM_REQ;
              end
            end
          end

        ST_QPARAM_CHECK: begin
          // QPARAM validity controls only the next state/status. Iterators
          // are initialized regardless, cutting the wide QPARAM predicate
          // tree away from their D/reset pins.
          rsp_o.row_d = '0;
          rsp_o.col_d = '0;
          rsp_o.src0_row_addr_d = {1'b0, req_i.desc_fields.src0_base[19:0]};
          rsp_o.src1_row_addr_d = {1'b0, req_i.desc_fields.src1_base[19:0]};
          rsp_o.src2_row_addr_d = {1'b0, req_i.desc_fields.src2_base[19:0]};
          rsp_o.dst_row_addr_d = {1'b0, req_i.desc_fields.dst_base[19:0]};
          rsp_o.mask_row_addr_d = {1'b0, req_i.desc_fields.mask_base[19:0]};
          rsp_o.valid_length_row_addr_d = {1'b0, req_i.desc_fields.valid_length_base[19:0]};
          rsp_o.causal_query_position_d = req_i.desc_fields.query_position_base;
          rsp_o.stat_dst_addr_d = {1'b0, req_i.desc_fields.dst_base[19:0]};
          // Every format error in this state reports the QPARAM record base.
          // Preloading it is harmless on the valid path and removes the
          // large validation predicate from all 48 fault-address data bits.
          rsp_o.status_d = NPU_STATUS_BAD_DESC;
          rsp_o.fault_addr_d = {28'd0, req_i.desc_fields.qparams_base[19:0]};
          // Preload the first QACT micro-operation independently of the
          // parameter-validity decision.  On an invalid descriptor this
          // value is unobservable because the command goes directly to
          // ST_DONE; on a cache hit it is overwritten before use.  Keeping
          // the assignment outside the validation tree prevents hundreds
          // of QPARAM bits from feeding req_i.math_action_q's control pins.
          if (req_i.qact_mode) begin
            rsp_o.math_force_zero_d = 1'b0;
            rsp_o.math_action_d = MA_SRC0_I2F;
          end
          if (req_i.qact_mode)
            rsp_o.state_d = ST_QPARAM_CHECK_ACT;
          else if (req_i.qnorm_mode)
            rsp_o.state_d = ST_QPARAM_CHECK_NORM;
          else if (req_i.qadd_mode)
            rsp_o.state_d = ST_QPARAM_CHECK_ADD;
          else if (req_i.qmul_mode || req_i.qrequant_mode || req_i.qfp32_requant_mode ||
                   req_i.qsoftmax_mode) begin
            if (req_i.qparam_validation_fail) begin
              rsp_o.status_d = NPU_STATUS_BAD_DESC;
              rsp_o.fault_addr_d = {28'd0, req_i.desc_fields.qparams_base[19:0]};
              rsp_o.state_d = ST_DONE;
            end else if (req_i.qfp32_requant_mode) begin
              rsp_o.math_force_zero_d = 1'b0;
              rsp_o.math_action_d = MA_QFP32_RECIP_SCALE;
              rsp_o.state_d = ST_MATH_REQ;
            end else
              rsp_o.state_d = ST_ROW_INIT;
          end else
            rsp_o.state_d = ST_ROW_INIT;
        end

        ST_QPARAM_CHECK_ACT: begin
          rsp_o.status_d = NPU_STATUS_BAD_DESC;
          rsp_o.fault_addr_d = {28'd0, req_i.desc_fields.qparams_base[19:0]};
          if (req_i.qparam_validation_fail)
            rsp_o.state_d = ST_DONE;
          else
            rsp_o.state_d = ST_QPARAM_ACT_CACHE;
        end

        // Cache comparison is isolated from QACT record validation.  Both
        // paths already have their row/address payload initialized by the
        // dispatch state, so only the microcode launch decision remains.
        ST_QPARAM_ACT_CACHE: begin
          rsp_o.qact_lut_build_active_d = 1'b0;
          if (req_i.qact_lut_params &&
              !(req_i.qact_lut_cache_valid_q && req_i.qact_lut_cache_key_matches)) begin
            rsp_o.qact_lut_build_index_d = 8'd0;
            rsp_o.qact_lut_cache_valid_d = 1'b0;
            rsp_o.phase_d = PH_ELEMENT;
            if ($signed(req_i.qparam_q[7]) != 0) begin
              rsp_o.qact_lut_preload_word_d = 6'd0;
              rsp_o.qact_lut_preload_outstanding_d = 1'b0;
              rsp_o.state_d = ST_QACT_LUT_PRELOAD;
            end else begin
              rsp_o.qact_lut_build_active_d = 1'b1;
              rsp_o.state_d = ST_MATH_REQ;
            end
          end else
            rsp_o.state_d = ST_ROW_INIT;
        end

        ST_QACT_LUT_PRELOAD: begin
          if (req_i.mem_req_valid_o && req_i.mem_req_ready_i)
            rsp_o.qact_lut_preload_outstanding_d = 1'b1;
          if (req_i.mem_rsp_valid_i) begin
            rsp_o.qact_lut_preload_outstanding_d = 1'b0;
            if (req_i.mem_rsp_status_i != 0) begin
              rsp_o.status_d = memory_status_to_task(req_i.mem_rsp_status_i);
              rsp_o.fault_addr_d = {28'd0, req_i.qparam_q[7][19:0]} +
                             {40'd0, req_i.qact_lut_preload_word_q, 2'b00};
              rsp_o.state_d = ST_DONE;
            end else if (req_i.qact_lut_preload_word_q == 6'd63) begin
              rsp_o.qact_lut_cache_valid_d = 1'b1;
              rsp_o.qact_lut_cache_params_addr_d = req_i.desc_fields.qparams_base[19:0];
              for (int index = 0; index < 7; index++)
                rsp_o.qact_lut_cache_key_d[index] = $signed(req_i.qparam_q[index]);
              rsp_o.state_d = ST_ROW_INIT;
            end else begin
              rsp_o.qact_lut_preload_word_d = req_i.qact_lut_preload_word_q + 1'b1;
            end
          end
        end

        // QADD has a second, dtype-dependent group of range checks.  Isolate
        // it from the QPARAM format dispatcher so one QADD payload bit cannot
        // traverse every other format's selection/status mux in the same
        // cycle.
        ST_QPARAM_CHECK_ADD: begin
          rsp_o.status_d = NPU_STATUS_BAD_DESC;
          rsp_o.fault_addr_d = {28'd0, req_i.desc_fields.qparams_base[19:0]};
          if (req_i.qparam_validation_fail)
            begin rsp_o.status_d = NPU_STATUS_BAD_DESC; rsp_o.fault_addr_d = {28'd0, req_i.desc_fields.qparams_base[19:0]}; rsp_o.state_d = ST_DONE; end
          else
            rsp_o.state_d = ST_ROW_INIT;
        end

        // NORM has the only QPARAM checks controlled by req_i.desc_fields.function_mode.
        // Keeping them in a dedicated cycle prevents the function decoder
        // from crossing the validators for every other quantized operation.
        ST_QPARAM_CHECK_NORM: begin
          rsp_o.status_d = NPU_STATUS_BAD_DESC;
          rsp_o.fault_addr_d = {28'd0, req_i.desc_fields.qparams_base[19:0]};
          if (req_i.qparam_validation_fail)
            rsp_o.state_d = ST_DONE;
          else
            rsp_o.state_d = ST_ROW_INIT;
        end

        ST_ROW_INIT: begin
          rsp_o.col_d = 0;
          rsp_o.current_valid_length_addr_d =
            req_i.valid_length_row_addr_q;
          rsp_o.fp_src0_d = 32'd0;
          rsp_o.fp_src1_d = 32'd0;
          rsp_o.fp_src2_d = 32'd0;
          rsp_o.fp_tmp0_d = 32'd0;
          rsp_o.fp_tmp1_d = 32'd0;
          rsp_o.fp_tmp2_d = 32'd0;
          if (!req_i.slice_mode) begin
            rsp_o.valid_seen_d = 1'b0;
            rsp_o.stat_sum_d = 64'sd0;
            rsp_o.stat_sumsq_d = 64'sd0;
            rsp_o.stat_max_d = -64'sh3fff_ffff_ffff_ffff;
            rsp_o.stat_argmax_index_d = 32'd0;
            rsp_o.stat_sumsq_overflow_d = 1'b0;
            rsp_o.fp_row_sum_d = 32'd0;
            rsp_o.fp_row_sumsq_d = 32'd0;
            rsp_o.fp_lane_sum_d[0] = 32'd0;
            rsp_o.fp_lane_sum_d[1] = 32'd0;
            rsp_o.fp_lane_sum_d[2] = 32'd0;
            rsp_o.fp_lane_sum_d[3] = 32'd0;
            rsp_o.fp_row_max_d = 32'hff80_0000;
            rsp_o.fp_row_mean_d = 32'd0;
            rsp_o.fp_row_invstd_d = 32'd0;
            rsp_o.fp_row_inverse_d = 32'd0;
            rsp_o.fp_active_inverse_d = 32'd0;
            if (req_i.generic_softmax_mode)
              rsp_o.phase_d = PH_SOFT_MAX;
            else if (req_i.opcode_q == NPU_COMPLEX_NORM)
              rsp_o.phase_d = PH_NORM_ACC;
            else if (req_i.generic_stat_mode ||
                     req_i.opcode_q == NPU_COMPLEX_ARGMAX)
              rsp_o.phase_d = PH_STAT_ACC;
            else
              rsp_o.phase_d = PH_ELEMENT;
          end else if (req_i.slice_role_phase == SLICE_PHASE_REDUCE0) begin
            if (req_i.slice_total_count_q == 0) begin
              rsp_o.valid_seen_d = 1'b0;
              rsp_o.stat_sum_d = 64'sd0;
              rsp_o.stat_sumsq_d = 64'sd0;
              rsp_o.stat_max_d = -64'sh3fff_ffff_ffff_ffff;
              rsp_o.stat_argmax_index_d = 32'd0;
              rsp_o.stat_sumsq_overflow_d = 1'b0;
              rsp_o.fp_row_sum_d = 32'd0;
              rsp_o.fp_row_sumsq_d = 32'd0;
              rsp_o.fp_lane_sum_d[0] = 32'd0;
              rsp_o.fp_lane_sum_d[1] = 32'd0;
              rsp_o.fp_lane_sum_d[2] = 32'd0;
              rsp_o.fp_lane_sum_d[3] = 32'd0;
              rsp_o.fp_row_max_d = 32'hff80_0000;
              rsp_o.fp_row_mean_d = 32'd0;
              rsp_o.fp_row_invstd_d = 32'd0;
              rsp_o.fp_row_inverse_d = 32'd0;
              rsp_o.fp_active_inverse_d = 32'd0;
            end
            if (req_i.generic_softmax_mode)
              rsp_o.phase_d = PH_SOFT_MAX;
            else if (req_i.opcode_q == NPU_COMPLEX_NORM)
              rsp_o.phase_d = PH_NORM_ACC;
            else
              rsp_o.phase_d = PH_STAT_ACC;
          end else if (req_i.slice_role_phase == SLICE_PHASE_REDUCE1) begin
            if (req_i.slice_phase_count_q == 0) begin
              rsp_o.fp_lane_sum_d[0] = 32'd0;
              rsp_o.fp_lane_sum_d[1] = 32'd0;
              rsp_o.fp_lane_sum_d[2] = 32'd0;
              rsp_o.fp_lane_sum_d[3] = 32'd0;
            end
            rsp_o.phase_d = req_i.generic_softmax_mode ?
                      PH_SOFT_SUM : PH_NORM_VAR;
          end else begin
            rsp_o.phase_d = req_i.generic_softmax_mode ?
                      PH_SOFT_OUT : PH_NORM_OUT;
          end

          if (req_i.generic_softmax_mode &&
              req_i.desc_fields.mask_mode == 3) begin
            rsp_o.state_d = ST_VLEN_CHECK;
          end else begin
            rsp_o.row_key_length_d = req_i.desc_fields.length;
            rsp_o.state_d = ST_ELEMENT_BEGIN;
          end
        end

      default: begin end
    endcase
  end
endmodule
