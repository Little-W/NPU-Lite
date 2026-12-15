module npu_complex_descriptor_validation #(
  parameter bit ENABLE_GENERIC_SOFTMAX_STAT = 1'b1,
  parameter bit ENABLE_LAYER_NORM = 1'b1
) (
  input  npu_complex_validation_pkg::npu_complex_validation_req_t req_i,
  output npu_complex_validation_pkg::npu_complex_validation_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_complex_controller_pkg::*;
  import npu_complex_validation_pkg::*;
  import npu_complex_desc_decode_pkg::*;

  // 将 ABI 数值配置解码为当前 descriptor 的有效输入/输出类型与量化模式。
  wire [1:0] src0_dtype = req_i.desc.numeric_cfg[1:0];
  wire [1:0] src1_dtype = req_i.desc.numeric_cfg[3:2];
  wire [1:0] src2_dtype = req_i.desc.numeric_cfg[5:4];
  wire [1:0] dst_dtype = req_i.desc.numeric_cfg[7:6];
  wire [1:0] round_mode = req_i.desc.numeric_cfg[11:10];
  wire saturate_enable = req_i.desc.numeric_cfg[12];
  wire [1:0] scale_mode = req_i.desc.numeric_cfg[14:13];
  wire zero_point_enable = req_i.desc.numeric_cfg[15];
  wire internal_fp32_enable = req_i.desc.numeric_cfg[16];
  wire matrix_compact_a = req_i.desc.numeric_cfg[17];
  wire matrix_tiled_c_input = matrix_compact_a && req_i.opcode == NPU_COMPLEX_ARGMAX;
  wire qadd_mode = req_i.opcode == NPU_COMPLEX_ADD_RESCALE && zero_point_enable;
  wire qmul_mode = req_i.opcode == NPU_COMPLEX_MUL_RESCALE && zero_point_enable;
  wire qrequant_mode = req_i.opcode == NPU_COMPLEX_REQUANTIZE && zero_point_enable;
  wire qact_mode = req_i.opcode == NPU_COMPLEX_ACT && zero_point_enable;
  wire generic_softmax_mode = ENABLE_GENERIC_SOFTMAX_STAT && req_i.opcode == NPU_COMPLEX_SOFTMAX;
  wire generic_stat_mode = ENABLE_GENERIC_SOFTMAX_STAT && req_i.opcode == NPU_COMPLEX_STAT;
  wire qsoftmax_mode = generic_softmax_mode && zero_point_enable;
  wire qnorm_mode = req_i.opcode == NPU_COMPLEX_NORM && zero_point_enable;
  wire qfp32_requant_mode = req_i.opcode == NPU_COMPLEX_FP32_REQUANTIZE && zero_point_enable;
  wire qparam_mode = qadd_mode || qmul_mode || qrequant_mode || qact_mode ||
                     qsoftmax_mode || qnorm_mode || qfp32_requant_mode;
  wire layer_norm_mode = ENABLE_LAYER_NORM && req_i.desc.function_mode == 32'd5;
  wire raw_fp32_norm = req_i.opcode == NPU_COMPLEX_NORM && !qnorm_mode &&
      req_i.raw_fp32_norm_flag && src0_dtype == NPU_DTYPE_INT32 &&
      src1_dtype == NPU_DTYPE_INT32 && dst_dtype == NPU_DTYPE_INT32 &&
      (req_i.desc.function_mode != 5 || src2_dtype == NPU_DTYPE_INT32) &&
      req_i.desc.src0_scale_bits == 32'h3f80_0000 &&
      req_i.desc.src1_scale_bits == 32'h3f80_0000 &&
      req_i.desc.dst_scale_bits == 32'h3f80_0000 &&
      (req_i.desc.function_mode != 5 || req_i.desc.src2_scale_bits == 32'h3f80_0000);

  // 每个时钟阶段只检查对应的一组条件；case 内的 if/else 保留原错误优先级。
  always_comb begin
    rsp_o = '0;
    rsp_o.status = NPU_STATUS_SUCCESS;
    unique case (req_i.stage)
        CV_CHECK: begin
          if (!opcode_known(req_i.opcode, ENABLE_GENERIC_SOFTMAX_STAT))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_ILLEGAL_OPCODE; rsp_o.fault_addr = 48'd0; end
          else if (req_i.desc.desc_version != 8'h01 || req_i.desc.desc_type != 8'h04 ||
                   req_i.desc.desc_bytes != 16'd256)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (!dtype_valid(src0_dtype) ||
                   ((req_i.opcode == NPU_COMPLEX_ADD_RESCALE ||
                     req_i.opcode == NPU_COMPLEX_MUL_RESCALE ||
                     req_i.opcode == NPU_COMPLEX_NORM ||
                     req_i.opcode == NPU_COMPLEX_ROPE) &&
                    !dtype_valid(src1_dtype)) ||
                   (req_i.opcode == NPU_COMPLEX_NORM &&
                    layer_norm_mode &&
                    !dtype_valid(src2_dtype)) ||
                   !dtype_valid(dst_dtype) ||
                   req_i.desc.numeric_cfg[9:8] != 0 ||
                   req_i.desc.numeric_cfg[31:18] != 0)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
        end

        CV_FUNCTION: begin
          if (!function_matches(req_i.opcode, req_i.desc.function_mode,
                                ENABLE_GENERIC_SOFTMAX_STAT,
                                ENABLE_LAYER_NORM))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
        end

        CV_MISC: begin
          if (req_i.desc.approx_mode != 0 || req_i.desc.overflow_mode > 2 ||
                   req_i.desc.all_mask_mode > 1 || req_i.desc.stats_mode > 1 ||
                   req_i.desc.mask_mode > 3 || req_i.desc.scratch_request_elems > 4096 ||
                   req_i.desc.src1_broadcast > 3 ||
                   (matrix_compact_a &&
                    req_i.opcode != NPU_COMPLEX_REQUANTIZE &&
                    req_i.opcode != NPU_COMPLEX_FP32_REQUANTIZE &&
                    req_i.opcode != NPU_COMPLEX_ARGMAX) ||
                   (zero_point_enable &&
                    req_i.opcode != NPU_COMPLEX_ADD_RESCALE &&
                    req_i.opcode != NPU_COMPLEX_MUL_RESCALE &&
                    req_i.opcode != NPU_COMPLEX_REQUANTIZE &&
                    req_i.opcode != NPU_COMPLEX_FP32_REQUANTIZE &&
                    req_i.opcode != NPU_COMPLEX_ACT &&
                    !generic_softmax_mode &&
                    req_i.opcode != NPU_COMPLEX_NORM) ||
                   req_i.desc.src0_zero_point != 0 || req_i.desc.src1_zero_point != 0 ||
                   req_i.desc.src2_zero_point != 0 || req_i.desc.dst_zero_point != 0)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (req_i.raw_fp32_norm_flag != 0 &&
                   ((req_i.opcode != NPU_COMPLEX_NORM &&
                     !(req_i.opcode == NPU_COMPLEX_ACT &&
                       req_i.desc.function_mode == 3 &&
                       src0_dtype == NPU_DTYPE_INT32 &&
                       dst_dtype == NPU_DTYPE_INT32 && !zero_point_enable &&
                       req_i.desc.src0_scale_bits == 32'h3f80_0000 &&
                       req_i.desc.dst_scale_bits == 32'h3f80_0000)) ||
                    req_i.raw_fp32_norm_flag != 1))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
        end

        CV_ADDR: begin
          if (req_i.desc.stats_mode != 0 &&
                   !(req_i.opcode == NPU_COMPLEX_NORM &&
                     layer_norm_mode))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (req_i.desc.src0_base[63:21] != 0 || req_i.desc.dst_base[63:21] != 0 ||
                   ((req_i.opcode == NPU_COMPLEX_ADD_RESCALE ||
                     req_i.opcode == NPU_COMPLEX_MUL_RESCALE ||
                     req_i.opcode == NPU_COMPLEX_NORM ||
                     req_i.opcode == NPU_COMPLEX_ROPE) &&
                    req_i.desc.src1_base[63:21] != 0) ||
                   (req_i.opcode == NPU_COMPLEX_NORM &&
                    layer_norm_mode && req_i.desc.src2_base[63:21] != 0) ||
                   (req_i.desc.mask_mode == 1 && req_i.desc.mask_base[63:21] != 0) ||
                   (req_i.desc.mask_mode == 3 &&
                    req_i.desc.valid_length_base[63:21] != 0) ||
                   (qparam_mode && req_i.desc.qparams_base[63:21] != 0) ||
                   req_i.desc.aux0_addr_high != 0 || req_i.desc.aux1_addr_high != 0)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr = 48'd0; end
          else if (qparam_mode &&
                   (req_i.desc.qparams_base[5:0] != 0 ||
                    req_i.desc.qparams_base[20:0] > 21'h1fffc0))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr = req_i.desc.qparams_base[47:0]; end
          else if ((!qparam_mode && req_i.desc.qparams_base != 0) ||
                   (!qadd_mode && !qmul_mode && req_i.desc.src1_broadcast != 0))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (req_i.desc.src0_row_stride_high ||
                   req_i.desc.dst_row_stride_high ||
                   ((req_i.opcode == NPU_COMPLEX_ADD_RESCALE ||
                     req_i.opcode == NPU_COMPLEX_MUL_RESCALE ||
                     req_i.opcode == NPU_COMPLEX_NORM ||
                     req_i.opcode == NPU_COMPLEX_ROPE) &&
                    req_i.desc.src1_row_stride_high) ||
                   (req_i.opcode == NPU_COMPLEX_NORM &&
                    layer_norm_mode &&
                    req_i.desc.src2_row_stride_high) ||
                   (generic_softmax_mode &&
                    req_i.desc.mask_mode == 1 &&
                    |req_i.desc.mask_row_stride[31:21]) ||
                   (generic_softmax_mode &&
                    req_i.desc.mask_mode == 3 &&
                    |req_i.desc.valid_length_stride[31:21]))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr = 48'd0; end
          else if (!length_fits_l1(req_i.desc.length, src0_dtype) ||
                   !length_fits_l1(req_i.desc.length, dst_dtype) ||
                   ((req_i.opcode == NPU_COMPLEX_ADD_RESCALE ||
                     req_i.opcode == NPU_COMPLEX_MUL_RESCALE ||
                     req_i.opcode == NPU_COMPLEX_NORM ||
                     req_i.opcode == NPU_COMPLEX_ROPE) &&
                    !length_fits_l1(req_i.desc.length, src1_dtype)) ||
                   (req_i.opcode == NPU_COMPLEX_NORM &&
                    layer_norm_mode &&
                    !length_fits_l1(req_i.desc.length, src2_dtype)))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr = 48'd0; end
          else if ((req_i.desc.rows == 0 || req_i.desc.length == 0) &&
                   req_i.desc.valid_length != 0)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_SHAPE; rsp_o.fault_addr = 48'd0; end
          else if (req_i.desc.rows != 0 && req_i.desc.length != 0 &&
                   (req_i.desc.valid_length == 0 || req_i.desc.valid_length > req_i.desc.length))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_SHAPE; rsp_o.fault_addr = 48'd0; end
          else if (req_i.desc.rows != 0 && req_i.desc.length == 0 &&
                   !(req_i.opcode == NPU_COMPLEX_ACT ||
                     req_i.opcode == NPU_COMPLEX_ADD_RESCALE ||
                     req_i.opcode == NPU_COMPLEX_MUL_RESCALE ||
                     req_i.opcode == NPU_COMPLEX_REQUANTIZE ||
                     req_i.opcode == NPU_COMPLEX_FP32_REQUANTIZE))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_SHAPE; rsp_o.fault_addr = 48'd0; end
        end

        CV_MODE: begin
          if ((generic_stat_mode ||
                    req_i.opcode == NPU_COMPLEX_ARGMAX) &&
                   dst_dtype != NPU_DTYPE_INT32)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_DTYPE_UNSUPPORTED; rsp_o.fault_addr = 48'd0; end
          else if (generic_stat_mode &&
                   (scale_mode != 0 || internal_fp32_enable ||
                    zero_point_enable ||
                    saturate_enable != (req_i.desc.overflow_mode == 0)))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (req_i.opcode == NPU_COMPLEX_ARGMAX &&
                   (scale_mode != 0 || zero_point_enable ||
                    saturate_enable != (req_i.desc.overflow_mode == 0) ||
                    (internal_fp32_enable &&
                     src0_dtype != NPU_DTYPE_INT32) ||
                    (matrix_tiled_c_input &&
                     ((src0_dtype != NPU_DTYPE_INT8 && src0_dtype != NPU_DTYPE_INT16) ||
                      req_i.desc.rows != 1))))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (req_i.opcode == NPU_COMPLEX_ROPE &&
                   (src0_dtype != NPU_DTYPE_INT16 ||
                    src1_dtype != NPU_DTYPE_INT16 ||
                    src2_dtype != NPU_DTYPE_INT4 ||
                    dst_dtype != NPU_DTYPE_INT16 ||
                    req_i.desc.rows == 0 || req_i.desc.rows > 32 ||
                    req_i.desc.length < 2 || req_i.desc.length > 256 ||
                    req_i.desc.valid_length != req_i.desc.length ||
                    req_i.desc.src0_row_stride != {10'd0, req_i.desc.length[8:0], 1'b0} ||
                    req_i.desc.src1_row_stride != {10'd0, req_i.desc.length[8:0], 1'b0} ||
                    req_i.desc.dst_row_stride != {10'd0, req_i.desc.length[8:0], 1'b0} ||
                    scale_mode != 0 || internal_fp32_enable ||
                    zero_point_enable || !saturate_enable ||
                    req_i.desc.overflow_mode != 0 || round_mode != 0 ||
                    req_i.desc.scratch_request_elems != 0 || req_i.desc.length[0] ||
                    req_i.desc.src2_base != 0 || req_i.desc.src0_scale_bits != 0 ||
                    req_i.desc.src1_scale_bits != 0 || req_i.desc.src2_scale_bits != 0 ||
                    req_i.desc.dst_scale_bits != 0))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (qadd_mode &&
                   (scale_mode != 0 || internal_fp32_enable ||
                    !saturate_enable || req_i.desc.overflow_mode != 0 ||
                    src0_dtype != src1_dtype ||
                    src0_dtype != dst_dtype ||
                    (src0_dtype != NPU_DTYPE_INT4 &&
                     src0_dtype != NPU_DTYPE_INT8 &&
                     src0_dtype != NPU_DTYPE_INT16)))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (qmul_mode &&
                   (scale_mode != 0 || internal_fp32_enable ||
                    !saturate_enable || req_i.desc.overflow_mode != 0 ||
                    src0_dtype != src1_dtype ||
                    src0_dtype != dst_dtype ||
                    (src0_dtype != NPU_DTYPE_INT4 &&
                     src0_dtype != NPU_DTYPE_INT8 &&
                     src0_dtype != NPU_DTYPE_INT16)))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (qrequant_mode &&
                   (scale_mode != 0 || internal_fp32_enable ||
                    !saturate_enable || req_i.desc.overflow_mode != 0 ||
                    (src0_dtype != NPU_DTYPE_INT8 &&
                     src0_dtype != NPU_DTYPE_INT16 &&
                     src0_dtype != NPU_DTYPE_INT32) ||
                    (dst_dtype != NPU_DTYPE_INT4 &&
                     dst_dtype != NPU_DTYPE_INT8 &&
                     dst_dtype != NPU_DTYPE_INT16) ||
                    (matrix_compact_a &&
                     (req_i.desc.rows != 1 || dst_dtype != NPU_DTYPE_INT8 ||
                      req_i.desc.dst_row_stride != req_i.compact_a_row_bytes))))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (qfp32_requant_mode &&
                   (scale_mode != 0 || !internal_fp32_enable ||
                    !saturate_enable || req_i.desc.overflow_mode != 0 ||
                    round_mode != 0 ||
                    src0_dtype != NPU_DTYPE_INT32 ||
                    src1_dtype != NPU_DTYPE_RESERVED ||
                    src2_dtype != NPU_DTYPE_RESERVED ||
                    (dst_dtype != NPU_DTYPE_INT4 &&
                     dst_dtype != NPU_DTYPE_INT8 &&
                     dst_dtype != NPU_DTYPE_INT16) ||
                    req_i.desc.rows == 0 || req_i.desc.rows > 32 ||
                    req_i.desc.length == 0 || req_i.desc.length > 256 ||
                    req_i.desc.valid_length != req_i.desc.length ||
                    req_i.desc.src0_row_stride !=
                      ({9'd0, req_i.desc.length[8:1], 3'b000} +
                       (req_i.desc.length[0] ? 20'd8 : 20'd0)) ||
                    req_i.desc.dst_row_stride !=
                      (matrix_compact_a
                         ? req_i.compact_a_row_bytes
                         : dst_dtype == NPU_DTYPE_INT4
                         ? ({12'd0, req_i.desc.length[8:1]} +
                            (req_i.desc.length[0] ? 20'd1 : 20'd0))
                         : dst_dtype == NPU_DTYPE_INT16
                           ? {10'd0, req_i.desc.length[8:0], 1'b0}
                           : {11'd0, req_i.desc.length[8:0]}) ||
                    (matrix_compact_a &&
                     (req_i.desc.rows != 1 || dst_dtype != NPU_DTYPE_INT8)) ||
                    req_i.desc.src1_base != 0 || req_i.desc.src2_base != 0 ||
                    req_i.desc.src1_row_stride != 0 || req_i.desc.src2_row_stride != 0))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (qact_mode &&
                   (scale_mode != 0 || !internal_fp32_enable ||
                    !saturate_enable || req_i.desc.overflow_mode != 0 ||
                    src0_dtype != dst_dtype ||
                    (src0_dtype != NPU_DTYPE_INT4 &&
                     src0_dtype != NPU_DTYPE_INT8 &&
                     src0_dtype != NPU_DTYPE_INT16)))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (qsoftmax_mode &&
                   (scale_mode != 0 || !internal_fp32_enable ||
                    !saturate_enable || req_i.desc.overflow_mode != 0 ||
                    src0_dtype != dst_dtype ||
                    (src0_dtype != NPU_DTYPE_INT4 &&
                     src0_dtype != NPU_DTYPE_INT8 &&
                     src0_dtype != NPU_DTYPE_INT16) ||
                    req_i.desc.mask_mode != 0 || req_i.desc.all_mask_mode != 0))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (qnorm_mode &&
                   (scale_mode != 0 || !internal_fp32_enable ||
                    !saturate_enable || req_i.desc.overflow_mode != 0 ||
                    src0_dtype != src1_dtype ||
                    src0_dtype != dst_dtype ||
                    (layer_norm_mode &&
                     src0_dtype != src2_dtype) ||
                    req_i.desc.epsilon_bits != 0 ||
                    (src0_dtype != NPU_DTYPE_INT4 &&
                     src0_dtype != NPU_DTYPE_INT8 &&
                     src0_dtype != NPU_DTYPE_INT16)))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (req_i.opcode == NPU_COMPLEX_NORM &&
                   (src0_dtype == NPU_DTYPE_INT32 ||
                    src1_dtype == NPU_DTYPE_INT32 ||
                    dst_dtype == NPU_DTYPE_INT32 ||
                    (layer_norm_mode && src2_dtype == NPU_DTYPE_INT32)) &&
                   !raw_fp32_norm)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (!generic_stat_mode &&
                   req_i.opcode != NPU_COMPLEX_ARGMAX &&
                   req_i.opcode != NPU_COMPLEX_ROPE && !qparam_mode &&
                   (scale_mode != 1 || !internal_fp32_enable ||
                    zero_point_enable || !saturate_enable ||
                    req_i.desc.overflow_mode != 0))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (qparam_mode &&
                   (req_i.desc.src0_scale_bits != 0 || req_i.desc.src1_scale_bits != 0 ||
                    req_i.desc.src2_scale_bits != 0 || req_i.desc.dst_scale_bits != 0))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (!generic_stat_mode &&
                   req_i.opcode != NPU_COMPLEX_ARGMAX &&
                   req_i.opcode != NPU_COMPLEX_ROPE && !qparam_mode &&
                   (!fp32_finite_positive(req_i.desc.src0_scale_bits) ||
                    !fp32_finite_positive(req_i.desc.dst_scale_bits) ||
                    ((req_i.opcode == NPU_COMPLEX_ADD_RESCALE ||
                      req_i.opcode == NPU_COMPLEX_MUL_RESCALE ||
                      req_i.opcode == NPU_COMPLEX_NORM) &&
                     !fp32_finite_positive(req_i.desc.src1_scale_bits)) ||
                    (req_i.opcode == NPU_COMPLEX_NORM &&
                     layer_norm_mode &&
                     !fp32_finite_positive(req_i.desc.src2_scale_bits))))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (req_i.opcode == NPU_COMPLEX_NORM && !qnorm_mode &&
                   !fp32_finite_positive(req_i.desc.epsilon_bits))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (req_i.opcode != NPU_COMPLEX_NORM &&
                   req_i.desc.epsilon_bits != 0)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (req_i.opcode == NPU_COMPLEX_MUL_RESCALE &&
                   !qmul_mode)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (req_i.opcode == NPU_COMPLEX_REQUANTIZE &&
                   !qrequant_mode)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (((req_i.opcode == NPU_COMPLEX_ACT && !qact_mode) ||
                    generic_softmax_mode) &&
                   (!fp32_less_than(
                      req_i.desc.input_clip_min_bits, req_i.desc.input_clip_max_bits
                    ) ||
                    req_i.desc.input_clip_min_bits[30:23] == 8'hff ||
                    req_i.desc.input_clip_max_bits[30:23] == 8'hff))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (qact_mode &&
                   (req_i.desc.input_clip_min_bits != 0 ||
                    req_i.desc.input_clip_max_bits != 0))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (!(req_i.opcode == NPU_COMPLEX_ACT ||
                     generic_softmax_mode) &&
                   (req_i.desc.input_clip_min_bits != 0 ||
                    req_i.desc.input_clip_max_bits != 0))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (!generic_softmax_mode &&
                   req_i.desc.all_mask_mode != 0)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (generic_softmax_mode &&
                   ((req_i.desc.mask_mode == 1 &&
                     (req_i.desc.mask_row_stride < req_i.desc.length)) ||
                    (req_i.desc.mask_mode == 3 &&
                     (req_i.desc.valid_length_stride < 4 ||
                      req_i.desc.valid_length_stride[1:0] != 0))))
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (!generic_softmax_mode &&
                   req_i.desc.mask_mode != 0)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
          else if (req_i.opcode == NPU_COMPLEX_NORM &&
                   req_i.desc.function_mode == 6 && req_i.desc.src2_base != 0)
            begin rsp_o.fail = 1'b1; rsp_o.status = NPU_STATUS_BAD_DESC; rsp_o.fault_addr = 48'd0; end
        end
      default: begin end
    endcase
  end
endmodule
