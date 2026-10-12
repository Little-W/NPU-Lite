// 有效长度、mask、输入读取与 RoPE 请求/响应。纯组合阶段，不增加请求延迟或寄存级。
module npu_complex_control_load_step (
  input npu_complex_control_step_pkg::complex_load_step_req_t req_i,
  output npu_complex_control_step_pkg::complex_load_step_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_complex_controller_pkg::*;
  import npu_complex_control_step_pkg::*;
  always_comb begin
    logic signed [63:0] valid_length_value;
    logic current_valid;
    rsp_o.write_mask = '0;
    rsp_o.state_d = req_i.state_q;
    rsp_o.status_d = NPU_STATUS_SUCCESS;
    rsp_o.fault_addr_d = 48'd0;
    rsp_o.row_d = 'x;
    rsp_o.col_d = 'x;
    rsp_o.src0_row_addr_d = 'x;
    rsp_o.src1_row_addr_d = 'x;
    rsp_o.dst_row_addr_d = 'x;
    rsp_o.src0_addr_d = 'x;
    rsp_o.src1_addr_d = 'x;
    rsp_o.src2_addr_d = 'x;
    rsp_o.current_dst_addr_d = 'x;
    rsp_o.mask_addr_d = 'x;
    rsp_o.derived_mask_valid_d = 'x;
    rsp_o.row_key_length_d = 'x;
    rsp_o.result_d = 'x;
    rsp_o.rope_read_step_d = 'x;
    rsp_o.rope_write_second_d = 'x;
    rsp_o.rope_loading_done_d = 'x;
    rsp_o.rope_enqueue_pending_d = 'x;
    rsp_o.rope_submitted_d = 'x;
    rsp_o.rope_x0_d = 'x;
    rsp_o.rope_x1_d = 'x;
    rsp_o.rope_cos_d = 'x;
    rsp_o.rope_sin_d = 'x;
    rsp_o.rope_output1_d = 'x;
    rsp_o.rope_output1_addr_d = 'x;
    rsp_o.qleft_d = 'x;
    rsp_o.qright_d = 'x;
    valid_length_value = '0;
    current_valid = '0;
    case (req_i.state_q)
        ST_VLEN_CHECK:
          if (req_i.current_valid_length_addr_q[20])
            begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.current_valid_length_addr_q}; rsp_o.state_d = ST_DONE; end
          else if (crosses_beat(req_i.current_valid_length_addr_q[2:0],
                           NPU_DTYPE_INT32))
            begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.current_valid_length_addr_q}; rsp_o.state_d = ST_DONE; end
          else
            rsp_o.state_d = ST_VLEN_REQ;

        ST_VLEN_REQ:
          if (req_i.mem_req_ready_i)
            rsp_o.state_d = ST_VLEN_RSP;

        ST_VLEN_RSP:
          if (req_i.mem_rsp_valid_i) begin
            if (req_i.mem_rsp_status_i != 0)
              begin rsp_o.status_d = memory_status_to_task(req_i.mem_rsp_status_i); rsp_o.fault_addr_d = {27'd0, req_i.current_valid_length_addr_q}; rsp_o.state_d = ST_DONE; end
            else begin
              valid_length_value = req_i.mem_rsp_element_i;
              begin rsp_o.row_key_length_d = valid_length_value[31:0]; rsp_o.write_mask.row_key_length_q = 1'b1; end
              if (valid_length_value < 0 ||
                  valid_length_value > {32'd0, req_i.desc_fields.length})
                begin rsp_o.status_d = NPU_STATUS_BAD_SHAPE; rsp_o.fault_addr_d = {27'd0, req_i.current_valid_length_addr_q}; rsp_o.state_d = ST_DONE; end
              else
                rsp_o.state_d = ST_ELEMENT_BEGIN;
            end
          end

        ST_ELEMENT_BEGIN: begin
          if (req_i.opcode_q == NPU_COMPLEX_ROPE) begin
            begin rsp_o.src0_addr_d = req_i.rope_src0_first_addr; rsp_o.write_mask.src0_addr_q = 1'b1; end
            begin rsp_o.src1_addr_d = req_i.rope_cos_addr; rsp_o.write_mask.src1_addr_q = 1'b1; end
            begin rsp_o.current_dst_addr_d = req_i.rope_dst_first_addr; rsp_o.write_mask.current_dst_addr_q = 1'b1; end
            begin rsp_o.rope_read_step_d = 2'd0; rsp_o.write_mask.rope_read_step_q = 1'b1; end
            begin rsp_o.rope_write_second_d = 1'b0; rsp_o.write_mask.rope_write_second_q = 1'b1; end
          end else begin
            begin rsp_o.src0_addr_d = req_i.src0_addr; rsp_o.write_mask.src0_addr_q = 1'b1; end
            begin rsp_o.src1_addr_d = req_i.src1_addr; rsp_o.write_mask.src1_addr_q = 1'b1; end
            begin rsp_o.current_dst_addr_d = req_i.current_dst_addr; rsp_o.write_mask.current_dst_addr_q = 1'b1; end
          end
          begin rsp_o.src2_addr_d = req_i.src2_addr; rsp_o.write_mask.src2_addr_q = 1'b1; end
          begin rsp_o.mask_addr_d = req_i.mask_addr; rsp_o.write_mask.mask_addr_q = 1'b1; end
          begin rsp_o.derived_mask_valid_d = req_i.derived_mask_valid; rsp_o.write_mask.derived_mask_valid_q = 1'b1; end
          rsp_o.state_d = ST_ADDR_PREP;
        end

        ST_ADDR_PREP: begin
          if (req_i.generic_softmax_mode &&
              req_i.desc_fields.mask_mode == 1) begin
            if (req_i.mask_addr_q[20])
              begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.mask_addr_q}; rsp_o.state_d = ST_DONE; end
            else
              rsp_o.state_d = ST_MASK_REQ;
          end
          else begin
            current_valid = req_i.derived_mask_valid_q;
            if (!current_valid) begin
              if (req_i.phase_q == PH_SOFT_OUT) begin
                begin rsp_o.result_d = 64'sd0; rsp_o.write_mask.result_q = 1'b1; end
                rsp_o.state_d = ST_WRITE_REQ;
              end else
                rsp_o.state_d = ST_ADVANCE;
            end else if (req_i.src0_addr_q[20])
              begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.src0_addr_q}; rsp_o.state_d = ST_DONE; end
            else if (crosses_beat(req_i.src0_addr_q[2:0], req_i.src0_dtype))
              begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.src0_addr_q}; rsp_o.state_d = ST_DONE; end
            else if (req_i.norm_source_cache_mode)
              // The reduction slices already captured this source element.
              // Keep the output phase's gamma read and bypass only source0.
              rsp_o.state_d = ST_SRC1_REQ;
            else
              rsp_o.state_d = ST_SRC0_REQ;
          end
        end

        ST_MASK_REQ:
          if (req_i.mem_req_ready_i)
            rsp_o.state_d = ST_MASK_RSP;

        ST_MASK_RSP:
          if (req_i.mem_rsp_valid_i) begin
            if (req_i.mem_rsp_status_i != 0)
              begin rsp_o.status_d = memory_status_to_task(req_i.mem_rsp_status_i); rsp_o.fault_addr_d = {27'd0, req_i.mask_addr_q}; rsp_o.state_d = ST_DONE; end
            else begin
              if (!req_i.mem_rsp_mask_nonzero_i) begin
                if (req_i.phase_q == PH_SOFT_OUT) begin
                  begin rsp_o.result_d = 64'sd0; rsp_o.write_mask.result_q = 1'b1; end
                  rsp_o.state_d = ST_WRITE_REQ;
                end else
                  rsp_o.state_d = ST_ADVANCE;
              end else if (req_i.src0_addr_q[20])
                begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.src0_addr_q}; rsp_o.state_d = ST_DONE; end
              else if (crosses_beat(req_i.src0_addr_q[2:0], req_i.src0_dtype))
                begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.src0_addr_q}; rsp_o.state_d = ST_DONE; end
              else
                rsp_o.state_d = ST_SRC0_REQ;
            end
          end

        ST_SRC0_REQ, ST_SRC0_RSP:
          if (req_i.state_q == ST_SRC0_REQ && !req_i.mem_req_ready_i) begin
            rsp_o.state_d = ST_SRC0_REQ;
          end else if (req_i.state_q == ST_SRC0_REQ && !req_i.mem_rsp_valid_i) begin
            rsp_o.state_d = ST_SRC0_RSP;
          end else if (req_i.mem_rsp_valid_i) begin
            if (req_i.mem_rsp_status_i != 0)
              begin rsp_o.status_d = memory_status_to_task(req_i.mem_rsp_status_i); rsp_o.fault_addr_d = {27'd0, req_i.src0_addr_q}; rsp_o.state_d = ST_DONE; end
            else begin
              if (req_i.opcode_q == NPU_COMPLEX_ROPE) begin
                rsp_o.state_d = ST_ROPE_CAPTURE;
              end else if (req_i.opcode_q == NPU_COMPLEX_ADD_RESCALE ||
                  req_i.opcode_q == NPU_COMPLEX_MUL_RESCALE ||
                  req_i.phase_q == PH_NORM_OUT) begin
                if (req_i.src1_addr_q[20])
                  begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.src1_addr_q}; rsp_o.state_d = ST_DONE; end
                else if (crosses_beat(req_i.src1_addr_q[2:0],
                                      req_i.src1_dtype))
                  begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.src1_addr_q}; rsp_o.state_d = ST_DONE; end
                else
                  rsp_o.state_d = ST_SRC1_REQ;
              end else if (req_i.phase_q == PH_STAT_ACC &&
                           req_i.desc_fields.function_mode == 9) begin
                begin rsp_o.qleft_d = req_i.stat_square_operand; rsp_o.write_mask.qleft_q = 1'b1; end
                begin rsp_o.qright_d = req_i.stat_square_operand; rsp_o.write_mask.qright_q = 1'b1; end
                rsp_o.state_d = ST_STAT_SQUARE;
              end else
                rsp_o.state_d = ST_COMPUTE;
            end
          end

        ST_SRC1_REQ, ST_SRC1_RSP:
          if (req_i.state_q == ST_SRC1_REQ && !req_i.mem_req_ready_i) begin
            rsp_o.state_d = ST_SRC1_REQ;
          end else if (req_i.state_q == ST_SRC1_REQ && !req_i.mem_rsp_valid_i) begin
            rsp_o.state_d = ST_SRC1_RSP;
          end else if (req_i.mem_rsp_valid_i) begin
            if (req_i.mem_rsp_status_i != 0)
              begin rsp_o.status_d = memory_status_to_task(req_i.mem_rsp_status_i); rsp_o.fault_addr_d = {27'd0, req_i.src1_addr_q}; rsp_o.state_d = ST_DONE; end
            else begin
              if (req_i.opcode_q == NPU_COMPLEX_ROPE) begin
                rsp_o.state_d = ST_ROPE_CAPTURE;
              end else if (req_i.phase_q == PH_NORM_OUT && req_i.layer_norm_mode) begin
                if (req_i.src2_addr_q[20])
                  begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.src2_addr_q}; rsp_o.state_d = ST_DONE; end
                else if (crosses_beat(req_i.src2_addr_q[2:0],
                                      req_i.src2_dtype))
                  begin rsp_o.status_d = NPU_STATUS_ADDR_FAULT; rsp_o.fault_addr_d = {27'd0, req_i.src2_addr_q}; rsp_o.state_d = ST_DONE; end
                else
                  rsp_o.state_d = ST_SRC2_REQ;
              end else
                rsp_o.state_d = ST_COMPUTE;
            end
          end

        ST_SRC2_REQ, ST_SRC2_RSP:
          if (req_i.state_q == ST_SRC2_REQ && !req_i.mem_req_ready_i) begin
            rsp_o.state_d = ST_SRC2_REQ;
          end else if (req_i.state_q == ST_SRC2_REQ && !req_i.mem_rsp_valid_i) begin
            rsp_o.state_d = ST_SRC2_RSP;
          end else if (req_i.mem_rsp_valid_i) begin
            if (req_i.mem_rsp_status_i != 0)
              begin rsp_o.status_d = memory_status_to_task(req_i.mem_rsp_status_i); rsp_o.fault_addr_d = {27'd0, req_i.src2_addr_q}; rsp_o.state_d = ST_DONE; end
            else begin
              rsp_o.state_d = ST_COMPUTE;
            end
          end

        ST_ROPE_CAPTURE: begin
          unique case (req_i.rope_read_step_q)
            2'd0: begin
              begin rsp_o.rope_x0_d = req_i.src0_value_q; rsp_o.write_mask.rope_x0_q = 1'b1; end
              begin rsp_o.src0_addr_d = req_i.rope_src0_second_addr; rsp_o.write_mask.src0_addr_q = 1'b1; end
              begin rsp_o.rope_read_step_d = 2'd1; rsp_o.write_mask.rope_read_step_q = 1'b1; end
              if (req_i.rope_src0_second_addr[20] ||
                  crosses_beat(req_i.rope_src0_second_addr[2:0],
                               NPU_DTYPE_INT16)) begin
                rsp_o.status_d = NPU_STATUS_ADDR_FAULT;
                rsp_o.fault_addr_d = {27'd0, req_i.rope_src0_second_addr};
                rsp_o.state_d = ST_DONE;
              end else
                rsp_o.state_d = ST_SRC0_REQ;
            end
            2'd1: begin
              begin rsp_o.rope_x1_d = req_i.src0_value_q; rsp_o.write_mask.rope_x1_q = 1'b1; end
              begin rsp_o.src1_addr_d = req_i.rope_cos_addr; rsp_o.write_mask.src1_addr_q = 1'b1; end
              begin rsp_o.rope_read_step_d = 2'd2; rsp_o.write_mask.rope_read_step_q = 1'b1; end
              if (req_i.rope_cos_addr[20] ||
                  crosses_beat(req_i.rope_cos_addr[2:0], NPU_DTYPE_INT16)) begin
                rsp_o.status_d = NPU_STATUS_ADDR_FAULT;
                rsp_o.fault_addr_d = {27'd0, req_i.rope_cos_addr};
                rsp_o.state_d = ST_DONE;
              end else
                rsp_o.state_d = ST_SRC1_REQ;
            end
            2'd2: begin
              begin rsp_o.rope_cos_d = req_i.src1_value_q; rsp_o.write_mask.rope_cos_q = 1'b1; end
              begin rsp_o.src1_addr_d = req_i.rope_sin_addr; rsp_o.write_mask.src1_addr_q = 1'b1; end
              begin rsp_o.rope_read_step_d = 2'd3; rsp_o.write_mask.rope_read_step_q = 1'b1; end
              if (req_i.rope_sin_addr[20] ||
                  crosses_beat(req_i.rope_sin_addr[2:0], NPU_DTYPE_INT16)) begin
                rsp_o.status_d = NPU_STATUS_ADDR_FAULT;
                rsp_o.fault_addr_d = {27'd0, req_i.rope_sin_addr};
                rsp_o.state_d = ST_DONE;
              end else
                rsp_o.state_d = ST_SRC1_REQ;
            end
            default: begin
              begin rsp_o.rope_sin_d = req_i.src1_value_q; rsp_o.write_mask.rope_sin_q = 1'b1; end
              if (req_i.rope_dst_first_addr[20] || req_i.rope_dst_second_addr[20]) begin
                rsp_o.status_d = NPU_STATUS_ADDR_FAULT;
                rsp_o.fault_addr_d = req_i.rope_dst_first_addr[20]
                  ? {27'd0, req_i.rope_dst_first_addr}
                  : {27'd0, req_i.rope_dst_second_addr};
                rsp_o.state_d = ST_DONE;
              end else
                rsp_o.state_d = ST_ROPE_ENQUEUE;
            end
          endcase
        end

        ST_ROPE_ENQUEUE: begin
          if (req_i.rope_req_ready_i) begin
            begin rsp_o.rope_enqueue_pending_d = 1'b0; rsp_o.write_mask.rope_enqueue_pending_q = 1'b1; end
            begin rsp_o.rope_submitted_d = req_i.rope_submitted_q + 1'b1; rsp_o.write_mask.rope_submitted_q = 1'b1; end
            if (req_i.col_q + 1'b1 < req_i.rope_half[8:0]) begin
              begin rsp_o.col_d = req_i.col_q + 1'b1; rsp_o.write_mask.col_q = 1'b1; end
              rsp_o.state_d = ST_ELEMENT_BEGIN;
            end else if (req_i.row_q + 1'b1 < req_i.desc_fields.rows[5:0]) begin
              begin rsp_o.row_d = req_i.row_q + 1'b1; rsp_o.write_mask.row_q = 1'b1; end
              begin rsp_o.col_d = '0; rsp_o.write_mask.col_q = 1'b1; end
              begin rsp_o.src0_row_addr_d =
                req_i.src0_row_addr_q + {1'b0, req_i.desc_fields.src0_row_stride}; rsp_o.write_mask.src0_row_addr_q = 1'b1; end
              begin rsp_o.src1_row_addr_d =
                req_i.src1_row_addr_q + {1'b0, req_i.desc_fields.src1_row_stride}; rsp_o.write_mask.src1_row_addr_q = 1'b1; end
              begin rsp_o.dst_row_addr_d =
                req_i.dst_row_addr_q + {1'b0, req_i.desc_fields.dst_row_stride}; rsp_o.write_mask.dst_row_addr_q = 1'b1; end
              rsp_o.state_d = ST_ELEMENT_BEGIN;
            end else begin
              begin rsp_o.rope_loading_done_d = 1'b1; rsp_o.write_mask.rope_loading_done_q = 1'b1; end
              rsp_o.state_d = ST_ROPE_RESULT;
            end
          end else if (req_i.rope_rsp_valid_i) begin
            // The two elastic compute stages are full. Drain one completed
            // pair, then retry this already-captured operand tuple.
            begin rsp_o.rope_enqueue_pending_d = 1'b1; rsp_o.write_mask.rope_enqueue_pending_q = 1'b1; end
            rsp_o.state_d = ST_ROPE_RESULT;
          end
        end

        ST_ROPE_RESULT: begin
          if (req_i.rope_rsp_valid_i) begin
            begin rsp_o.result_d = {{48{req_i.rope_y0_i[15]}}, req_i.rope_y0_i}; rsp_o.write_mask.result_q = 1'b1; end
            begin rsp_o.rope_output1_d = {{16{req_i.rope_y1_i[15]}}, req_i.rope_y1_i}; rsp_o.write_mask.rope_output1_q = 1'b1; end
            begin rsp_o.current_dst_addr_d = {1'b0, req_i.rope_rsp_dst0_addr_i}; rsp_o.write_mask.current_dst_addr_q = 1'b1; end
            begin rsp_o.rope_output1_addr_d = req_i.rope_rsp_dst1_addr_i; rsp_o.write_mask.rope_output1_addr_q = 1'b1; end
            begin rsp_o.rope_write_second_d = 1'b0; rsp_o.write_mask.rope_write_second_q = 1'b1; end
            rsp_o.state_d = ST_WRITE_REQ;
          end else if (!req_i.rope_loading_done_q && !req_i.rope_enqueue_pending_q) begin
            rsp_o.state_d = ST_ELEMENT_BEGIN;
          end
        end

      default: begin end
    endcase
  end
endmodule
