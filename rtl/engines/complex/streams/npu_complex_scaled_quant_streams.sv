module npu_complex_scaled_quant_streams #(
  parameter bit REUSE_SCALE_RECIPROCAL=1'b1
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic          desc_valid_i,
  input logic fp32_requant_i,compact_a_i,
  input logic [1:0] dst_dtype_i,
  input logic [20:0] qparams_base_i,
  input  logic          source_int8_i,
  input  logic [20:0]   src_base_i,
  input  logic [20:0]   state_base_i,
  input  logic [20:0]   dst_base_i,
  input  logic [12:0]   length_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

  output logic          write_intent_o,
  output logic [20:0]   write_intent_addr_o,

  output logic          l1_req_valid_o,
  input  logic          l1_req_ready_i,
  output logic          l1_req_write_o,
  output logic [20:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i,

  output logic          fma0_req_valid_o,
  input  logic           fma0_req_ready_i,
  output logic [31:0]   fma0_req_a_o,
  output logic [31:0]   fma0_req_b_o,
  output logic [31:0]   fma0_req_c_o,
  output logic [22:0]   fma0_req_tag_o,
  input  logic          fma0_rsp_valid_i,
  output logic          fma0_rsp_ready_o,
  input  logic [31:0]   fma0_rsp_result_i,
  input  logic [22:0]   fma0_rsp_tag_i,

  output logic          fma1_req_valid_o,
  input  logic          fma1_req_ready_i,
  output logic [31:0]   fma1_req_a_o,
  output logic [31:0]   fma1_req_b_o,
  output logic [31:0]   fma1_req_c_o,
  output logic [22:0]   fma1_req_tag_o,
  input  logic          fma1_rsp_valid_i,
  output logic          fma1_rsp_ready_o,
  input  logic [31:0]   fma1_rsp_result_i,
  input  logic [22:0]   fma1_rsp_tag_i,

  output logic          math_req_valid_o,
  input  logic          math_req_ready_i,
  output logic [3:0]    math_operation_o,
  output logic [31:0]   math_operand0_o,
  output logic [31:0]   math_operand1_o,
  input  logic          math_rsp_valid_i,
  output logic          math_rsp_ready_o,
  input  logic [31:0]   math_result_i
);
  import npu_complex_scaled_stream_pkg::*;
  scaled_quant_outputs_t a8,requant,selected;
  assign selected=fp32_requant_i ? requant : a8;
  assign task_ready_o=selected.task_ready_o;
  assign done_valid_o=selected.done_valid_o;
  assign done_status_o=selected.done_status_o;
  assign done_fault_addr_o=selected.done_fault_addr_o;
  assign done_progress_o=selected.done_progress_o;
  assign write_intent_o=selected.write_intent_o;
  assign write_intent_addr_o=selected.write_intent_addr_o;
  assign l1_req_valid_o=selected.l1_req_valid_o;
  assign l1_req_write_o=selected.l1_req_write_o;
  assign l1_req_addr_o=selected.l1_req_addr_o;
  assign l1_req_wdata_o=selected.l1_req_wdata_o;
  assign l1_req_wstrb_o=selected.l1_req_wstrb_o;
  assign l1_rsp_ready_o=selected.l1_rsp_ready_o;
  assign fma0_req_valid_o=selected.fma0_req_valid_o;
  assign fma0_req_a_o=selected.fma0_req_a_o;
  assign fma0_req_b_o=selected.fma0_req_b_o;
  assign fma0_req_c_o=selected.fma0_req_c_o;
  assign fma0_req_tag_o=selected.fma0_req_tag_o;
  assign fma0_rsp_ready_o=selected.fma0_rsp_ready_o;
  assign fma1_req_valid_o=selected.fma1_req_valid_o;
  assign fma1_req_a_o=selected.fma1_req_a_o;
  assign fma1_req_b_o=selected.fma1_req_b_o;
  assign fma1_req_c_o=selected.fma1_req_c_o;
  assign fma1_req_tag_o=selected.fma1_req_tag_o;
  assign fma1_rsp_ready_o=selected.fma1_rsp_ready_o;
  assign math_req_valid_o=selected.math_req_valid_o;
  assign math_operation_o=selected.math_operation_o;
  assign math_operand0_o=selected.math_operand0_o;
  assign math_operand1_o=selected.math_operand1_o;
  assign math_rsp_ready_o=selected.math_rsp_ready_o;
  npu_complex_dynamic_a8_stream u_a8(
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(task_valid_i && !fp32_requant_i),
    .task_ready_o(a8.task_ready_o),
    .desc_valid_i(desc_valid_i),
    .source_int8_i(source_int8_i),
    .src_base_i(src_base_i),
    .state_base_i(state_base_i),
    .dst_base_i(dst_base_i),
    .length_i(length_i),
    .done_valid_o(a8.done_valid_o),
    .done_ready_i(done_ready_i && !fp32_requant_i),
    .done_status_o(a8.done_status_o),
    .done_fault_addr_o(a8.done_fault_addr_o),
    .done_progress_o(a8.done_progress_o),
    .write_intent_o(a8.write_intent_o),
    .write_intent_addr_o(a8.write_intent_addr_o),
    .l1_req_valid_o(a8.l1_req_valid_o),
    .l1_req_ready_i(l1_req_ready_i && !fp32_requant_i),
    .l1_req_write_o(a8.l1_req_write_o),
    .l1_req_addr_o(a8.l1_req_addr_o),
    .l1_req_wdata_o(a8.l1_req_wdata_o),
    .l1_req_wstrb_o(a8.l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i && !fp32_requant_i),
    .l1_rsp_ready_o(a8.l1_rsp_ready_o),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .fma0_req_valid_o(a8.fma0_req_valid_o),
    .fma0_req_ready_i(fma0_req_ready_i && !fp32_requant_i),
    .fma0_req_a_o(a8.fma0_req_a_o),
    .fma0_req_b_o(a8.fma0_req_b_o),
    .fma0_req_c_o(a8.fma0_req_c_o),
    .fma0_req_tag_o(a8.fma0_req_tag_o),
    .fma0_rsp_valid_i(fma0_rsp_valid_i && !fp32_requant_i),
    .fma0_rsp_ready_o(a8.fma0_rsp_ready_o),
    .fma0_rsp_result_i(fma0_rsp_result_i),
    .fma0_rsp_tag_i(fma0_rsp_tag_i),
    .fma1_req_valid_o(a8.fma1_req_valid_o),
    .fma1_req_ready_i(fma1_req_ready_i && !fp32_requant_i),
    .fma1_req_a_o(a8.fma1_req_a_o),
    .fma1_req_b_o(a8.fma1_req_b_o),
    .fma1_req_c_o(a8.fma1_req_c_o),
    .fma1_req_tag_o(a8.fma1_req_tag_o),
    .fma1_rsp_valid_i(fma1_rsp_valid_i && !fp32_requant_i),
    .fma1_rsp_ready_o(a8.fma1_rsp_ready_o),
    .fma1_rsp_result_i(fma1_rsp_result_i),
    .fma1_rsp_tag_i(fma1_rsp_tag_i),
    .math_req_valid_o(a8.math_req_valid_o),
    .math_req_ready_i(math_req_ready_i && !fp32_requant_i),
    .math_operation_o(a8.math_operation_o),
    .math_operand0_o(a8.math_operand0_o),
    .math_operand1_o(a8.math_operand1_o),
    .math_rsp_valid_i(math_rsp_valid_i && !fp32_requant_i),
    .math_rsp_ready_o(a8.math_rsp_ready_o),
    .math_result_i(math_result_i));
  npu_complex_fp32_requant_stream #(.REUSE_SCALE_RECIPROCAL(REUSE_SCALE_RECIPROCAL)) u_requant(
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(task_valid_i && fp32_requant_i),
    .task_ready_o(requant.task_ready_o),
    .desc_valid_i(desc_valid_i),
    .src_base_i(src_base_i),
    .dst_base_i(dst_base_i),
    .length_i(length_i[8:0]),
    .done_valid_o(requant.done_valid_o),
    .done_ready_i(done_ready_i && fp32_requant_i),
    .done_status_o(requant.done_status_o),
    .done_fault_addr_o(requant.done_fault_addr_o),
    .done_progress_o(requant.done_progress_o),
    .write_intent_o(requant.write_intent_o),
    .write_intent_addr_o(requant.write_intent_addr_o),
    .l1_req_valid_o(requant.l1_req_valid_o),
    .l1_req_ready_i(l1_req_ready_i && fp32_requant_i),
    .l1_req_write_o(requant.l1_req_write_o),
    .l1_req_addr_o(requant.l1_req_addr_o),
    .l1_req_wdata_o(requant.l1_req_wdata_o),
    .l1_req_wstrb_o(requant.l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i && fp32_requant_i),
    .l1_rsp_ready_o(requant.l1_rsp_ready_o),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .fma0_req_valid_o(requant.fma0_req_valid_o),
    .fma0_req_ready_i(fma0_req_ready_i && fp32_requant_i),
    .fma0_req_a_o(requant.fma0_req_a_o),
    .fma0_req_b_o(requant.fma0_req_b_o),
    .fma0_req_c_o(requant.fma0_req_c_o),
    .fma0_req_tag_o(requant.fma0_req_tag_o),
    .fma0_rsp_valid_i(fma0_rsp_valid_i && fp32_requant_i),
    .fma0_rsp_ready_o(requant.fma0_rsp_ready_o),
    .fma0_rsp_result_i(fma0_rsp_result_i),
    .fma0_rsp_tag_i(fma0_rsp_tag_i),
    .fma1_req_valid_o(requant.fma1_req_valid_o),
    .fma1_req_ready_i(fma1_req_ready_i && fp32_requant_i),
    .fma1_req_a_o(requant.fma1_req_a_o),
    .fma1_req_b_o(requant.fma1_req_b_o),
    .fma1_req_c_o(requant.fma1_req_c_o),
    .fma1_req_tag_o(requant.fma1_req_tag_o),
    .fma1_rsp_valid_i(fma1_rsp_valid_i && fp32_requant_i),
    .fma1_rsp_ready_o(requant.fma1_rsp_ready_o),
    .fma1_rsp_result_i(fma1_rsp_result_i),
    .fma1_rsp_tag_i(fma1_rsp_tag_i),
    .math_req_valid_o(requant.math_req_valid_o),
    .math_req_ready_i(math_req_ready_i && fp32_requant_i),
    .math_operation_o(requant.math_operation_o),
    .math_operand0_o(requant.math_operand0_o),
    .math_operand1_o(requant.math_operand1_o),
    .math_rsp_valid_i(math_rsp_valid_i && fp32_requant_i),
    .math_rsp_ready_o(requant.math_rsp_ready_o),
    .math_result_i(math_result_i),
    .qparams_base_i,.dst_dtype_i,.compact_a_i);
endmodule
