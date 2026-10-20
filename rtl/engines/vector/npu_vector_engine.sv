module npu_vector_engine #(
  parameter bit FAST_MUL_ENABLE = 1'b1
) (
  input  logic          clk_i,
  input  logic          reset_n,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,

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

  output logic          fast_pair_req_valid_o,
  input  logic          fast_pair_req_ready_i,
  output logic [20:0]   fast_pair_src0_addr_o,
  output logic [20:0]   fast_pair_src1_addr_o,
  input  logic          fast_pair_src0_rsp_valid_i,
  output logic          fast_pair_src0_rsp_ready_o,
  input  logic [63:0]   fast_pair_src0_rsp_rdata_i,
  input  logic [2:0]    fast_pair_src0_rsp_status_i,
  input  logic          fast_pair_src1_rsp_valid_i,
  output logic          fast_pair_src1_rsp_ready_o,
  input  logic [63:0]   fast_pair_src1_rsp_rdata_i,
  input  logic [2:0]    fast_pair_src1_rsp_status_i,

  output logic          pe_req_valid_o,
  input  logic          pe_req_ready_i,
  output logic [10:0]   pe_req_local_tag_o,
  output logic          pe_req_elementwise_o,
  output logic [1:0]    pe_req_dtype_a_o,
  output logic [1:0]    pe_req_dtype_b_o,
  output logic [3:0]    pe_req_group_enable_o,
  output logic [255:0]  pe_req_operand_a_o,
  output logic [255:0]  pe_req_operand_b_o,

  input  logic          pe_rsp_valid_i,
  input  logic [10:0]   pe_rsp_local_tag_i,
  input  logic          pe_rsp_elementwise_i,
  input  logic [1:0]    pe_rsp_dtype_a_i,
  input  logic [1:0]    pe_rsp_dtype_b_i,
  input  logic [3:0]    pe_rsp_group_enable_i,
  input  logic          pe_rsp_pair_valid_i,
  input  logic          pe_rsp_error_i,
  input  logic [255:0]  pe_rsp_dot_contributions_i,
  input  logic [4:0]    pe_rsp_element_count_i,
  input  logic [511:0]  pe_rsp_elements_i
);

  logic          ctrl_l1_req_valid;
  logic          ctrl_l1_req_write;
  logic [20:0]   ctrl_l1_req_addr;
  logic          ctrl_l1_rsp_ready;
  logic [3:0]    dp_l1_capture_select;
  logic          dp_l1_capture_valid;
  logic          dp_mask_default;
  logic          dp_result_zero;
  logic          dp_exec_issue;
  logic          dp_mul_start;
  logic          dp_mul_rsp_active;
  logic          dp_fast_rsp_active;
  logic          dp_fast_write;
  logic [1:0]    dp_pe_issue_mode;
  logic [1:0]    dp_fast_mul_group;
  logic [3:0]    dp_fast_write_index;
  logic [4:0]    dp_fast_beat_element_count;
  logic [7:0]    dp_opcode;
  logic [1:0]    dp_src0_dtype;
  logic [1:0]    dp_src1_dtype;
  logic [1:0]    dp_src2_dtype;
  logic [1:0]    dp_dst_dtype;
  logic [2:0]    dp_compare_mode;
  logic [1:0]    dp_overflow_mode;
  logic signed [31:0] dp_scalar0;
  logic signed [31:0] dp_scalar1;
  logic          dp_src1_from_scalar;
  logic          dp_src2_from_scalar;
  logic [2:0]    dp_src0_byte_offset;
  logic [2:0]    dp_src1_byte_offset;
  logic [2:0]    dp_src2_byte_offset;
  logic [2:0]    dp_dst_byte_offset;
  logic [2:0]    dp_mask_byte_offset;
  logic          dp_src0_nibble_high;
  logic          dp_src1_nibble_high;
  logic          dp_src2_nibble_high;
  logic          dp_dst_nibble_high;
  logic          dp_int4_capture_low;
  logic [7:0]    dp_mask_rsp_byte;
  logic          dp_exec_valid;
  logic          dp_exec_fault;
  logic          dp_mul_protocol_error;
  logic          dp_mul_numeric_fault;
  logic          dp_mul_continue;
  logic          dp_fast_protocol_error;
  logic [63:0]   dp_write_wdata;
  logic [7:0]    dp_write_wstrb;
  logic [63:0]   dp_fast_write_wdata;
  logic [7:0]    dp_fast_write_wstrb;
  wire           unused_pe_dot_contributions =
    ^pe_rsp_dot_contributions_i;

  npu_vector_controller #(
    .FAST_MUL_ENABLE(FAST_MUL_ENABLE)
  ) u_controller (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(task_valid_i),
    .task_ready_o(task_ready_o),
    .opcode_i(opcode_i),
    .command_id_i(command_id_i),
    .desc_i(desc_i),
    .done_valid_o(done_valid_o),
    .done_ready_i(done_ready_i),
    .done_status_o(done_status_o),
    .done_fault_addr_o(done_fault_addr_o),
    .done_progress_o(done_progress_o),
    .l1_req_valid_o(ctrl_l1_req_valid),
    .l1_req_ready_i(l1_req_ready_i),
    .l1_req_write_o(ctrl_l1_req_write),
    .l1_req_addr_o(ctrl_l1_req_addr),
    .l1_rsp_valid_i(l1_rsp_valid_i),
    .l1_rsp_ready_o(ctrl_l1_rsp_ready),
    .l1_rsp_status_i(l1_rsp_status_i),
    .fast_pair_req_valid_o(fast_pair_req_valid_o),
    .fast_pair_req_ready_i(fast_pair_req_ready_i),
    .fast_pair_src0_addr_o(fast_pair_src0_addr_o),
    .fast_pair_src1_addr_o(fast_pair_src1_addr_o),
    .fast_pair_src0_rsp_valid_i(fast_pair_src0_rsp_valid_i),
    .fast_pair_src0_rsp_ready_o(fast_pair_src0_rsp_ready_o),
    .fast_pair_src0_rsp_status_i(fast_pair_src0_rsp_status_i),
    .fast_pair_src1_rsp_valid_i(fast_pair_src1_rsp_valid_i),
    .fast_pair_src1_rsp_ready_o(fast_pair_src1_rsp_ready_o),
    .fast_pair_src1_rsp_status_i(fast_pair_src1_rsp_status_i),
    .pe_req_ready_i(pe_req_ready_i),
    .pe_rsp_valid_i(pe_rsp_valid_i),
    .dp_mask_rsp_byte_i(dp_mask_rsp_byte),
    .dp_exec_valid_i(dp_exec_valid),
    .dp_exec_fault_i(dp_exec_fault),
    .dp_mul_protocol_error_i(dp_mul_protocol_error),
    .dp_mul_numeric_fault_i(dp_mul_numeric_fault),
    .dp_mul_continue_i(dp_mul_continue),
    .dp_fast_protocol_error_i(dp_fast_protocol_error),
    .dp_l1_capture_select_o(dp_l1_capture_select),
    .dp_l1_capture_valid_o(dp_l1_capture_valid),
    .dp_mask_default_o(dp_mask_default),
    .dp_result_zero_o(dp_result_zero),
    .dp_exec_issue_o(dp_exec_issue),
    .dp_mul_start_o(dp_mul_start),
    .dp_mul_rsp_active_o(dp_mul_rsp_active),
    .dp_fast_rsp_active_o(dp_fast_rsp_active),
    .dp_fast_write_o(dp_fast_write),
    .dp_pe_issue_mode_o(dp_pe_issue_mode),
    .dp_fast_mul_group_o(dp_fast_mul_group),
    .dp_fast_write_index_o(dp_fast_write_index),
    .dp_fast_beat_element_count_o(dp_fast_beat_element_count),
    .dp_opcode_o(dp_opcode),
    .dp_src0_dtype_o(dp_src0_dtype),
    .dp_src1_dtype_o(dp_src1_dtype),
    .dp_src2_dtype_o(dp_src2_dtype),
    .dp_dst_dtype_o(dp_dst_dtype),
    .dp_compare_mode_o(dp_compare_mode),
    .dp_overflow_mode_o(dp_overflow_mode),
    .dp_scalar0_o(dp_scalar0),
    .dp_scalar1_o(dp_scalar1),
    .dp_src1_from_scalar_o(dp_src1_from_scalar),
    .dp_src2_from_scalar_o(dp_src2_from_scalar),
    .dp_src0_byte_offset_o(dp_src0_byte_offset),
    .dp_src1_byte_offset_o(dp_src1_byte_offset),
    .dp_src2_byte_offset_o(dp_src2_byte_offset),
    .dp_dst_byte_offset_o(dp_dst_byte_offset),
    .dp_mask_byte_offset_o(dp_mask_byte_offset),
    .dp_src0_nibble_high_o(dp_src0_nibble_high),
    .dp_src1_nibble_high_o(dp_src1_nibble_high),
    .dp_src2_nibble_high_o(dp_src2_nibble_high),
    .dp_dst_nibble_high_o(dp_dst_nibble_high),
    .dp_int4_capture_low_o(dp_int4_capture_low)
  );

  npu_vector_datapath u_datapath (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .l1_capture_select_i(dp_l1_capture_select),
    .l1_capture_valid_i(dp_l1_capture_valid),
    .l1_rdata_i(l1_rsp_rdata_i),
    .mask_default_i(dp_mask_default),
    .result_zero_i(dp_result_zero),
    .exec_issue_i(dp_exec_issue),
    .mul_start_i(dp_mul_start),
    .mul_rsp_active_i(dp_mul_rsp_active),
    .fast_rsp_active_i(dp_fast_rsp_active),
    .pe_issue_mode_i(dp_pe_issue_mode),
    .fast_mul_group_i(dp_fast_mul_group),
    .fast_write_index_i(dp_fast_write_index),
    .fast_beat_element_count_i(dp_fast_beat_element_count),
    .opcode_i(dp_opcode),
    .src0_dtype_i(dp_src0_dtype),
    .src1_dtype_i(dp_src1_dtype),
    .src2_dtype_i(dp_src2_dtype),
    .dst_dtype_i(dp_dst_dtype),
    .compare_mode_i(dp_compare_mode),
    .overflow_mode_i(dp_overflow_mode),
    .scalar0_i(dp_scalar0),
    .scalar1_i(dp_scalar1),
    .src1_from_scalar_i(dp_src1_from_scalar),
    .src2_from_scalar_i(dp_src2_from_scalar),
    .src0_byte_offset_i(dp_src0_byte_offset),
    .src1_byte_offset_i(dp_src1_byte_offset),
    .src2_byte_offset_i(dp_src2_byte_offset),
    .dst_byte_offset_i(dp_dst_byte_offset),
    .mask_byte_offset_i(dp_mask_byte_offset),
    .src0_nibble_high_i(dp_src0_nibble_high),
    .src1_nibble_high_i(dp_src1_nibble_high),
    .src2_nibble_high_i(dp_src2_nibble_high),
    .dst_nibble_high_i(dp_dst_nibble_high),
    .int4_capture_low_i(dp_int4_capture_low),
    .fast_src0_capture_valid_i(
      fast_pair_src0_rsp_valid_i && fast_pair_src0_rsp_ready_o &&
      fast_pair_src0_rsp_status_i == 3'd0
    ),
    .fast_src0_capture_data_i(fast_pair_src0_rsp_rdata_i),
    .fast_src1_capture_valid_i(
      fast_pair_src1_rsp_valid_i && fast_pair_src1_rsp_ready_o &&
      fast_pair_src1_rsp_status_i == 3'd0
    ),
    .fast_src1_capture_data_i(fast_pair_src1_rsp_rdata_i),
    .mask_rsp_byte_o(dp_mask_rsp_byte),
    .exec_valid_o(dp_exec_valid),
    .exec_fault_o(dp_exec_fault),
    .mul_protocol_error_o(dp_mul_protocol_error),
    .mul_numeric_fault_o(dp_mul_numeric_fault),
    .mul_continue_o(dp_mul_continue),
    .fast_protocol_error_o(dp_fast_protocol_error),
    .write_wdata_o(dp_write_wdata),
    .write_wstrb_o(dp_write_wstrb),
    .fast_write_wdata_o(dp_fast_write_wdata),
    .fast_write_wstrb_o(dp_fast_write_wstrb),
    .pe_req_valid_o(pe_req_valid_o),
    .pe_req_local_tag_o(pe_req_local_tag_o),
    .pe_req_elementwise_o(pe_req_elementwise_o),
    .pe_req_dtype_a_o(pe_req_dtype_a_o),
    .pe_req_dtype_b_o(pe_req_dtype_b_o),
    .pe_req_group_enable_o(pe_req_group_enable_o),
    .pe_req_operand_a_o(pe_req_operand_a_o),
    .pe_req_operand_b_o(pe_req_operand_b_o),
    .pe_rsp_valid_i(pe_rsp_valid_i),
    .pe_rsp_local_tag_i(pe_rsp_local_tag_i),
    .pe_rsp_elementwise_i(pe_rsp_elementwise_i),
    .pe_rsp_dtype_a_i(pe_rsp_dtype_a_i),
    .pe_rsp_dtype_b_i(pe_rsp_dtype_b_i),
    .pe_rsp_group_enable_i(pe_rsp_group_enable_i),
    .pe_rsp_pair_valid_i(pe_rsp_pair_valid_i),
    .pe_rsp_error_i(pe_rsp_error_i),
    .pe_rsp_element_count_i(pe_rsp_element_count_i),
    .pe_rsp_elements_i(pe_rsp_elements_i)
  );

  assign l1_req_valid_o = ctrl_l1_req_valid;
  assign l1_req_write_o = ctrl_l1_req_write;
  assign l1_req_addr_o = ctrl_l1_req_addr;
  assign l1_rsp_ready_o = ctrl_l1_rsp_ready;
  assign l1_req_wdata_o = dp_fast_write ?
    dp_fast_write_wdata : dp_write_wdata;
  assign l1_req_wstrb_o = dp_fast_write ?
    dp_fast_write_wstrb : dp_write_wstrb;

endmodule
