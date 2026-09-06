module npu_complex_engine (
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          external_write_hazard_i,
  output logic          write_intent_o,
  output logic [19:0]   write_intent_addr_o,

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
  output logic [19:0]   l1_req_addr_o,
  output logic [63:0]   l1_req_wdata_o,
  output logic [7:0]    l1_req_wstrb_o,
  input  logic          l1_rsp_valid_i,
  output logic          l1_rsp_ready_o,
  input  logic [63:0]   l1_rsp_rdata_i,
  input  logic [2:0]    l1_rsp_status_i
);

  logic                 mem_req_valid;
  logic                 mem_req_ready;
  logic                 mem_req_write;
  logic [2:0]           mem_req_kind;
  logic [19:0]          mem_req_addr;
  logic [1:0]           mem_req_dtype;
  logic signed [31:0]   mem_req_value;
  logic                 mem_rsp_valid;
  logic                 mem_rsp_ready;
  logic [2:0]           mem_rsp_status;
  logic signed [63:0]   mem_rsp_element;
  logic                 mem_rsp_mask_nonzero;
  logic signed [31:0]   src0_value;
  logic signed [31:0]   src1_value;
  logic signed [31:0]   src2_value;
  logic                 mask_value;
  logic                 math_req_valid;
  logic                 math_req_ready;
  logic [3:0]           math_operation;
  logic [31:0]          math_operand0;
  logic [31:0]          math_operand1;
  logic                 math_rsp_valid;
  logic                 math_rsp_ready;
  logic [31:0]          math_rsp_result;
  logic                 rope_req_valid;
  logic                 rope_req_ready;
  logic signed [15:0]   rope_x0;
  logic signed [15:0]   rope_x1;
  logic signed [15:0]   rope_cos;
  logic signed [15:0]   rope_sin;
  logic [19:0]          rope_dst0_addr;
  logic [19:0]          rope_dst1_addr;
  logic                 rope_rsp_valid;
  logic                 rope_rsp_ready;
  logic signed [15:0]   rope_y0;
  logic signed [15:0]   rope_y1;
  logic [19:0]          rope_rsp_dst0_addr;
  logic [19:0]          rope_rsp_dst1_addr;

  logic [50:0] input_word;
  logic [31:0] metadata_rsp_value;
  wire [63:0] unused_source_response_element;
  wire unused_command_id = ^command_id_i;
  wire unused_desc_tail = ^desc_i[2047:1632];
  assign mem_rsp_element = {{32{metadata_rsp_value[31]}}, metadata_rsp_value};
  // Write is asserted only in ST_WRITE_REQ. Expose intent and the registered
  // destination independently of the input lookup for other engines' RAW
  // checks. A malformed write may conservatively block a lookup, but cannot
  // issue a memory request.
  assign write_intent_o = mem_req_write;

  npu_complex_controller u_controller (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(task_valid_i),
    .task_ready_o(task_ready_o),
    .opcode_i(opcode_i),
    .desc_i(desc_i[1631:0]),
    .done_valid_o(done_valid_o),
    .done_ready_i(done_ready_i),
    .done_status_o(done_status_o),
    .done_fault_addr_o(done_fault_addr_o),
    .done_progress_o(done_progress_o),
    .mem_req_valid_o(mem_req_valid),
    .mem_req_ready_i(mem_req_ready),
    .mem_req_write_o(mem_req_write),
    .mem_req_kind_o(mem_req_kind),
    .mem_req_addr_o(mem_req_addr),
    .input_word_o(input_word),
    .write_intent_addr_o(write_intent_addr_o),
    .mem_req_dtype_o(mem_req_dtype),
    .mem_req_value_o(mem_req_value),
    .mem_rsp_valid_i(mem_rsp_valid),
    .mem_rsp_ready_o(mem_rsp_ready),
    .mem_rsp_status_i(mem_rsp_status),
    .mem_rsp_element_i(mem_rsp_element),
    .mem_rsp_mask_nonzero_i(mem_rsp_mask_nonzero),
    .src0_value_i(src0_value),
    .src1_value_i(src1_value),
    .src2_value_i(src2_value),
    .mask_value_i(mask_value),
    .math_req_valid_o(math_req_valid),
    .math_req_ready_i(math_req_ready),
    .math_operation_o(math_operation),
    .math_operand0_o(math_operand0),
    .math_operand1_o(math_operand1),
    .math_rsp_valid_i(math_rsp_valid),
    .math_rsp_ready_o(math_rsp_ready),
    .math_rsp_result_i(math_rsp_result),
    .rope_req_valid_o(rope_req_valid),
    .rope_req_ready_i(rope_req_ready),
    .rope_x0_o(rope_x0),
    .rope_x1_o(rope_x1),
    .rope_cos_o(rope_cos),
    .rope_sin_o(rope_sin),
    .rope_dst0_addr_o(rope_dst0_addr),
    .rope_dst1_addr_o(rope_dst1_addr),
    .rope_rsp_valid_i(rope_rsp_valid),
    .rope_rsp_ready_o(rope_rsp_ready),
    .rope_y0_i(rope_y0),
    .rope_y1_i(rope_y1),
    .rope_rsp_dst0_addr_i(rope_rsp_dst0_addr),
    .rope_rsp_dst1_addr_i(rope_rsp_dst1_addr)
  );

  npu_complex_rope_pipeline u_rope_pipeline (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(task_valid_i && task_ready_o),
    .s_valid_i(rope_req_valid),
    .s_ready_o(rope_req_ready),
    .s_x0_i(rope_x0),
    .s_x1_i(rope_x1),
    .s_cos_i(rope_cos),
    .s_sin_i(rope_sin),
    .s_dst0_addr_i(rope_dst0_addr),
    .s_dst1_addr_i(rope_dst1_addr),
    .m_valid_o(rope_rsp_valid),
    .m_ready_i(rope_rsp_ready),
    .m_y0_o(rope_y0),
    .m_y1_o(rope_y1),
    .m_dst0_addr_o(rope_rsp_dst0_addr),
    .m_dst1_addr_o(rope_rsp_dst1_addr)
  );

  npu_complex_datapath u_datapath (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_start_i(task_valid_i && task_ready_o),
    .external_write_hazard_i(external_write_hazard_i),
    .mem_req_valid_i(mem_req_valid),
    .mem_req_ready_o(mem_req_ready),
    .mem_req_write_i(mem_req_write),
    .mem_req_kind_i(mem_req_kind),
    .mem_req_addr_i(mem_req_addr),
    .input_word_i(input_word),
    .mem_req_dtype_i(mem_req_dtype),
    .mem_req_value_i(mem_req_value),
    .mem_rsp_valid_o(mem_rsp_valid),
    .mem_rsp_ready_i(mem_rsp_ready),
    .mem_rsp_status_o(mem_rsp_status),
    .mem_rsp_element_o(unused_source_response_element),
    .metadata_rsp_value_o(metadata_rsp_value),
    .mem_rsp_mask_nonzero_o(mem_rsp_mask_nonzero),
    .src0_value_o(src0_value),
    .src1_value_o(src1_value),
    .src2_value_o(src2_value),
    .mask_value_o(mask_value),
    .math_req_valid_i(math_req_valid),
    .math_req_ready_o(math_req_ready),
    .math_operation_i(math_operation),
    .math_operand0_i(math_operand0),
    .math_operand1_i(math_operand1),
    .math_rsp_valid_o(math_rsp_valid),
    .math_rsp_ready_i(math_rsp_ready),
    .math_rsp_result_o(math_rsp_result),
    .l1_req_valid_o(l1_req_valid_o),
    .l1_req_ready_i(l1_req_ready_i),
    .l1_req_write_o(l1_req_write_o),
    .l1_req_addr_o(l1_req_addr_o),
    .l1_req_wdata_o(l1_req_wdata_o),
    .l1_req_wstrb_o(l1_req_wstrb_o),
    .l1_rsp_valid_i(l1_rsp_valid_i),
    .l1_rsp_ready_o(l1_rsp_ready_o),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i)
  );

endmodule
