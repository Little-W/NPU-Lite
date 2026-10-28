// 标量控制、请求 FIFO、RoPE 流水和共享数学 sequencer 连接。保留原请求优先级、流水级和回压传播。
module npu_complex_legacy_path #(
  parameter bit ENABLE_LEGACY_SLOW_CONTROLLER = 1'b1,
  parameter bit ENABLE_QWEN_NORM_ONLY_CONTROLLER = 1'b0,
  parameter bit ENABLE_GENERIC_SOFTMAX_STAT = 1'b1
) (
  input logic clk_i,
  input logic reset_n,
  input npu_complex_engine_partition_pkg::complex_legacy_path_req_t req_i,
  output npu_complex_engine_partition_pkg::complex_legacy_path_rsp_t rsp_o
);
  import npu_engine_pkg::*;
  import npu_complex_engine_partition_pkg::*;
  logic [47:0] controller_done_fault_addr ;
  logic [63:0] controller_done_progress ;
  logic [7:0] controller_done_status ;
  logic  controller_done_valid ;
  logic [20:0] controller_l1_req_addr ;
  logic  controller_l1_req_valid ;
  logic [63:0] controller_l1_req_wdata ;
  logic  controller_l1_req_write ;
  logic [7:0] controller_l1_req_wstrb ;
  logic  controller_l1_rsp_ready ;
  logic  controller_task_ready ;
  logic  controller_task_valid ;
  logic [53:0] ctl_input_word ;
  logic [31:0] ctl_math_operand0 ;
  logic [31:0] ctl_math_operand1 ;
  logic [3:0] ctl_math_operation ;
  logic  ctl_math_req_ready ;
  logic  ctl_math_req_valid ;
  logic [20:0] ctl_mem_req_addr ;
  logic [1:0] ctl_mem_req_dtype ;
  logic [2:0] ctl_mem_req_kind ;
  logic  ctl_mem_req_ready ;
  logic  ctl_mem_req_valid ;
  logic signed [31:0] ctl_mem_req_value ;
  logic  ctl_mem_req_write ;
  logic [31:0] datapath_math_operand0 ;
  logic [31:0] datapath_math_operand1 ;
  logic [3:0] datapath_math_operation ;
  logic  datapath_math_req_ready ;
  logic  datapath_math_req_valid ;
  logic  datapath_math_rsp_ready ;
  logic [31:0] datapath_math_rsp_result ;
  logic  datapath_math_rsp_valid ;
  logic [1631:0] desc_route_q ;
  logic  done_ready_i ;
  logic  external_write_hazard_i ;
  logic [31:0] fp_alu_operand0 ;
  logic [31:0] fp_alu_operand1 ;
  logic [1:0] fp_alu_operation ;
  logic  fp_alu_req_ready ;
  logic  fp_alu_req_valid ;
  logic  fp_alu_rsp_ready ;
  logic [31:0] fp_alu_rsp_result ;
  logic  fp_alu_rsp_valid ;
  logic [53:0] input_word ;
  logic  mask_value ;
  logic [31:0] math_operand0 ;
  logic [31:0] math_operand1 ;
  logic [3:0] math_operation ;
  logic  math_req_ready ;
  logic  math_req_valid ;
  logic  math_rsp_ready ;
  logic [31:0] math_rsp_result ;
  logic  math_rsp_valid ;
  logic [20:0] mem_req_addr ;
  logic [1:0] mem_req_dtype ;
  logic [2:0] mem_req_kind ;
  logic  mem_req_ready ;
  logic  mem_req_valid ;
  logic signed [31:0] mem_req_value ;
  logic  mem_req_write ;
  logic signed [63:0] mem_rsp_element ;
  logic  mem_rsp_mask_nonzero ;
  logic  mem_rsp_ready ;
  logic [2:0] mem_rsp_status ;
  logic  mem_rsp_valid ;
  logic [31:0] metadata_rsp_value ;
  logic [7:0] opcode_route_q ;
  logic [20:0] qact_lut_cache_params_addr ;
  logic  qact_lut_cache_valid ;
  logic [7:0] qact_lut_index0 ;
  logic [7:0] qact_lut_index1 ;
  logic [7:0] qact_lut_index2 ;
  logic [7:0] qact_lut_index3 ;
  logic [7:0] qact_lut_index4 ;
  logic [7:0] qact_lut_index5 ;
  logic [7:0] qact_lut_index6 ;
  logic [7:0] qact_lut_index7 ;
  logic  qact_lut_read_valid ;
  logic [7:0] qact_lut_value0 ;
  logic [7:0] qact_lut_value1 ;
  logic [7:0] qact_lut_value2 ;
  logic [7:0] qact_lut_value3 ;
  logic [7:0] qact_lut_value4 ;
  logic [7:0] qact_lut_value5 ;
  logic [7:0] qact_lut_value6 ;
  logic [7:0] qact_lut_value7 ;
  logic signed [15:0] rope_cos ;
  logic [20:0] rope_dst0_addr ;
  logic [20:0] rope_dst1_addr ;
  logic  rope_req_ready ;
  logic  rope_req_valid ;
  logic [20:0] rope_rsp_dst0_addr ;
  logic [20:0] rope_rsp_dst1_addr ;
  logic  rope_rsp_ready ;
  logic  rope_rsp_valid ;
  logic signed [15:0] rope_sin ;
  logic signed [15:0] rope_x0 ;
  logic signed [15:0] rope_x1 ;
  logic signed [15:0] rope_y0 ;
  logic signed [15:0] rope_y1 ;
  logic [1:0] rope_saturated;
  logic  slow_l1_req_ready ;
  logic [63:0] slow_l1_rsp_rdata ;
  logic [2:0] slow_l1_rsp_status ;
  logic  slow_l1_rsp_valid ;
  logic [67:0] slow_math_req_fifo_data ;
  localparam int SLOW_MEM_W = 1+3+21+54+2+32;
  logic [SLOW_MEM_W-1:0] slow_mem_req_fifo_data ;
  logic  slow_task_start ;
  logic [7:0] source_response_element ;
  logic signed [31:0] src0_value ;
  logic signed [31:0] src1_value ;
  logic signed [31:0] src2_value ;
  logic  stream_selected_q ;
  logic  task_active_q ;

  assign controller_task_valid = req_i.controller_task_valid;
  assign datapath_math_operand0 = req_i.datapath_math_operand0;
  assign datapath_math_operand1 = req_i.datapath_math_operand1;
  assign datapath_math_operation = req_i.datapath_math_operation;
  assign datapath_math_req_valid = req_i.datapath_math_req_valid;
  assign datapath_math_rsp_ready = req_i.datapath_math_rsp_ready;
  assign desc_route_q = req_i.desc_route_q;
  assign done_ready_i = req_i.done_ready_i;
  assign external_write_hazard_i = req_i.external_write_hazard_i;
  assign fp_alu_req_ready = req_i.fp_alu_req_ready;
  assign fp_alu_rsp_result = req_i.fp_alu_rsp_result;
  assign fp_alu_rsp_valid = req_i.fp_alu_rsp_valid;
  assign math_req_ready = req_i.math_req_ready;
  assign math_rsp_result = req_i.math_rsp_result;
  assign math_rsp_valid = req_i.math_rsp_valid;
  assign opcode_route_q = req_i.opcode_route_q;
  assign qact_lut_index0 = req_i.qact_lut_index0;
  assign qact_lut_index1 = req_i.qact_lut_index1;
  assign qact_lut_index2 = req_i.qact_lut_index2;
  assign qact_lut_index3 = req_i.qact_lut_index3;
  assign qact_lut_index4 = req_i.qact_lut_index4;
  assign qact_lut_index5 = req_i.qact_lut_index5;
  assign qact_lut_index6 = req_i.qact_lut_index6;
  assign qact_lut_index7 = req_i.qact_lut_index7;
  assign qact_lut_read_valid = req_i.qact_lut_read_valid;
  assign slow_l1_req_ready = req_i.slow_l1_req_ready;
  assign slow_l1_rsp_rdata = req_i.slow_l1_rsp_rdata;
  assign slow_l1_rsp_status = req_i.slow_l1_rsp_status;
  assign slow_l1_rsp_valid = req_i.slow_l1_rsp_valid;
  assign slow_task_start = req_i.slow_task_start;
  assign stream_selected_q = req_i.stream_selected_q;
  assign task_active_q = req_i.task_active_q;
  assign mem_rsp_element = {{32{metadata_rsp_value[31]}}, metadata_rsp_value};
  generate
  if (ENABLE_LEGACY_SLOW_CONTROLLER ||
      ENABLE_QWEN_NORM_ONLY_CONTROLLER) begin : g_slow_controller
  logic ctl_math_response_valid,ctl_math_response_ready;
  logic [31:0] ctl_math_response_result;
  // 响应先进入标准FIFO，截断recipe结果→控制器clip/模式选择→下一请求的长组合路径。
  // clear只丢弃旧任务；数据不复位，valid/ready保护响应与顺序。
  npu_sync_fifo #(.WIDTH(32),.DEPTH(2),.CUT_READY(1'b1)) u_slow_math_response_fifo (
    .clk_i,.reset_n,.clear_i(slow_task_start),
    .s_valid_i(math_rsp_valid),.s_ready_o(math_rsp_ready),.s_data_i(math_rsp_result),
    .m_valid_o(ctl_math_response_valid),.m_ready_i(ctl_math_response_ready),
    .m_data_o(ctl_math_response_result),.empty_after_o());
  npu_complex_controller #(
    .INPUT_STABLE_FOR_TASK(1'b1),
    .ENABLE_GENERIC_SOFTMAX_STAT(ENABLE_GENERIC_SOFTMAX_STAT),
    .ENABLE_RAW_FP32_NORM(ENABLE_LEGACY_SLOW_CONTROLLER),
    .ENABLE_LAYER_NORM(ENABLE_LEGACY_SLOW_CONTROLLER)
  ) u_controller (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(controller_task_valid),
    .task_ready_o(controller_task_ready),
    .opcode_i(ENABLE_QWEN_NORM_ONLY_CONTROLLER &&
        !ENABLE_LEGACY_SLOW_CONTROLLER ? NPU_COMPLEX_NORM : opcode_route_q),
    .desc_i(desc_route_q[1631:0]),
    .done_valid_o(controller_done_valid),
    .done_ready_i(task_active_q && !stream_selected_q && done_ready_i),
    .done_status_o(controller_done_status),
    .done_fault_addr_o(controller_done_fault_addr),
    .done_progress_o(controller_done_progress),
    .mem_req_valid_o(ctl_mem_req_valid),
    .mem_req_ready_i(ctl_mem_req_ready),
    .mem_req_write_o(ctl_mem_req_write),
    .mem_req_kind_o(ctl_mem_req_kind),
    .mem_req_addr_o(ctl_mem_req_addr),
    .input_word_o(ctl_input_word),
    .write_intent_addr_o(),
    .mem_req_dtype_o(ctl_mem_req_dtype),
    .mem_req_value_o(ctl_mem_req_value),
    .mem_rsp_valid_i(mem_rsp_valid),
    .mem_rsp_ready_o(mem_rsp_ready),
    .mem_rsp_status_i(mem_rsp_status),
    .mem_rsp_element_i(mem_rsp_element),
    .mem_rsp_mask_nonzero_i(mem_rsp_mask_nonzero),
    .src0_value_i(src0_value),
    .src1_value_i(src1_value),
    .src2_value_i(src2_value),
    .mask_value_i(mask_value),
    .math_req_valid_o(ctl_math_req_valid),
    .math_req_ready_i(ctl_math_req_ready),
    .math_operation_o(ctl_math_operation),
    .math_operand0_o(ctl_math_operand0),
    .math_operand1_o(ctl_math_operand1),
    .math_rsp_valid_i(ctl_math_response_valid),
    .math_rsp_ready_o(ctl_math_response_ready),
    .math_rsp_result_i(ctl_math_response_result),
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
    .rope_rsp_dst1_addr_i(rope_rsp_dst1_addr),
    .qact_lut_cache_valid_o(qact_lut_cache_valid),
    .qact_lut_cache_params_addr_o(qact_lut_cache_params_addr),
    .qact_source_byte_i(source_response_element),
    .qact_lut_read_valid_i(qact_lut_read_valid),
    .qact_lut_index0_i(qact_lut_index0),
    .qact_lut_index1_i(qact_lut_index1),
    .qact_lut_index2_i(qact_lut_index2),
    .qact_lut_index3_i(qact_lut_index3),
    .qact_lut_index4_i(qact_lut_index4),
    .qact_lut_index5_i(qact_lut_index5),
    .qact_lut_index6_i(qact_lut_index6),
    .qact_lut_index7_i(qact_lut_index7),
    .qact_lut_value0_o(qact_lut_value0),
    .qact_lut_value1_o(qact_lut_value1),
    .qact_lut_value2_o(qact_lut_value2),
    .qact_lut_value3_o(qact_lut_value3),
    .qact_lut_value4_o(qact_lut_value4),
    .qact_lut_value5_o(qact_lut_value5),
    .qact_lut_value6_o(qact_lut_value6),
    .qact_lut_value7_o(qact_lut_value7)
  );

  // Register legacy element requests before cache lookup. This isolates the
  // controller's descriptor/state decode from the datapath and external L1
  // arbitration while preserving its single-outstanding-request protocol.
  npu_sync_fifo #(.WIDTH(SLOW_MEM_W), .DEPTH(2), .CUT_READY(1'b1))
      u_slow_mem_request_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(slow_task_start),
    .s_valid_i(ctl_mem_req_valid), .s_ready_o(ctl_mem_req_ready),
    .s_data_i({ctl_mem_req_write, ctl_mem_req_kind, ctl_mem_req_addr,
               ctl_input_word, ctl_mem_req_dtype, ctl_mem_req_value}),
    .m_valid_o(mem_req_valid), .m_ready_i(mem_req_ready),
    .m_data_o(slow_mem_req_fifo_data),
    .empty_after_o()
  );
  assign {mem_req_write, mem_req_kind, mem_req_addr, input_word,
          mem_req_dtype, mem_req_value} = slow_mem_req_fifo_data;

  // Composite math operands include clipping and mode-dependent transforms.
  // Register them before the microcoded math sequencer so that this work does
  // not share a cycle with the sequencer's own ALU-launch decode.
  npu_sync_fifo #(.WIDTH(68), .DEPTH(2), .CUT_READY(1'b1))
      u_slow_math_request_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(slow_task_start),
    .s_valid_i(ctl_math_req_valid), .s_ready_o(ctl_math_req_ready),
    .s_data_i({ctl_math_operation, ctl_math_operand0, ctl_math_operand1}),
    .m_valid_o(math_req_valid), .m_ready_i(math_req_ready),
    .m_data_o(slow_math_req_fifo_data),
    .empty_after_o()
  );
  assign {math_operation, math_operand0, math_operand1} =
    slow_math_req_fifo_data;

  assign rsp_o.rope_saturations = rope_rsp_valid && rope_rsp_ready
      ? {1'b0,rope_saturated[0]} + {1'b0,rope_saturated[1]} : 2'd0;

  npu_complex_rope_pipeline u_rope_pipeline (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .clear_i(slow_task_start),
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
    .m_saturated_o(rope_saturated),
    .m_dst0_addr_o(rope_rsp_dst0_addr),
    .m_dst1_addr_o(rope_rsp_dst1_addr)
  );

  npu_complex_datapath u_datapath (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_start_i(slow_task_start),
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
    .mem_rsp_element_o(source_response_element),
    .metadata_rsp_value_o(metadata_rsp_value),
    .mem_rsp_mask_nonzero_o(mem_rsp_mask_nonzero),
    .src0_value_o(src0_value),
    .src1_value_o(src1_value),
    .src2_value_o(src2_value),
    .mask_value_o(mask_value),
    .math_req_valid_i(datapath_math_req_valid),
    .math_req_ready_o(datapath_math_req_ready),
    .math_operation_i(datapath_math_operation),
    .math_operand0_i(datapath_math_operand0),
    .math_operand1_i(datapath_math_operand1),
    .math_rsp_valid_o(datapath_math_rsp_valid),
    .math_rsp_ready_i(datapath_math_rsp_ready),
    .math_rsp_result_o(datapath_math_rsp_result),
    .fp_alu_req_valid_o(fp_alu_req_valid),
    .fp_alu_req_ready_i(fp_alu_req_ready),
    .fp_alu_operation_o(fp_alu_operation),
    .fp_alu_operand0_o(fp_alu_operand0),
    .fp_alu_operand1_o(fp_alu_operand1),
    .fp_alu_rsp_valid_i(fp_alu_rsp_valid),
    .fp_alu_rsp_ready_o(fp_alu_rsp_ready),
    .fp_alu_rsp_result_i(fp_alu_rsp_result),
    .l1_req_valid_o(controller_l1_req_valid),
    .l1_req_ready_i(slow_l1_req_ready),
    .l1_req_write_o(controller_l1_req_write),
    .l1_req_addr_o(controller_l1_req_addr),
    .l1_req_wdata_o(controller_l1_req_wdata),
    .l1_req_wstrb_o(controller_l1_req_wstrb),
    .l1_rsp_valid_i(slow_l1_rsp_valid),
    .l1_rsp_ready_o(controller_l1_rsp_ready),
    .l1_rsp_rdata_i(slow_l1_rsp_rdata),
    .l1_rsp_status_i(slow_l1_rsp_status)
  );
  end else begin : g_no_legacy_slow_controller
    assign controller_task_ready = 1'b1;
    assign controller_done_valid = 1'b0;
    assign controller_done_status = NPU_STATUS_ILLEGAL_OPCODE;
    assign controller_done_fault_addr = 48'd0;
    assign controller_done_progress = 64'd0;
    assign controller_l1_req_valid = 1'b0;
    assign controller_l1_req_write = 1'b0;
    assign controller_l1_req_addr = 20'd0;
    assign controller_l1_req_wdata = 64'd0;
    assign controller_l1_req_wstrb = 8'd0;
    assign controller_l1_rsp_ready = 1'b0;
    assign ctl_mem_req_valid = 1'b0;
    assign ctl_mem_req_write = 1'b0;
    assign ctl_mem_req_kind = 3'd0;
    assign ctl_mem_req_addr = 20'd0;
    assign ctl_mem_req_dtype = 2'd0;
    assign ctl_mem_req_value = 32'sd0;
    assign ctl_input_word = 54'd0;
    assign ctl_math_req_valid = 1'b0;
    assign ctl_math_operation = 4'd0;
    assign ctl_math_operand0 = 32'd0;
    assign ctl_math_operand1 = 32'd0;
  end
  endgenerate

  assign rsp_o.controller_done_fault_addr = controller_done_fault_addr;
  assign rsp_o.controller_done_progress = controller_done_progress;
  assign rsp_o.controller_done_status = controller_done_status;
  assign rsp_o.controller_done_valid = controller_done_valid;
  assign rsp_o.controller_l1_req_addr = controller_l1_req_addr;
  assign rsp_o.controller_l1_req_valid = controller_l1_req_valid;
  assign rsp_o.controller_l1_req_wdata = controller_l1_req_wdata;
  assign rsp_o.controller_l1_req_write = controller_l1_req_write;
  assign rsp_o.controller_l1_req_wstrb = controller_l1_req_wstrb;
  assign rsp_o.controller_l1_rsp_ready = controller_l1_rsp_ready;
  assign rsp_o.controller_task_ready = controller_task_ready;
  assign rsp_o.datapath_math_req_ready = datapath_math_req_ready;
  assign rsp_o.datapath_math_rsp_result = datapath_math_rsp_result;
  assign rsp_o.datapath_math_rsp_valid = datapath_math_rsp_valid;
  assign rsp_o.fp_alu_operand0 = fp_alu_operand0;
  assign rsp_o.fp_alu_operand1 = fp_alu_operand1;
  assign rsp_o.fp_alu_operation = fp_alu_operation;
  assign rsp_o.fp_alu_req_valid = fp_alu_req_valid;
  assign rsp_o.fp_alu_rsp_ready = fp_alu_rsp_ready;
  assign rsp_o.math_operand0 = math_operand0;
  assign rsp_o.math_operand1 = math_operand1;
  assign rsp_o.math_operation = math_operation;
  assign rsp_o.math_req_valid = math_req_valid;
  assign rsp_o.math_rsp_ready = math_rsp_ready;
  assign rsp_o.qact_lut_cache_params_addr = qact_lut_cache_params_addr;
  assign rsp_o.qact_lut_cache_valid = qact_lut_cache_valid;
  assign rsp_o.qact_lut_value0 = qact_lut_value0;
  assign rsp_o.qact_lut_value1 = qact_lut_value1;
  assign rsp_o.qact_lut_value2 = qact_lut_value2;
  assign rsp_o.qact_lut_value3 = qact_lut_value3;
  assign rsp_o.qact_lut_value4 = qact_lut_value4;
  assign rsp_o.qact_lut_value5 = qact_lut_value5;
  assign rsp_o.qact_lut_value6 = qact_lut_value6;
  assign rsp_o.qact_lut_value7 = qact_lut_value7;
endmodule
