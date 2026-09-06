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

  import npu_engine_pkg::*;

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

  logic                 slow_task_ready;
  logic                 slow_done_valid;
  logic [7:0]           slow_done_status;
  logic [47:0]          slow_done_fault_addr;
  logic [63:0]          slow_done_progress;
  logic                 slow_l1_req_valid;
  logic                 slow_l1_req_ready;
  logic                 slow_l1_req_write;
  logic [19:0]          slow_l1_req_addr;
  logic [63:0]          slow_l1_req_wdata;
  logic [7:0]           slow_l1_req_wstrb;
  logic                 slow_l1_rsp_valid;
  logic                 slow_l1_rsp_ready;
  logic [63:0]          slow_l1_rsp_rdata;
  logic [2:0]           slow_l1_rsp_status;
  logic                 slow_write_intent;
  logic [19:0]          slow_write_intent_addr;

  logic                 stream_task_ready;
  logic                 stream_done_valid;
  logic [7:0]           stream_done_status;
  logic [47:0]          stream_done_fault_addr;
  logic [63:0]          stream_done_progress;
  logic                 stream_l1_req_valid;
  logic                 stream_l1_req_ready;
  logic                 stream_l1_req_write;
  logic [19:0]          stream_l1_req_addr;
  logic [63:0]          stream_l1_req_wdata;
  logic [7:0]           stream_l1_req_wstrb;
  logic                 stream_l1_rsp_valid;
  logic                 stream_l1_rsp_ready;
  logic [63:0]          stream_l1_rsp_rdata;
  logic [2:0]           stream_l1_rsp_status;
  logic                 stream_write_intent;
  logic [19:0]          stream_write_intent_addr;

  logic                 fp32_task_ready;
  logic                 fp32_done_valid;
  logic [7:0]           fp32_done_status;
  logic [47:0]          fp32_done_fault_addr;
  logic [63:0]          fp32_done_progress;
  logic                 fp32_l1_req_valid;
  logic                 fp32_l1_req_ready;
  logic                 fp32_l1_req_write;
  logic [19:0]          fp32_l1_req_addr;
  logic [63:0]          fp32_l1_req_wdata;
  logic [7:0]           fp32_l1_req_wstrb;
  logic                 fp32_l1_rsp_valid;
  logic                 fp32_l1_rsp_ready;
  logic [63:0]          fp32_l1_rsp_rdata;
  logic [2:0]           fp32_l1_rsp_status;
  logic                 fp32_write_intent;
  logic [19:0]          fp32_write_intent_addr;

  logic                 sum_task_ready;
  logic                 sum_done_valid;
  logic [7:0]           sum_done_status;
  logic [47:0]          sum_done_fault_addr;
  logic [63:0]          sum_done_progress;
  logic                 sum_l1_req_valid;
  logic                 sum_l1_req_ready;
  logic                 sum_l1_req_write;
  logic [19:0]          sum_l1_req_addr;
  logic [63:0]          sum_l1_req_wdata;
  logic [7:0]           sum_l1_req_wstrb;
  logic                 sum_l1_rsp_valid;
  logic                 sum_l1_rsp_ready;
  logic [63:0]          sum_l1_rsp_rdata;
  logic [2:0]           sum_l1_rsp_status;
  logic                 sum_write_intent;
  logic [19:0]          sum_write_intent_addr;

  logic                 task_active_q;
  logic                 stream_selected_q;
  logic                 fp32_selected_q;
  logic                 sum_selected_q;

  logic [50:0] input_word;
  logic [31:0] metadata_rsp_value;
  wire [63:0] unused_source_response_element;
  wire unused_command_id = ^command_id_i;
  wire unused_desc_tail = ^desc_i[2047:1632];
  assign mem_rsp_element = {{32{metadata_rsp_value[31]}}, metadata_rsp_value};

  wire [63:0] route_src0_base = desc_i[64 +: 64];
  wire [63:0] route_src1_base = desc_i[128 +: 64];
  wire [63:0] route_src2_base = desc_i[192 +: 64];
  wire [63:0] route_dst_base = desc_i[256 +: 64];
  wire [31:0] route_numeric_cfg = desc_i[448 +: 32];
  wire [31:0] route_rows = desc_i[16'h40 * 8 +: 32];
  wire [31:0] route_length = desc_i[16'h44 * 8 +: 32];
  wire [31:0] route_valid_length = desc_i[16'h48 * 8 +: 32];
  wire [31:0] route_function = desc_i[16'h4c * 8 +: 32];
  wire [31:0] route_src0_stride = desc_i[16'h50 * 8 +: 32];
  wire [31:0] route_src1_stride = desc_i[16'h54 * 8 +: 32];
  wire [31:0] route_dst_stride = desc_i[16'h5c * 8 +: 32];
  wire [24:0] route_tensor_bytes =
      25'(route_rows[5:0]) * 25'(route_src0_stride[19:0]);
  wire [24:0] route_src0_end = {5'd0, route_src0_base[19:0]} +
                               route_tensor_bytes;
  wire [24:0] route_src1_end = {5'd0, route_src1_base[19:0]} +
                               route_tensor_bytes;
  wire [24:0] route_dst_end = {5'd0, route_dst_base[19:0]} +
                              route_tensor_bytes;
  wire route_dst_src0_safe = route_dst_base == route_src0_base ||
      route_dst_end <= {5'd0, route_src0_base[19:0]} ||
      route_src0_end <= {5'd0, route_dst_base[19:0]};
  wire route_dst_src1_safe =
      route_dst_end <= {5'd0, route_src1_base[19:0]} ||
      route_src1_end <= {5'd0, route_dst_base[19:0]};
  wire [8:0] route_fp32_beats =
      {1'b0, route_length[8:1]} + {8'd0, route_length[0]};
  wire [19:0] route_fp32_stride = {8'd0, route_fp32_beats, 3'b000};
  wire [2:0] route_slice_role = desc_i[16'hac * 8 +: 3];
  wire [24:0] route_sum_dst_bytes = {16'd0, route_rows[5:0], 3'b000};
  wire [24:0] route_sum_dst_end =
      {5'd0, route_dst_base[19:0]} + route_sum_dst_bytes;

  /*
   * Compiler-generated Qwen RoPE rows are 64-bit aligned and contain an
   * integral number of four-pair blocks.  Those commands use the beat stream;
   * short, unaligned, or otherwise unusual legal commands keep the compatible
   * element controller below.
   */
  wire stream_eligible = opcode_i == NPU_COMPLEX_ROPE &&
      desc_i[7:0] == 8'h01 && desc_i[15:8] == 8'h04 &&
      desc_i[31:16] == 16'd256 && desc_i[63:32] == 0 &&
      route_numeric_cfg == 32'h0000_10cf && route_function == 32'd15 &&
      route_rows >= 1 && route_rows <= 32 &&
      route_length >= 8 && route_length <= 256 &&
      route_length[2:0] == 0 && route_valid_length == route_length &&
      route_src0_stride == {22'd0, route_length[8:0], 1'b0} &&
      route_src1_stride == {22'd0, route_length[8:0], 1'b0} &&
      route_dst_stride == {22'd0, route_length[8:0], 1'b0} &&
      desc_i[16'h58 * 8 +: 32] == 0 &&
      route_src0_base[63:20] == 0 && route_src1_base[63:20] == 0 &&
      route_dst_base[63:20] == 0 && route_src2_base == 0 &&
      route_src0_base[2:0] == 0 && route_src1_base[2:0] == 0 &&
      route_dst_base[2:0] == 0 &&
      route_src0_end <= 25'h10_0000 &&
      route_src1_end <= 25'h10_0000 && route_dst_end <= 25'h10_0000 &&
      route_dst_src0_safe && route_dst_src1_safe &&
      desc_i[340 +: 44] == 0 && desc_i[404 +: 44] == 0 &&
      desc_i[16'h60 * 8 +: 108*8] == 0;

  wire fp32_opcode = opcode_i == NPU_COMPLEX_FP32_ADD;
  wire fp32_desc_valid =
      desc_i[7:0] == 8'h01 && desc_i[15:8] == 8'h04 &&
      desc_i[31:16] == 16'd256 && desc_i[63:32] == 0 &&
      route_numeric_cfg == 32'h0000_108a && route_function == 32'd16 &&
      route_rows >= 1 && route_rows <= 32 &&
      route_length >= 1 && route_length <= 256 &&
      route_valid_length == route_length &&
      route_src0_stride == {12'd0, route_fp32_stride} &&
      route_src1_stride == {12'd0, route_fp32_stride} &&
      route_dst_stride == {12'd0, route_fp32_stride} &&
      desc_i[16'h58 * 8 +: 32] == 0 &&
      route_src0_base[63:20] == 0 && route_src1_base[63:20] == 0 &&
      route_dst_base[63:20] == 0 && route_src2_base == 0 &&
      route_src0_base[2:0] == 0 && route_src1_base[2:0] == 0 &&
      route_dst_base[2:0] == 0 &&
      route_src0_end <= 25'h10_0000 &&
      route_src1_end <= 25'h10_0000 && route_dst_end <= 25'h10_0000 &&
      route_dst_src0_safe &&
      (route_dst_src1_safe || route_dst_base == route_src1_base) &&
      desc_i[340 +: 44] == 0 && desc_i[404 +: 44] == 0 &&
      desc_i[16'h60 * 8 +: 108*8] == 0;

  wire sum_opcode = opcode_i == NPU_COMPLEX_FP32_SUM;
  wire sum_desc_valid =
      desc_i[7:0] == 8'h01 && desc_i[15:8] == 8'h04 &&
      desc_i[31:16] == 16'd256 && desc_i[63:32] == 0 &&
      route_numeric_cfg == 32'h0000_1082 && route_function == 32'd17 &&
      route_rows >= 1 && route_rows <= 32 &&
      route_length >= 1 && route_length <= 256 &&
      route_valid_length == route_length &&
      route_src0_stride == {12'd0, route_fp32_stride} &&
      route_src1_stride == 0 && route_dst_stride == 32'd8 &&
      desc_i[16'h58 * 8 +: 32] == 0 &&
      route_src0_base[63:20] == 0 && route_dst_base[63:20] == 0 &&
      route_src1_base == 0 && route_src2_base == 0 &&
      route_src0_base[2:0] == 0 && route_dst_base[2:0] == 0 &&
      route_src0_end <= 25'h10_0000 &&
      route_sum_dst_end <= 25'h10_0000 &&
      (route_sum_dst_end <= {5'd0, route_src0_base[19:0]} ||
       route_src0_end <= {5'd0, route_dst_base[19:0]}) &&
      route_slice_role <= 3'd2 &&
      (route_slice_role == 0 || route_rows == 1) &&
      desc_i[16'hac * 8 + 3 +: 5] == 0 &&
      desc_i[340 +: 44] == 0 && desc_i[404 +: 44] == 0 &&
      desc_i[16'h60 * 8 +: 76*8] == 0 &&
      desc_i[16'had * 8 +: 31*8] == 0;

  wire selected_done_valid = sum_selected_q ? sum_done_valid :
      fp32_selected_q ? fp32_done_valid :
      stream_selected_q ? stream_done_valid : slow_done_valid;
  wire selected_done_ready = selected_done_valid && done_ready_i;
  wire slow_task_valid = task_valid_i && !task_active_q &&
      !stream_eligible && !fp32_opcode && !sum_opcode;
  wire stream_task_valid = task_valid_i && !task_active_q && stream_eligible;
  wire fp32_task_valid = task_valid_i && !task_active_q && fp32_opcode;
  wire sum_task_valid = task_valid_i && !task_active_q && sum_opcode;
  wire slow_task_start = slow_task_valid && slow_task_ready;

  assign task_ready_o = !task_active_q &&
      (sum_opcode ? sum_task_ready :
       (fp32_opcode ? fp32_task_ready :
        (stream_eligible ? stream_task_ready : slow_task_ready)));
  assign done_valid_o = task_active_q && selected_done_valid;
  assign done_status_o = sum_selected_q ? sum_done_status :
      fp32_selected_q ? fp32_done_status :
      stream_selected_q ? stream_done_status : slow_done_status;
  assign done_fault_addr_o = sum_selected_q ? sum_done_fault_addr :
      fp32_selected_q ? fp32_done_fault_addr :
      stream_selected_q ? stream_done_fault_addr : slow_done_fault_addr;
  assign done_progress_o = sum_selected_q ? sum_done_progress :
      fp32_selected_q ? fp32_done_progress :
      stream_selected_q ? stream_done_progress : slow_done_progress;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      task_active_q <= 1'b0;
      stream_selected_q <= 1'b0;
      fp32_selected_q <= 1'b0;
      sum_selected_q <= 1'b0;
    end else begin
      if (task_valid_i && task_ready_o) begin
        task_active_q <= 1'b1;
        stream_selected_q <= stream_eligible;
        fp32_selected_q <= fp32_opcode;
        sum_selected_q <= sum_opcode;
      end else if (task_active_q && selected_done_ready) begin
        task_active_q <= 1'b0;
        stream_selected_q <= 1'b0;
        fp32_selected_q <= 1'b0;
        sum_selected_q <= 1'b0;
      end
    end
  end

  assign write_intent_o = sum_selected_q ? sum_write_intent :
      fp32_selected_q ? fp32_write_intent :
      stream_selected_q ? stream_write_intent : slow_write_intent;
  assign write_intent_addr_o = sum_selected_q ? sum_write_intent_addr :
      (fp32_selected_q ? fp32_write_intent_addr :
      (stream_selected_q ? stream_write_intent_addr :
       slow_write_intent_addr));

  assign l1_req_valid_o = sum_selected_q ? sum_l1_req_valid :
      fp32_selected_q ? fp32_l1_req_valid :
      stream_selected_q ? stream_l1_req_valid : slow_l1_req_valid;
  assign l1_req_write_o = sum_selected_q ? sum_l1_req_write :
      fp32_selected_q ? fp32_l1_req_write :
      stream_selected_q ? stream_l1_req_write : slow_l1_req_write;
  assign l1_req_addr_o = sum_selected_q ? sum_l1_req_addr :
      fp32_selected_q ? fp32_l1_req_addr :
      stream_selected_q ? stream_l1_req_addr : slow_l1_req_addr;
  assign l1_req_wdata_o = sum_selected_q ? sum_l1_req_wdata :
      fp32_selected_q ? fp32_l1_req_wdata :
      stream_selected_q ? stream_l1_req_wdata : slow_l1_req_wdata;
  assign l1_req_wstrb_o = sum_selected_q ? sum_l1_req_wstrb :
      fp32_selected_q ? fp32_l1_req_wstrb :
      stream_selected_q ? stream_l1_req_wstrb : slow_l1_req_wstrb;
  assign slow_l1_req_ready = !stream_selected_q && !fp32_selected_q &&
      !sum_selected_q &&
      l1_req_ready_i;
  assign stream_l1_req_ready = stream_selected_q && !sum_selected_q &&
      l1_req_ready_i;
  assign fp32_l1_req_ready = fp32_selected_q && !sum_selected_q &&
      l1_req_ready_i;
  assign sum_l1_req_ready = sum_selected_q && l1_req_ready_i;
  assign slow_l1_rsp_valid = !stream_selected_q && !fp32_selected_q &&
      !sum_selected_q &&
      l1_rsp_valid_i;
  assign stream_l1_rsp_valid = stream_selected_q && !sum_selected_q &&
      l1_rsp_valid_i;
  assign fp32_l1_rsp_valid = fp32_selected_q && !sum_selected_q &&
      l1_rsp_valid_i;
  assign sum_l1_rsp_valid = sum_selected_q && l1_rsp_valid_i;
  assign slow_l1_rsp_rdata = l1_rsp_rdata_i;
  assign stream_l1_rsp_rdata = l1_rsp_rdata_i;
  assign fp32_l1_rsp_rdata = l1_rsp_rdata_i;
  assign sum_l1_rsp_rdata = l1_rsp_rdata_i;
  assign slow_l1_rsp_status = l1_rsp_status_i;
  assign stream_l1_rsp_status = l1_rsp_status_i;
  assign fp32_l1_rsp_status = l1_rsp_status_i;
  assign sum_l1_rsp_status = l1_rsp_status_i;
  assign l1_rsp_ready_o = sum_selected_q ? sum_l1_rsp_ready :
      fp32_selected_q ? fp32_l1_rsp_ready :
      stream_selected_q ? stream_l1_rsp_ready : slow_l1_rsp_ready;

  npu_complex_controller u_controller (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(slow_task_valid),
    .task_ready_o(slow_task_ready),
    .opcode_i(opcode_i),
    .desc_i(desc_i[1631:0]),
    .done_valid_o(slow_done_valid),
    .done_ready_i(task_active_q && !stream_selected_q && done_ready_i),
    .done_status_o(slow_done_status),
    .done_fault_addr_o(slow_done_fault_addr),
    .done_progress_o(slow_done_progress),
    .mem_req_valid_o(mem_req_valid),
    .mem_req_ready_i(mem_req_ready),
    .mem_req_write_o(mem_req_write),
    .mem_req_kind_o(mem_req_kind),
    .mem_req_addr_o(mem_req_addr),
    .input_word_o(input_word),
    .write_intent_addr_o(slow_write_intent_addr),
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
    .l1_req_valid_o(slow_l1_req_valid),
    .l1_req_ready_i(slow_l1_req_ready),
    .l1_req_write_o(slow_l1_req_write),
    .l1_req_addr_o(slow_l1_req_addr),
    .l1_req_wdata_o(slow_l1_req_wdata),
    .l1_req_wstrb_o(slow_l1_req_wstrb),
    .l1_rsp_valid_i(slow_l1_rsp_valid),
    .l1_rsp_ready_o(slow_l1_rsp_ready),
    .l1_rsp_rdata_i(slow_l1_rsp_rdata),
    .l1_rsp_status_i(slow_l1_rsp_status)
  );

  assign slow_write_intent = mem_req_write;

  npu_complex_rope_stream u_rope_stream (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(stream_task_valid),
    .task_ready_o(stream_task_ready),
    .src0_base_i(route_src0_base[19:0]),
    .src1_base_i(route_src1_base[19:0]),
    .dst_base_i(route_dst_base[19:0]),
    .row_stride_i(route_src0_stride[19:0]),
    .length_i(route_length[8:0]),
    .rows_i(route_rows[5:0]),
    .done_valid_o(stream_done_valid),
    .done_ready_i(task_active_q && stream_selected_q && done_ready_i),
    .done_status_o(stream_done_status),
    .done_fault_addr_o(stream_done_fault_addr),
    .done_progress_o(stream_done_progress),
    .write_intent_o(stream_write_intent),
    .write_intent_addr_o(stream_write_intent_addr),
    .l1_req_valid_o(stream_l1_req_valid),
    .l1_req_ready_i(stream_l1_req_ready),
    .l1_req_write_o(stream_l1_req_write),
    .l1_req_addr_o(stream_l1_req_addr),
    .l1_req_wdata_o(stream_l1_req_wdata),
    .l1_req_wstrb_o(stream_l1_req_wstrb),
    .l1_rsp_valid_i(stream_l1_rsp_valid),
    .l1_rsp_ready_o(stream_l1_rsp_ready),
    .l1_rsp_rdata_i(stream_l1_rsp_rdata),
    .l1_rsp_status_i(stream_l1_rsp_status)
  );

  npu_complex_fp32_add_stream u_fp32_add_stream (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(fp32_task_valid),
    .task_ready_o(fp32_task_ready),
    .desc_valid_i(fp32_desc_valid),
    .src0_base_i(route_src0_base[19:0]),
    .src1_base_i(route_src1_base[19:0]),
    .dst_base_i(route_dst_base[19:0]),
    .row_stride_i(route_fp32_stride),
    .length_i(route_length[8:0]),
    .rows_i(route_rows[5:0]),
    .done_valid_o(fp32_done_valid),
    .done_ready_i(task_active_q && fp32_selected_q && done_ready_i),
    .done_status_o(fp32_done_status),
    .done_fault_addr_o(fp32_done_fault_addr),
    .done_progress_o(fp32_done_progress),
    .write_intent_o(fp32_write_intent),
    .write_intent_addr_o(fp32_write_intent_addr),
    .l1_req_valid_o(fp32_l1_req_valid),
    .l1_req_ready_i(fp32_l1_req_ready),
    .l1_req_write_o(fp32_l1_req_write),
    .l1_req_addr_o(fp32_l1_req_addr),
    .l1_req_wdata_o(fp32_l1_req_wdata),
    .l1_req_wstrb_o(fp32_l1_req_wstrb),
    .l1_rsp_valid_i(fp32_l1_rsp_valid),
    .l1_rsp_ready_o(fp32_l1_rsp_ready),
    .l1_rsp_rdata_i(fp32_l1_rsp_rdata),
    .l1_rsp_status_i(fp32_l1_rsp_status)
  );

  npu_complex_fp32_sum_stream u_fp32_sum_stream (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(sum_task_valid),
    .task_ready_o(sum_task_ready),
    .desc_valid_i(sum_desc_valid),
    .src_base_i(route_src0_base[19:0]),
    .dst_base_i(route_dst_base[19:0]),
    .src_row_stride_i(route_fp32_stride),
    .dst_row_stride_i(20'd8),
    .length_i(route_length[8:0]),
    .rows_i(route_rows[5:0]),
    .slice_role_i(route_slice_role),
    .done_valid_o(sum_done_valid),
    .done_ready_i(task_active_q && sum_selected_q && done_ready_i),
    .done_status_o(sum_done_status),
    .done_fault_addr_o(sum_done_fault_addr),
    .done_progress_o(sum_done_progress),
    .write_intent_o(sum_write_intent),
    .write_intent_addr_o(sum_write_intent_addr),
    .l1_req_valid_o(sum_l1_req_valid),
    .l1_req_ready_i(sum_l1_req_ready),
    .l1_req_write_o(sum_l1_req_write),
    .l1_req_addr_o(sum_l1_req_addr),
    .l1_req_wdata_o(sum_l1_req_wdata),
    .l1_req_wstrb_o(sum_l1_req_wstrb),
    .l1_rsp_valid_i(sum_l1_rsp_valid),
    .l1_rsp_ready_o(sum_l1_rsp_ready),
    .l1_rsp_rdata_i(sum_l1_rsp_rdata),
    .l1_rsp_status_i(sum_l1_rsp_status)
  );

endmodule
