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

  logic                 mac_task_ready;
  logic                 mac_done_valid;
  logic [7:0]           mac_done_status;
  logic [47:0]          mac_done_fault_addr;
  logic [63:0]          mac_done_progress;
  logic                 mac_l1_req_valid;
  logic                 mac_l1_req_ready;
  logic                 mac_l1_req_write;
  logic [19:0]          mac_l1_req_addr;
  logic [63:0]          mac_l1_req_wdata;
  logic [7:0]           mac_l1_req_wstrb;
  logic                 mac_l1_rsp_valid;
  logic                 mac_l1_rsp_ready;
  logic [63:0]          mac_l1_rsp_rdata;
  logic [2:0]           mac_l1_rsp_status;
  logic                 mac_write_intent;
  logic [19:0]          mac_write_intent_addr;

  logic                 fp_alu_req_valid;
  logic                 fp_alu_req_ready;
  logic [1:0]           fp_alu_operation;
  logic [31:0]          fp_alu_operand0;
  logic [31:0]          fp_alu_operand1;
  logic                 fp_alu_rsp_valid;
  logic                 fp_alu_rsp_ready;
  logic [31:0]          fp_alu_rsp_result;

  logic                 fp32_add0_req_valid, fp32_add0_req_ready;
  logic                 fp32_add1_req_valid, fp32_add1_req_ready;
  logic [31:0]          fp32_add0_req_lhs, fp32_add0_req_rhs;
  logic [31:0]          fp32_add1_req_lhs, fp32_add1_req_rhs;
  logic [21:0]          fp32_add0_req_tag, fp32_add1_req_tag;
  logic                 fp32_add0_rsp_valid, fp32_add0_rsp_ready;
  logic                 fp32_add1_rsp_valid, fp32_add1_rsp_ready;
  logic [31:0]          fp32_add0_rsp_result, fp32_add1_rsp_result;
  logic [21:0]          fp32_add0_rsp_tag, fp32_add1_rsp_tag;

  logic                 mac_mul0_req_valid, mac_mul0_req_ready;
  logic                 mac_mul1_req_valid, mac_mul1_req_ready;
  logic [31:0]          mac_mul0_req_lhs, mac_mul0_req_rhs;
  logic [31:0]          mac_mul1_req_lhs, mac_mul1_req_rhs;
  logic                 mac_mul0_req_lhs_i32, mac_mul1_req_lhs_i32;
  logic [53:0]          mac_mul0_req_tag, mac_mul1_req_tag;
  logic                 mac_mul0_rsp_valid, mac_mul0_rsp_ready;
  logic                 mac_mul1_rsp_valid, mac_mul1_rsp_ready;
  logic [31:0]          mac_mul0_rsp_result, mac_mul1_rsp_result;
  logic [53:0]          mac_mul0_rsp_tag, mac_mul1_rsp_tag;
  logic                 mac_add0_req_valid, mac_add0_req_ready;
  logic                 mac_add1_req_valid, mac_add1_req_ready;
  logic [31:0]          mac_add0_req_lhs, mac_add0_req_rhs;
  logic [31:0]          mac_add1_req_lhs, mac_add1_req_rhs;
  logic [21:0]          mac_add0_req_tag, mac_add1_req_tag;
  logic                 mac_add0_rsp_valid, mac_add0_rsp_ready;
  logic                 mac_add1_rsp_valid, mac_add1_rsp_ready;
  logic [31:0]          mac_add0_rsp_result, mac_add1_rsp_result;
  logic [21:0]          mac_add0_rsp_tag, mac_add1_rsp_tag;

  logic                 sum_pair_req_valid, sum_pair_req_ready;
  logic [31:0]          sum_pair_req_lhs, sum_pair_req_rhs;
  logic [4:0]           sum_pair_req_tag;
  logic                 sum_pair_rsp_valid, sum_pair_rsp_ready;
  logic [31:0]          sum_pair_rsp_result;
  logic [4:0]           sum_pair_rsp_tag;
  logic                 sum_accum_req_valid, sum_accum_req_ready;
  logic [31:0]          sum_accum_req_lhs, sum_accum_req_rhs;
  logic [2:0]           sum_accum_req_tag;
  logic                 sum_accum_rsp_valid, sum_accum_rsp_ready;
  logic [31:0]          sum_accum_rsp_result;
  logic [2:0]           sum_accum_rsp_tag;

  logic                 add0_s_valid, add0_s_ready;
  logic [31:0]          add0_s_lhs, add0_s_rhs;
  logic [21:0]          add0_s_tag;
  logic                 add0_m_valid, add0_m_ready;
  logic [31:0]          add0_m_result;
  logic [21:0]          add0_m_tag;
  logic                 add1_s_valid, add1_s_ready;
  logic [31:0]          add1_s_lhs, add1_s_rhs;
  logic [21:0]          add1_s_tag;
  logic                 add1_m_valid, add1_m_ready;
  logic [31:0]          add1_m_result;
  logic [21:0]          add1_m_tag;
  logic                 mul0_s_valid, mul0_s_ready, mul0_s_lhs_i32;
  logic [31:0]          mul0_s_lhs, mul0_s_rhs;
  logic [53:0]          mul0_s_tag;
  logic                 mul0_m_valid, mul0_m_ready;
  logic [31:0]          mul0_m_result;
  logic [53:0]          mul0_m_tag;
  logic                 mul1_s_valid, mul1_s_ready, mul1_s_lhs_i32;
  logic [31:0]          mul1_s_lhs, mul1_s_rhs;
  logic [53:0]          mul1_s_tag;
  logic                 mul1_m_valid, mul1_m_ready;
  logic [31:0]          mul1_m_result;
  logic [53:0]          mul1_m_tag;

  logic                 task_active_q;
  logic                 stream_selected_q;
  logic                 fp32_selected_q;
  logic                 sum_selected_q;
  logic                 mac_selected_q;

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
  wire [31:0] route_src2_stride = desc_i[16'h58 * 8 +: 32];
  wire [31:0] route_dst_stride = desc_i[16'h5c * 8 +: 32];
  wire [24:0] route_tensor_bytes =
      25'(route_rows[5:0]) * 25'(route_src0_stride[19:0]);
  wire [24:0] route_src0_end = {5'd0, route_src0_base[19:0]} +
                               route_tensor_bytes;
  wire [24:0] route_src1_end = {5'd0, route_src1_base[19:0]} +
                               route_tensor_bytes;
  wire [24:0] route_dst_end = {5'd0, route_dst_base[19:0]} +
                              route_tensor_bytes;
  wire [8:0] route_fp32_beats =
      {1'b0, route_length[8:1]} + {8'd0, route_length[0]};
  wire [19:0] route_fp32_stride = {8'd0, route_fp32_beats, 3'b000};
  wire reduce_mac_opcode = opcode_i == NPU_COMPLEX_FP32_REDUCE_MAC;
  wire [19:0] route_mac_stride =
      reduce_mac_opcode && route_fp32_stride < 20'd64
          ? 20'd64 : route_fp32_stride;
  wire [24:0] route_mac_dst_end = {5'd0, route_dst_base[19:0]} +
      (reduce_mac_opcode ? {5'd0, route_mac_stride} : route_tensor_bytes);
  wire route_dst_src0_safe = route_dst_base == route_src0_base ||
      route_dst_end <= {5'd0, route_src0_base[19:0]} ||
      route_src0_end <= {5'd0, route_dst_base[19:0]};
  wire route_dst_src1_safe =
      route_dst_end <= {5'd0, route_src1_base[19:0]} ||
      route_src1_end <= {5'd0, route_dst_base[19:0]};
  wire route_mac_dst_src0_safe =
      route_mac_dst_end <= {5'd0, route_src0_base[19:0]} ||
      route_src0_end <= {5'd0, route_dst_base[19:0]};
  wire route_mac_dst_src1_safe =
      route_mac_dst_end <= {5'd0, route_src1_base[19:0]} ||
      route_src1_end <= {5'd0, route_dst_base[19:0]};
  wire [2:0] route_slice_role = desc_i[16'hac * 8 +: 3];
  wire route_fp32_mac_i32 = desc_i[16'hac * 8];
  wire route_fp32_mac_row_scale = desc_i[16'hac * 8 + 1];
  wire route_fp32_mac_src1_feature = desc_i[16'hac * 8 + 2];
  wire [24:0] route_row_scale_bytes =
      {15'd0, route_rows[5:0], 4'b0000};
  wire [24:0] route_src2_end = {5'd0, route_src2_base[19:0]} +
                               route_row_scale_bytes;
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

  wire mac_opcode = opcode_i == NPU_COMPLEX_FP32_MAC || reduce_mac_opcode;
  wire mac_desc_valid =
      desc_i[7:0] == 8'h01 && desc_i[15:8] == 8'h04 &&
      desc_i[31:16] == 16'd256 && desc_i[63:32] == 0 &&
      route_numeric_cfg == (route_fp32_mac_row_scale
          ? 32'h0000_10aa : 32'h0000_108a) &&
      route_function == 32'd18 &&
      (!reduce_mac_opcode ||
       (route_fp32_mac_i32 && !route_fp32_mac_row_scale &&
        !route_fp32_mac_src1_feature)) &&
      route_rows >= 1 && route_rows <= 32 &&
      route_length >= 1 && route_length <= 256 &&
      route_valid_length == route_length &&
      route_src0_stride == {12'd0, route_mac_stride} &&
      route_src1_stride == (route_fp32_mac_src1_feature
          ? 32'd0 : {12'd0, route_mac_stride}) &&
      route_dst_stride == {12'd0, route_mac_stride} &&
      route_src2_stride == (route_fp32_mac_row_scale ? 32'd16 : 32'd0) &&
      route_src0_base[63:20] == 0 && route_src1_base[63:20] == 0 &&
      route_dst_base[63:20] == 0 &&
      (route_fp32_mac_row_scale
          ? route_src2_base[63:20] == 0 : route_src2_base == 0) &&
      route_src0_base[2:0] == 0 && route_src1_base[2:0] == 0 &&
      route_dst_base[2:0] == 0 &&
      (!route_fp32_mac_row_scale || route_src2_base[3:0] == 0) &&
      route_src0_end <= 25'h10_0000 &&
      route_src1_end <= 25'h10_0000 &&
      route_mac_dst_end <= 25'h10_0000 &&
      (!route_fp32_mac_row_scale || route_src2_end <= 25'h10_0000) &&
      route_dst_base != route_src0_base &&
      route_dst_base != route_src1_base &&
      route_mac_dst_src0_safe && route_mac_dst_src1_safe &&
      desc_i[16'hac * 8 + 3 +: 5] == 0 &&
      desc_i[340 +: 44] == 0 && desc_i[404 +: 44] == 0 &&
      desc_i[16'h60 * 8 +: 76*8] == 0 &&
      desc_i[16'had * 8 +: 31*8] == 0;

  wire selected_done_valid = mac_selected_q ? mac_done_valid :
      sum_selected_q ? sum_done_valid :
      fp32_selected_q ? fp32_done_valid :
      stream_selected_q ? stream_done_valid : slow_done_valid;
  wire selected_done_ready = selected_done_valid && done_ready_i;
  wire slow_task_valid = task_valid_i && !task_active_q &&
      !stream_eligible && !fp32_opcode && !sum_opcode && !mac_opcode;
  wire stream_task_valid = task_valid_i && !task_active_q && stream_eligible;
  wire fp32_task_valid = task_valid_i && !task_active_q && fp32_opcode;
  wire sum_task_valid = task_valid_i && !task_active_q && sum_opcode;
  wire mac_task_valid = task_valid_i && !task_active_q && mac_opcode;
  wire slow_task_start = slow_task_valid && slow_task_ready;

  assign task_ready_o = !task_active_q &&
      (mac_opcode ? mac_task_ready :
       (sum_opcode ? sum_task_ready :
       (fp32_opcode ? fp32_task_ready :
        (stream_eligible ? stream_task_ready : slow_task_ready))));
  assign done_valid_o = task_active_q && selected_done_valid;
  assign done_status_o = mac_selected_q ? mac_done_status :
      sum_selected_q ? sum_done_status :
      fp32_selected_q ? fp32_done_status :
      stream_selected_q ? stream_done_status : slow_done_status;
  assign done_fault_addr_o = mac_selected_q ? mac_done_fault_addr :
      sum_selected_q ? sum_done_fault_addr :
      fp32_selected_q ? fp32_done_fault_addr :
      stream_selected_q ? stream_done_fault_addr : slow_done_fault_addr;
  assign done_progress_o = mac_selected_q ? mac_done_progress :
      sum_selected_q ? sum_done_progress :
      fp32_selected_q ? fp32_done_progress :
      stream_selected_q ? stream_done_progress : slow_done_progress;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      task_active_q <= 1'b0;
      stream_selected_q <= 1'b0;
      fp32_selected_q <= 1'b0;
      sum_selected_q <= 1'b0;
      mac_selected_q <= 1'b0;
    end else begin
      if (task_valid_i && task_ready_o) begin
        task_active_q <= 1'b1;
        stream_selected_q <= stream_eligible;
        fp32_selected_q <= fp32_opcode;
        sum_selected_q <= sum_opcode;
        mac_selected_q <= mac_opcode;
      end else if (task_active_q && selected_done_ready) begin
        task_active_q <= 1'b0;
        stream_selected_q <= 1'b0;
        fp32_selected_q <= 1'b0;
        sum_selected_q <= 1'b0;
        mac_selected_q <= 1'b0;
      end
    end
  end

  assign write_intent_o = mac_selected_q ? mac_write_intent :
      sum_selected_q ? sum_write_intent :
      fp32_selected_q ? fp32_write_intent :
      stream_selected_q ? stream_write_intent : slow_write_intent;
  assign write_intent_addr_o = mac_selected_q ? mac_write_intent_addr :
      sum_selected_q ? sum_write_intent_addr :
      (fp32_selected_q ? fp32_write_intent_addr :
      (stream_selected_q ? stream_write_intent_addr :
       slow_write_intent_addr));

  assign l1_req_valid_o = mac_selected_q ? mac_l1_req_valid :
      sum_selected_q ? sum_l1_req_valid :
      fp32_selected_q ? fp32_l1_req_valid :
      stream_selected_q ? stream_l1_req_valid : slow_l1_req_valid;
  assign l1_req_write_o = mac_selected_q ? mac_l1_req_write :
      sum_selected_q ? sum_l1_req_write :
      fp32_selected_q ? fp32_l1_req_write :
      stream_selected_q ? stream_l1_req_write : slow_l1_req_write;
  assign l1_req_addr_o = mac_selected_q ? mac_l1_req_addr :
      sum_selected_q ? sum_l1_req_addr :
      fp32_selected_q ? fp32_l1_req_addr :
      stream_selected_q ? stream_l1_req_addr : slow_l1_req_addr;
  assign l1_req_wdata_o = mac_selected_q ? mac_l1_req_wdata :
      sum_selected_q ? sum_l1_req_wdata :
      fp32_selected_q ? fp32_l1_req_wdata :
      stream_selected_q ? stream_l1_req_wdata : slow_l1_req_wdata;
  assign l1_req_wstrb_o = mac_selected_q ? mac_l1_req_wstrb :
      sum_selected_q ? sum_l1_req_wstrb :
      fp32_selected_q ? fp32_l1_req_wstrb :
      stream_selected_q ? stream_l1_req_wstrb : slow_l1_req_wstrb;
  assign slow_l1_req_ready = !stream_selected_q && !fp32_selected_q &&
      !sum_selected_q && !mac_selected_q &&
      l1_req_ready_i;
  assign stream_l1_req_ready = stream_selected_q && !sum_selected_q &&
      !mac_selected_q &&
      l1_req_ready_i;
  assign fp32_l1_req_ready = fp32_selected_q && !sum_selected_q &&
      !mac_selected_q &&
      l1_req_ready_i;
  assign sum_l1_req_ready = sum_selected_q && !mac_selected_q && l1_req_ready_i;
  assign mac_l1_req_ready = mac_selected_q && l1_req_ready_i;
  assign slow_l1_rsp_valid = !stream_selected_q && !fp32_selected_q &&
      !sum_selected_q && !mac_selected_q &&
      l1_rsp_valid_i;
  assign stream_l1_rsp_valid = stream_selected_q && !sum_selected_q &&
      !mac_selected_q &&
      l1_rsp_valid_i;
  assign fp32_l1_rsp_valid = fp32_selected_q && !sum_selected_q &&
      !mac_selected_q &&
      l1_rsp_valid_i;
  assign sum_l1_rsp_valid = sum_selected_q && !mac_selected_q && l1_rsp_valid_i;
  assign mac_l1_rsp_valid = mac_selected_q && l1_rsp_valid_i;
  assign slow_l1_rsp_rdata = l1_rsp_rdata_i;
  assign stream_l1_rsp_rdata = l1_rsp_rdata_i;
  assign fp32_l1_rsp_rdata = l1_rsp_rdata_i;
  assign sum_l1_rsp_rdata = l1_rsp_rdata_i;
  assign mac_l1_rsp_rdata = l1_rsp_rdata_i;
  assign slow_l1_rsp_status = l1_rsp_status_i;
  assign stream_l1_rsp_status = l1_rsp_status_i;
  assign fp32_l1_rsp_status = l1_rsp_status_i;
  assign sum_l1_rsp_status = l1_rsp_status_i;
  assign mac_l1_rsp_status = l1_rsp_status_i;
  assign l1_rsp_ready_o = mac_selected_q ? mac_l1_rsp_ready :
      sum_selected_q ? sum_l1_rsp_ready :
      fp32_selected_q ? fp32_l1_rsp_ready :
      stream_selected_q ? stream_l1_rsp_ready : slow_l1_rsp_ready;

  /*
   * All Complex tasks are mutually exclusive, so two shared FP32 add lanes
   * and two shared FP32 multiply lanes serve the streaming and microcoded
   * paths. FP32_ADD and FP32_MAC use both lanes, FP32_SUM uses lane 0 for
   * pair reduction and lane 1 for accumulation, and composite math uses
   * lane 0. This preserves each path's issue rate without duplicating the
   * arithmetic pipelines per opcode.
   */
  localparam logic [1:0] FP_ALU_SUB = 2'd1;
  localparam logic [1:0] FP_ALU_MUL = 2'd2;
  wire slow_selected = task_active_q && !stream_selected_q &&
      !fp32_selected_q && !sum_selected_q && !mac_selected_q;
  // Keep arithmetic valids cleared for the entire idle interval.  This both
  // guarantees a clean task boundary and avoids feeding the wide descriptor
  // acceptance decode into every pipeline register's synchronous clear pin.
  wire fp_arith_clear = !task_active_q;
  wire slow_add_request = slow_selected && fp_alu_req_valid &&
      fp_alu_operation != FP_ALU_MUL;
  wire slow_mul_request = slow_selected && fp_alu_req_valid &&
      fp_alu_operation == FP_ALU_MUL;

  assign add0_s_valid = mac_selected_q ? mac_add0_req_valid :
      sum_selected_q ? sum_pair_req_valid :
      fp32_selected_q ? fp32_add0_req_valid : slow_add_request;
  assign add0_s_lhs = mac_selected_q ? mac_add0_req_lhs :
      sum_selected_q ? sum_pair_req_lhs :
      fp32_selected_q ? fp32_add0_req_lhs : fp_alu_operand0;
  assign add0_s_rhs = mac_selected_q ? mac_add0_req_rhs :
      sum_selected_q ? sum_pair_req_rhs :
      fp32_selected_q ? fp32_add0_req_rhs :
      (fp_alu_operation == FP_ALU_SUB
       ? {~fp_alu_operand1[31], fp_alu_operand1[30:0]}
       : fp_alu_operand1);
  assign add0_s_tag = mac_selected_q ? mac_add0_req_tag :
      sum_selected_q ? {17'd0, sum_pair_req_tag} :
      fp32_selected_q ? fp32_add0_req_tag : 22'd0;
  assign add0_m_ready = mac_selected_q ? mac_add0_rsp_ready :
      sum_selected_q ? sum_pair_rsp_ready :
      fp32_selected_q ? fp32_add0_rsp_ready :
      slow_selected ? fp_alu_rsp_ready : 1'b1;

  assign add1_s_valid = mac_selected_q ? mac_add1_req_valid :
      sum_selected_q ? sum_accum_req_valid :
      fp32_selected_q ? fp32_add1_req_valid : 1'b0;
  assign add1_s_lhs = mac_selected_q ? mac_add1_req_lhs :
      sum_selected_q ? sum_accum_req_lhs : fp32_add1_req_lhs;
  assign add1_s_rhs = mac_selected_q ? mac_add1_req_rhs :
      sum_selected_q ? sum_accum_req_rhs : fp32_add1_req_rhs;
  assign add1_s_tag = mac_selected_q ? mac_add1_req_tag :
      sum_selected_q ? {19'd0, sum_accum_req_tag} : fp32_add1_req_tag;
  assign add1_m_ready = mac_selected_q ? mac_add1_rsp_ready :
      sum_selected_q ? sum_accum_rsp_ready :
      fp32_selected_q ? fp32_add1_rsp_ready : 1'b1;

  assign mul0_s_valid = mac_selected_q ? mac_mul0_req_valid : slow_mul_request;
  assign mul0_s_lhs = mac_selected_q ? mac_mul0_req_lhs : fp_alu_operand0;
  assign mul0_s_rhs = mac_selected_q ? mac_mul0_req_rhs : fp_alu_operand1;
  assign mul0_s_lhs_i32 = mac_selected_q ? mac_mul0_req_lhs_i32 : 1'b0;
  assign mul0_s_tag = mac_selected_q ? mac_mul0_req_tag : 54'd0;
  assign mul0_m_ready = mac_selected_q ? mac_mul0_rsp_ready :
      slow_selected ? fp_alu_rsp_ready : 1'b1;

  assign mul1_s_valid = mac_selected_q ? mac_mul1_req_valid : 1'b0;
  assign mul1_s_lhs = mac_mul1_req_lhs;
  assign mul1_s_rhs = mac_mul1_req_rhs;
  assign mul1_s_lhs_i32 = mac_mul1_req_lhs_i32;
  assign mul1_s_tag = mac_mul1_req_tag;
  assign mul1_m_ready = mac_selected_q ? mac_mul1_rsp_ready : 1'b1;

  assign fp32_add0_req_ready = fp32_selected_q && add0_s_ready;
  assign fp32_add1_req_ready = fp32_selected_q && add1_s_ready;
  assign fp32_add0_rsp_valid = fp32_selected_q && add0_m_valid;
  assign fp32_add1_rsp_valid = fp32_selected_q && add1_m_valid;
  assign fp32_add0_rsp_result = add0_m_result;
  assign fp32_add1_rsp_result = add1_m_result;
  assign fp32_add0_rsp_tag = add0_m_tag;
  assign fp32_add1_rsp_tag = add1_m_tag;

  assign sum_pair_req_ready = sum_selected_q && add0_s_ready;
  assign sum_accum_req_ready = sum_selected_q && add1_s_ready;
  assign sum_pair_rsp_valid = sum_selected_q && add0_m_valid;
  assign sum_accum_rsp_valid = sum_selected_q && add1_m_valid;
  assign sum_pair_rsp_result = add0_m_result;
  assign sum_accum_rsp_result = add1_m_result;
  assign sum_pair_rsp_tag = add0_m_tag[4:0];
  assign sum_accum_rsp_tag = add1_m_tag[2:0];

  assign mac_mul0_req_ready = mac_selected_q && mul0_s_ready;
  assign mac_mul1_req_ready = mac_selected_q && mul1_s_ready;
  assign mac_mul0_rsp_valid = mac_selected_q && mul0_m_valid;
  assign mac_mul1_rsp_valid = mac_selected_q && mul1_m_valid;
  assign mac_mul0_rsp_result = mul0_m_result;
  assign mac_mul1_rsp_result = mul1_m_result;
  assign mac_mul0_rsp_tag = mul0_m_tag;
  assign mac_mul1_rsp_tag = mul1_m_tag;
  assign mac_add0_req_ready = mac_selected_q && add0_s_ready;
  assign mac_add1_req_ready = mac_selected_q && add1_s_ready;
  assign mac_add0_rsp_valid = mac_selected_q && add0_m_valid;
  assign mac_add1_rsp_valid = mac_selected_q && add1_m_valid;
  assign mac_add0_rsp_result = add0_m_result;
  assign mac_add1_rsp_result = add1_m_result;
  assign mac_add0_rsp_tag = add0_m_tag;
  assign mac_add1_rsp_tag = add1_m_tag;

  assign fp_alu_req_ready = fp_alu_operation == FP_ALU_MUL
      ? (slow_selected && mul0_s_ready)
      : (slow_selected && add0_s_ready);
  assign fp_alu_rsp_valid = slow_selected && (mul0_m_valid || add0_m_valid);
  assign fp_alu_rsp_result = mul0_m_valid ? mul0_m_result : add0_m_result;

  npu_fp32_add_pipeline #(.TAG_WIDTH(22)) u_shared_add_lane0 (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(fp_arith_clear),
    .s_valid_i(add0_s_valid), .s_ready_o(add0_s_ready),
    .s_lhs_i(add0_s_lhs), .s_rhs_i(add0_s_rhs), .s_tag_i(add0_s_tag),
    .m_valid_o(add0_m_valid), .m_ready_i(add0_m_ready),
    .m_result_o(add0_m_result), .m_tag_o(add0_m_tag)
  );

  npu_fp32_add_pipeline #(.TAG_WIDTH(22)) u_shared_add_lane1 (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(fp_arith_clear),
    .s_valid_i(add1_s_valid), .s_ready_o(add1_s_ready),
    .s_lhs_i(add1_s_lhs), .s_rhs_i(add1_s_rhs), .s_tag_i(add1_s_tag),
    .m_valid_o(add1_m_valid), .m_ready_i(add1_m_ready),
    .m_result_o(add1_m_result), .m_tag_o(add1_m_tag)
  );

  npu_fp32_mul_pipeline #(.TAG_WIDTH(54)) u_shared_mul_lane0 (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(fp_arith_clear),
    .s_valid_i(mul0_s_valid), .s_ready_o(mul0_s_ready),
    .s_lhs_i(mul0_s_lhs), .s_rhs_i(mul0_s_rhs),
    .s_lhs_i32_i(mul0_s_lhs_i32), .s_tag_i(mul0_s_tag),
    .m_valid_o(mul0_m_valid), .m_ready_i(mul0_m_ready),
    .m_result_o(mul0_m_result), .m_tag_o(mul0_m_tag)
  );

  npu_fp32_mul_pipeline #(.TAG_WIDTH(54)) u_shared_mul_lane1 (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(fp_arith_clear),
    .s_valid_i(mul1_s_valid), .s_ready_o(mul1_s_ready),
    .s_lhs_i(mul1_s_lhs), .s_rhs_i(mul1_s_rhs),
    .s_lhs_i32_i(mul1_s_lhs_i32), .s_tag_i(mul1_s_tag),
    .m_valid_o(mul1_m_valid), .m_ready_i(mul1_m_ready),
    .m_result_o(mul1_m_result), .m_tag_o(mul1_m_tag)
  );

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
    .fp_alu_req_valid_o(fp_alu_req_valid),
    .fp_alu_req_ready_i(fp_alu_req_ready),
    .fp_alu_operation_o(fp_alu_operation),
    .fp_alu_operand0_o(fp_alu_operand0),
    .fp_alu_operand1_o(fp_alu_operand1),
    .fp_alu_rsp_valid_i(fp_alu_rsp_valid),
    .fp_alu_rsp_ready_o(fp_alu_rsp_ready),
    .fp_alu_rsp_result_i(fp_alu_rsp_result),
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
    .l1_rsp_status_i(fp32_l1_rsp_status),
    .add0_req_valid_o(fp32_add0_req_valid),
    .add0_req_ready_i(fp32_add0_req_ready),
    .add0_req_lhs_o(fp32_add0_req_lhs),
    .add0_req_rhs_o(fp32_add0_req_rhs),
    .add0_req_tag_o(fp32_add0_req_tag),
    .add0_rsp_valid_i(fp32_add0_rsp_valid),
    .add0_rsp_ready_o(fp32_add0_rsp_ready),
    .add0_rsp_result_i(fp32_add0_rsp_result),
    .add0_rsp_tag_i(fp32_add0_rsp_tag),
    .add1_req_valid_o(fp32_add1_req_valid),
    .add1_req_ready_i(fp32_add1_req_ready),
    .add1_req_lhs_o(fp32_add1_req_lhs),
    .add1_req_rhs_o(fp32_add1_req_rhs),
    .add1_req_tag_o(fp32_add1_req_tag),
    .add1_rsp_valid_i(fp32_add1_rsp_valid),
    .add1_rsp_ready_o(fp32_add1_rsp_ready),
    .add1_rsp_result_i(fp32_add1_rsp_result),
    .add1_rsp_tag_i(fp32_add1_rsp_tag)
  );

  npu_complex_fp32_mac_stream u_fp32_mac_stream (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(mac_task_valid),
    .task_ready_o(mac_task_ready),
    .desc_valid_i(mac_desc_valid),
    .src0_base_i(route_src0_base[19:0]),
    .src1_base_i(route_src1_base[19:0]),
    .row_scale_base_i(route_src2_base[19:0]),
    .dst_base_i(route_dst_base[19:0]),
    .row_stride_i(route_mac_stride),
    .src1_row_stride_i(route_src1_stride[19:0]),
    .length_i(route_length[8:0]),
    .rows_i(route_rows[5:0]),
    .src0_i32_i(route_fp32_mac_i32),
    .row_scale_enable_i(route_fp32_mac_row_scale),
    .reduce_rows_i(reduce_mac_opcode),
    .done_valid_o(mac_done_valid),
    .done_ready_i(task_active_q && mac_selected_q && done_ready_i),
    .done_status_o(mac_done_status),
    .done_fault_addr_o(mac_done_fault_addr),
    .done_progress_o(mac_done_progress),
    .write_intent_o(mac_write_intent),
    .write_intent_addr_o(mac_write_intent_addr),
    .l1_req_valid_o(mac_l1_req_valid),
    .l1_req_ready_i(mac_l1_req_ready),
    .l1_req_write_o(mac_l1_req_write),
    .l1_req_addr_o(mac_l1_req_addr),
    .l1_req_wdata_o(mac_l1_req_wdata),
    .l1_req_wstrb_o(mac_l1_req_wstrb),
    .l1_rsp_valid_i(mac_l1_rsp_valid),
    .l1_rsp_ready_o(mac_l1_rsp_ready),
    .l1_rsp_rdata_i(mac_l1_rsp_rdata),
    .l1_rsp_status_i(mac_l1_rsp_status),
    .mul0_req_valid_o(mac_mul0_req_valid),
    .mul0_req_ready_i(mac_mul0_req_ready),
    .mul0_req_lhs_o(mac_mul0_req_lhs),
    .mul0_req_rhs_o(mac_mul0_req_rhs),
    .mul0_req_lhs_i32_o(mac_mul0_req_lhs_i32),
    .mul0_req_tag_o(mac_mul0_req_tag),
    .mul0_rsp_valid_i(mac_mul0_rsp_valid),
    .mul0_rsp_ready_o(mac_mul0_rsp_ready),
    .mul0_rsp_result_i(mac_mul0_rsp_result),
    .mul0_rsp_tag_i(mac_mul0_rsp_tag),
    .mul1_req_valid_o(mac_mul1_req_valid),
    .mul1_req_ready_i(mac_mul1_req_ready),
    .mul1_req_lhs_o(mac_mul1_req_lhs),
    .mul1_req_rhs_o(mac_mul1_req_rhs),
    .mul1_req_lhs_i32_o(mac_mul1_req_lhs_i32),
    .mul1_req_tag_o(mac_mul1_req_tag),
    .mul1_rsp_valid_i(mac_mul1_rsp_valid),
    .mul1_rsp_ready_o(mac_mul1_rsp_ready),
    .mul1_rsp_result_i(mac_mul1_rsp_result),
    .mul1_rsp_tag_i(mac_mul1_rsp_tag),
    .add0_req_valid_o(mac_add0_req_valid),
    .add0_req_ready_i(mac_add0_req_ready),
    .add0_req_lhs_o(mac_add0_req_lhs),
    .add0_req_rhs_o(mac_add0_req_rhs),
    .add0_req_tag_o(mac_add0_req_tag),
    .add0_rsp_valid_i(mac_add0_rsp_valid),
    .add0_rsp_ready_o(mac_add0_rsp_ready),
    .add0_rsp_result_i(mac_add0_rsp_result),
    .add0_rsp_tag_i(mac_add0_rsp_tag),
    .add1_req_valid_o(mac_add1_req_valid),
    .add1_req_ready_i(mac_add1_req_ready),
    .add1_req_lhs_o(mac_add1_req_lhs),
    .add1_req_rhs_o(mac_add1_req_rhs),
    .add1_req_tag_o(mac_add1_req_tag),
    .add1_rsp_valid_i(mac_add1_rsp_valid),
    .add1_rsp_ready_o(mac_add1_rsp_ready),
    .add1_rsp_result_i(mac_add1_rsp_result),
    .add1_rsp_tag_i(mac_add1_rsp_tag)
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
    .l1_rsp_status_i(sum_l1_rsp_status),
    .pair_add_req_valid_o(sum_pair_req_valid),
    .pair_add_req_ready_i(sum_pair_req_ready),
    .pair_add_req_lhs_o(sum_pair_req_lhs),
    .pair_add_req_rhs_o(sum_pair_req_rhs),
    .pair_add_req_tag_o(sum_pair_req_tag),
    .pair_add_rsp_valid_i(sum_pair_rsp_valid),
    .pair_add_rsp_ready_o(sum_pair_rsp_ready),
    .pair_add_rsp_result_i(sum_pair_rsp_result),
    .pair_add_rsp_tag_i(sum_pair_rsp_tag),
    .accum_add_req_valid_o(sum_accum_req_valid),
    .accum_add_req_ready_i(sum_accum_req_ready),
    .accum_add_req_lhs_o(sum_accum_req_lhs),
    .accum_add_req_rhs_o(sum_accum_req_rhs),
    .accum_add_req_tag_o(sum_accum_req_tag),
    .accum_add_rsp_valid_i(sum_accum_rsp_valid),
    .accum_add_rsp_ready_o(sum_accum_rsp_ready),
    .accum_add_rsp_result_i(sum_accum_rsp_result),
    .accum_add_rsp_tag_i(sum_accum_rsp_tag)
  );

endmodule
