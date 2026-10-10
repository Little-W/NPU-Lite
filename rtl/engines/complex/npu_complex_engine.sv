module npu_complex_engine #(
  // Qwen's 32K reusable instruction graph does not contain FP32_SUM/FP16_SUM
  // commands.  Keep the general-purpose implementation as the default, and
  // let the FPGA deployment profile prove this legacy route unreachable at
  // elaboration so its stream datapaths can be removed by synthesis.
  parameter bit ENABLE_GENERIC_SUM_STREAMS = 1'b1,
  parameter bit ENABLE_GENERIC_SOFTMAX_STAT = 1'b1,
  // The Qwen FPGA command graph can use a deployment profile without the
  // legacy scalar sequencer.  Unsupported fallback commands complete with an
  // explicit ILLEGAL_OPCODE status instead of silently dropping the task.
  parameter bit ENABLE_LEGACY_SLOW_CONTROLLER = 1'b1,
  // The compact Qwen deployment retains only the generic NORM command in the
  // scalar sequencer; all other supported operations must use stream engines.
  parameter bit ENABLE_QWEN_NORM_ONLY_CONTROLLER = 1'b0,
  // Qwen's production stream contains no binary16 mixed-arithmetic commands.
  // Tie the mode off in that deployment profile so synthesis can remove the
  // packed-FP16 arithmetic branches from the two shared mixed-FMA lanes.
  parameter bit ENABLE_FP16_MIXED_PIPELINE = 1'b1,
  // Deployment profiles may omit the standalone MIXED_FMA command stream
  // while retaining the shared FMA lanes used by other Complex operators.
  parameter bit ENABLE_MIXED_FMA_STREAM = 1'b1,
  parameter int unsigned RMS_A8_CACHE_DEPTH = 2048
) (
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
  input  logic [2:0]    l1_rsp_status_i,

  // Mixed FMA can issue one L1 read and one L1 write in the same cycle.
  // Other Complex operators continue to use the original unified port.
  output logic          l1_write_req_valid_o,
  input  logic          l1_write_req_ready_i,
  output logic [19:0]   l1_write_req_addr_o,
  output logic [63:0]   l1_write_req_wdata_o,
  output logic [7:0]    l1_write_req_wstrb_o,
  input  logic          l1_write_rsp_valid_i,
  output logic          l1_write_rsp_ready_o,
  input  logic [2:0]    l1_write_rsp_status_i
);

  import npu_engine_pkg::*;

  logic                 mem_req_valid;
  logic                 mem_req_ready;
  logic                 mem_req_write;
  logic [2:0]           mem_req_kind;
  logic [19:0]          mem_req_addr;
  logic [1:0]           mem_req_dtype;
  logic signed [31:0]   mem_req_value;
  logic                 ctl_mem_req_valid;
  logic                 ctl_mem_req_ready;
  logic                 ctl_mem_req_write;
  logic [2:0]           ctl_mem_req_kind;
  logic [19:0]          ctl_mem_req_addr;
  logic [1:0]           ctl_mem_req_dtype;
  logic signed [31:0]   ctl_mem_req_value;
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
  logic                 ctl_math_req_valid;
  logic                 ctl_math_req_ready;
  logic [3:0]           ctl_math_operation;
  logic [31:0]          ctl_math_operand0;
  logic [31:0]          ctl_math_operand1;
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
  logic                 controller_task_ready;
  logic                 controller_done_valid;
  logic [7:0]           controller_done_status;
  logic [47:0]          controller_done_fault_addr;
  logic [63:0]          controller_done_progress;
  logic                 controller_l1_req_valid;
  logic                 controller_l1_req_write;
  logic [19:0]          controller_l1_req_addr;
  logic [63:0]          controller_l1_req_wdata;
  logic [7:0]           controller_l1_req_wstrb;
  logic                 controller_l1_rsp_ready;
  logic                 unused_slow_write_intent;
  logic [19:0]          unused_slow_write_intent_addr;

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
  logic                 unused_stream_write_intent;
  logic [19:0]          unused_stream_write_intent_addr;
  logic                 rope_stream_task_ready, rope_stream_done_valid;
  logic [7:0]           rope_stream_done_status;
  logic [47:0]          rope_stream_done_fault_addr;
  logic [63:0]          rope_stream_done_progress;
  logic                 rope_stream_l1_req_valid, rope_stream_l1_req_ready;
  logic                 rope_stream_l1_req_write;
  logic [19:0]          rope_stream_l1_req_addr;
  logic [63:0]          rope_stream_l1_req_wdata;
  logic [7:0]           rope_stream_l1_req_wstrb;
  logic                 rope_stream_l1_rsp_valid, rope_stream_l1_rsp_ready;
  logic                 qact_stream_task_ready, qact_stream_done_valid;
  logic [7:0]           qact_stream_done_status;
  logic [47:0]          qact_stream_done_fault_addr;
  logic [63:0]          qact_stream_done_progress;
  logic                 qact_stream_l1_req_valid, qact_stream_l1_req_ready;
  logic                 qact_stream_l1_req_write;
  logic [19:0]          qact_stream_l1_req_addr;
  logic [63:0]          qact_stream_l1_req_wdata;
  logic [7:0]           qact_stream_l1_req_wstrb;
  logic                 qact_stream_l1_rsp_valid, qact_stream_l1_rsp_ready;
  logic                 unused_qact_stream_write_intent;
  logic [19:0]          unused_qact_stream_write_intent_addr;
  logic                 argmax_stream_task_ready, argmax_stream_done_valid;
  logic [7:0]           argmax_stream_done_status;
  logic [47:0]          argmax_stream_done_fault_addr;
  logic [63:0]          argmax_stream_done_progress;
  logic                 argmax_stream_l1_req_valid;
  logic                 argmax_stream_l1_req_ready;
  logic                 argmax_stream_l1_req_write;
  logic [19:0]          argmax_stream_l1_req_addr;
  logic [63:0]          argmax_stream_l1_req_wdata;
  logic [7:0]           argmax_stream_l1_req_wstrb;
  logic                 argmax_stream_l1_rsp_valid;
  logic                 argmax_stream_l1_rsp_ready;
  logic                 unused_argmax_stream_write_intent;
  logic [19:0]          unused_argmax_stream_write_intent_addr;
  logic                 quant_stream_task_ready, quant_stream_done_valid;
  logic [7:0]           quant_stream_done_status;
  logic [47:0]          quant_stream_done_fault_addr;
  logic [63:0]          quant_stream_done_progress;
  logic                 quant_stream_l1_req_valid;
  logic                 quant_stream_l1_req_ready;
  logic                 quant_stream_l1_req_write;
  logic [19:0]          quant_stream_l1_req_addr;
  logic [63:0]          quant_stream_l1_req_wdata;
  logic [7:0]           quant_stream_l1_req_wstrb;
  logic                 quant_stream_l1_rsp_valid;
  logic                 quant_stream_l1_rsp_ready;
  logic                 unused_quant_stream_write_intent;
  logic [19:0]          unused_quant_stream_write_intent_addr;
  logic                 qact_lut_cache_valid;
  logic [19:0]          qact_lut_cache_params_addr;
  logic                 qact_lut_read_valid;
  logic [7:0]           qact_lut_index0, qact_lut_index1;
  logic [7:0]           qact_lut_index2, qact_lut_index3;
  logic [7:0]           qact_lut_index4, qact_lut_index5;
  logic [7:0]           qact_lut_index6, qact_lut_index7;
  logic [7:0]           qact_lut_value0, qact_lut_value1;
  logic [7:0]           qact_lut_value2, qact_lut_value3;
  logic [7:0]           qact_lut_value4, qact_lut_value5;
  logic [7:0]           qact_lut_value6, qact_lut_value7;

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
  logic                 unused_fp32_write_intent;
  logic [19:0]          unused_fp32_write_intent_addr;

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
  logic                 unused_sum_write_intent;
  logic [19:0]          unused_sum_write_intent_addr;
  logic                 hsum_task_ready, hsum_done_valid;
  logic [7:0]           hsum_done_status;
  logic [47:0]          hsum_done_fault_addr;
  logic [63:0]          hsum_done_progress;
  logic                 hsum_l1_req_valid, hsum_l1_req_ready;
  logic                 hsum_l1_req_write;
  logic [19:0]          hsum_l1_req_addr;
  logic [63:0]          hsum_l1_req_wdata;
  logic [7:0]           hsum_l1_req_wstrb;
  logic                 hsum_l1_rsp_valid, hsum_l1_rsp_ready;
  logic                 unused_hsum_write_intent;
  logic [19:0]          unused_hsum_write_intent_addr;
  logic                 hsum_fma0_req_valid, hsum_fma0_req_ready;
  logic                 hsum_fma1_req_valid, hsum_fma1_req_ready;
  logic [63:0]          hsum_fma0_req_a, hsum_fma0_req_b, hsum_fma0_req_c;
  logic [63:0]          hsum_fma1_req_a, hsum_fma1_req_b, hsum_fma1_req_c;
  logic [22:0]          hsum_fma0_req_tag, hsum_fma1_req_tag;
  logic                 hsum_fma0_rsp_valid, hsum_fma0_rsp_ready;
  logic                 hsum_fma1_rsp_valid, hsum_fma1_rsp_ready;
  logic [63:0]          hsum_fma0_rsp_result, hsum_fma1_rsp_result;
  logic [22:0]          hsum_fma0_rsp_tag, hsum_fma1_rsp_tag;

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
  logic                 unused_mac_write_intent;
  logic [19:0]          unused_mac_write_intent_addr;

  logic                 mixed_task_ready, mixed_done_valid;
  logic [7:0]           mixed_done_status;
  logic [47:0]          mixed_done_fault_addr;
  logic [63:0]          mixed_done_progress;
  logic                 mixed_l1_req_valid, mixed_l1_req_ready;
  logic                 mixed_l1_req_write;
  logic [19:0]          mixed_l1_req_addr;
  logic [63:0]          mixed_l1_req_wdata;
  logic [7:0]           mixed_l1_req_wstrb;
  logic                 mixed_l1_rsp_valid, mixed_l1_rsp_ready;
  logic [63:0]          mixed_l1_rsp_rdata;
  logic [2:0]           mixed_l1_rsp_status;
  logic                 mixed_l1_write_req_valid, mixed_l1_write_req_ready;
  logic [19:0]          mixed_l1_write_req_addr;
  logic [63:0]          mixed_l1_write_req_wdata;
  logic [7:0]           mixed_l1_write_req_wstrb;
  logic                 mixed_l1_write_rsp_valid, mixed_l1_write_rsp_ready;
  logic [2:0]           mixed_l1_write_rsp_status;
  logic                 unused_mixed_write_intent;
  logic [19:0]          unused_mixed_write_intent_addr;
  logic                 mixed_fma0_req_valid, mixed_fma0_req_ready;
  logic                 mixed_fma1_req_valid, mixed_fma1_req_ready;
  logic [63:0]          mixed_fma0_req_a, mixed_fma0_req_b, mixed_fma0_req_c;
  logic [63:0]          mixed_fma1_req_a, mixed_fma1_req_b, mixed_fma1_req_c;
  logic                 mixed_fma0_req_a_i32, mixed_fma1_req_a_i32;
  logic [4:0]           mixed_fma0_req_fraction_bits;
  logic [4:0]           mixed_fma1_req_fraction_bits;
  logic [22:0]          mixed_fma0_req_tag, mixed_fma1_req_tag;
  logic                 mixed_fma0_rsp_valid, mixed_fma0_rsp_ready;
  logic                 mixed_fma1_rsp_valid, mixed_fma1_rsp_ready;
  logic [63:0]          mixed_fma0_rsp_result, mixed_fma1_rsp_result;
  logic [22:0]          mixed_fma0_rsp_tag, mixed_fma1_rsp_tag;

  logic                 dynamic_task_ready, dynamic_done_valid;
  logic [7:0]           dynamic_done_status;
  logic [47:0]          dynamic_done_fault_addr;
  logic [63:0]          dynamic_done_progress;
  logic                 dynamic_l1_req_valid, dynamic_l1_req_ready;
  logic                 dynamic_l1_req_write;
  logic [19:0]          dynamic_l1_req_addr;
  logic [63:0]          dynamic_l1_req_wdata;
  logic [7:0]           dynamic_l1_req_wstrb;
  logic                 dynamic_l1_rsp_valid, dynamic_l1_rsp_ready;
  logic [63:0]          dynamic_l1_rsp_rdata;
  logic [2:0]           dynamic_l1_rsp_status;
  logic                 unused_dynamic_write_intent;
  logic [19:0]          unused_dynamic_write_intent_addr;
  logic                 online_task_ready, online_done_valid;
  logic [3:0]           online_fma_req_valid, online_fma_req_ready;
  logic [255:0]         online_fma_req_a, online_fma_req_b, online_fma_req_c;
  logic [23:0]          online_fma_req_tag;
  logic [3:0]           online_fma_rsp_valid, online_fma_rsp_ready;
  logic [255:0]         online_fma_rsp_result;
  logic [23:0]          online_fma_rsp_tag;
  logic                 online_math_req_valid, online_math_req_ready;
  logic [3:0]           online_math_operation;
  logic [31:0]          online_math_operand0, online_math_operand1;
  logic                 online_math_rsp_valid, online_math_rsp_ready;
  logic [31:0]          online_math_result;
  logic                 dynamic_math_req_valid, dynamic_math_req_ready;
  logic [3:0]           dynamic_math_operation;
  logic [31:0]          dynamic_math_operand0, dynamic_math_operand1;
  logic                 dynamic_math_rsp_valid, dynamic_math_rsp_ready;
  logic [31:0]          dynamic_math_result;
  logic [7:0]           online_done_status;
  logic [47:0]          online_done_fault_addr;
  logic [63:0]          online_done_progress;
  logic                 online_l1_req_valid, online_l1_req_ready;
  logic                 online_l1_req_write;
  logic [19:0]          online_l1_req_addr;
  logic [63:0]          online_l1_req_wdata;
  logic [7:0]           online_l1_req_wstrb;
  logic                 online_l1_rsp_valid, online_l1_rsp_ready;
  logic [63:0]          online_l1_rsp_rdata;
  logic [2:0]           online_l1_rsp_status;
  logic                 unused_online_write_intent;
  logic [19:0]          unused_online_write_intent_addr;
  logic                 dynamic_fma0_req_valid, dynamic_fma0_req_ready;
  logic                 dynamic_fma1_req_valid, dynamic_fma1_req_ready;
  logic [31:0]          dynamic_fma0_req_a, dynamic_fma0_req_b;
  logic [31:0]          dynamic_fma0_req_c;
  logic [31:0]          dynamic_fma1_req_a, dynamic_fma1_req_b;
  logic [31:0]          dynamic_fma1_req_c;
  logic [22:0]          dynamic_fma0_req_tag, dynamic_fma1_req_tag;
  logic                 dynamic_fma0_rsp_valid, dynamic_fma0_rsp_ready;
  logic                 dynamic_fma1_rsp_valid, dynamic_fma1_rsp_ready;
  logic [31:0]          dynamic_fma0_rsp_result, dynamic_fma1_rsp_result;
  logic [22:0]          dynamic_fma0_rsp_tag, dynamic_fma1_rsp_tag;

  logic                 rms_task_ready, rms_done_valid;
  logic [7:0]           rms_done_status;
  logic [47:0]          rms_done_fault_addr;
  logic [63:0]          rms_done_progress;
  logic                 rms_l1_req_valid, rms_l1_req_ready;
  logic                 rms_l1_req_write;
  logic [19:0]          rms_l1_req_addr;
  logic [63:0]          rms_l1_req_wdata;
  logic [7:0]           rms_l1_req_wstrb;
  logic                 rms_l1_rsp_valid, rms_l1_rsp_ready;
  logic                 unused_rms_write_intent;
  logic [19:0]          unused_rms_write_intent_addr;
  logic                 rms_fma0_req_valid, rms_fma0_req_ready;
  logic                 rms_fma1_req_valid, rms_fma1_req_ready;
  logic [31:0]          rms_fma0_req_a, rms_fma0_req_b, rms_fma0_req_c;
  logic [31:0]          rms_fma1_req_a, rms_fma1_req_b, rms_fma1_req_c;
  logic [22:0]          rms_fma0_req_tag, rms_fma1_req_tag;
  logic                 rms_fma0_rsp_valid, rms_fma0_rsp_ready;
  logic                 rms_fma1_rsp_valid, rms_fma1_rsp_ready;
  logic                 rms_math_req_valid, rms_math_req_ready;
  logic [3:0]           rms_math_operation;
  logic [31:0]          rms_math_operand0, rms_math_operand1;
  logic                 rms_math_rsp_valid, rms_math_rsp_ready;
  logic [31:0]          rms_math_result;
  logic                 datapath_math_req_valid;
  logic                 datapath_math_req_ready;
  logic [3:0]           datapath_math_operation;
  logic [31:0]          datapath_math_operand0, datapath_math_operand1;
  logic                 datapath_math_rsp_valid;
  logic                 datapath_math_rsp_ready;
  logic [31:0]          datapath_math_rsp_result;
  logic                 shared_alu_flight_q;
  logic [5:0]           fma0_vector_outstanding_q;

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

  logic                 mac_fma0_req_valid, mac_fma0_req_ready;
  logic                 mac_fma1_req_valid, mac_fma1_req_ready;
  logic [31:0]          mac_fma0_req_a, mac_fma0_req_b, mac_fma0_req_c;
  logic [31:0]          mac_fma1_req_a, mac_fma1_req_b, mac_fma1_req_c;
  logic                 mac_fma0_req_a_i32, mac_fma1_req_a_i32;
  logic [22:0]          mac_fma0_req_tag, mac_fma1_req_tag;
  logic                 mac_fma0_rsp_valid, mac_fma0_rsp_ready;
  logic                 mac_fma1_rsp_valid, mac_fma1_rsp_ready;
  logic [31:0]          mac_fma0_rsp_result, mac_fma1_rsp_result;
  logic [22:0]          mac_fma0_rsp_tag, mac_fma1_rsp_tag;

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

  logic                 fma0_s_valid, fma0_s_ready, fma0_s_a_i32;
  logic [4:0]           fma0_s_a_fraction_bits;
  logic [63:0]          fma0_s_a, fma0_s_b, fma0_s_c;
  logic [22:0]          fma0_s_tag;
  logic                 fma0_m_valid, fma0_m_ready;
  logic [63:0]          fma0_m_result;
  logic [22:0]          fma0_m_tag;
  logic                 fma0_pipe_valid, fma0_pipe_ready;
  logic [63:0]          fma0_pipe_result;
  logic [22:0]          fma0_pipe_tag;
  logic [86:0]          fma0_fifo_data;
  logic                 fma1_s_valid, fma1_s_ready, fma1_s_a_i32;
  logic [4:0]           fma1_s_a_fraction_bits;
  logic [63:0]          fma1_s_a, fma1_s_b, fma1_s_c;
  logic [22:0]          fma1_s_tag;
  logic                 fma1_m_valid, fma1_m_ready;
  logic [63:0]          fma1_m_result;
  logic [22:0]          fma1_m_tag;
  logic                 fma1_pipe_valid, fma1_pipe_ready;
  logic [63:0]          fma1_pipe_result;
  logic [22:0]          fma1_pipe_tag;
  logic [86:0]          fma1_fifo_data;
  logic [1:0] online_pair_req_valid, online_pair_req_ready;
  logic [127:0] online_pair_req_a, online_pair_req_b, online_pair_req_c;
  logic [45:0] online_pair_req_tag;
  logic [1:0] online_pair_rsp_valid, online_pair_rsp_ready;
  logic [127:0] online_pair_rsp_result;
  logic [45:0] online_pair_rsp_tag;
  logic                 l1_req_mux_valid, l1_req_mux_ready;
  logic                 l1_req_mux_write;
  logic [19:0]          l1_req_mux_addr;
  logic [63:0]          l1_req_mux_wdata;
  logic [7:0]           l1_req_mux_wstrb;
  logic [92:0]          l1_req_fifo_data;
  logic                 unused_l1_req_empty_after;
  logic                 unused_fma0_empty_after;
  logic                 unused_fma1_empty_after;

  logic                 task_active_q;
  logic                 stream_selected_q;
  logic                 stream_qact_q;
  logic                 stream_argmax_q;
  logic                 stream_quant_q;
  logic                 fp32_selected_q;
  logic                 sum_selected_q, sum_fp16_q;
  logic                 mac_selected_q;
  logic                 mixed_selected_q, mixed_fp16_q, mixed_add_q;
  logic                 dynamic_selected_q, dynamic_rms_q;
  logic                 online_selected_q;
  logic                 mixed_convert_only_q, mixed_f2i_only_q;
  logic                 mixed_input_fixed_q, mixed_output_fixed_q;
  logic [4:0]           mixed_input_fraction_bits_q;
  logic [4:0]           mixed_output_fraction_bits_q;
  logic                 route_pending_q, validate_pending_q, launch_q;
  logic [7:0]           opcode_route_q;
  logic [7:0]           launch_quant_opcode_q;
  logic [2047:0]        desc_route_q;
  logic                 launch_desc_valid_q;
  logic                 launch_mac_i32_q, launch_mac_row_scale_q;
  logic                 launch_mac_dst_zero_q;
  logic                 launch_reduce_mac_q;
  logic [2:0]           launch_slice_role_q;
  logic [19:0]          launch_src0_base_q, launch_src1_base_q;
  logic [19:0]          launch_src2_base_q, launch_dst_base_q;
  logic [19:0]          launch_qparams_base_q;
  logic [19:0]          launch_quant_qparams_base_q;
  logic [1:0]           launch_src0_dtype_q, launch_src1_dtype_q;
  logic [1:0]           launch_dst_dtype_q;
  logic [19:0]          launch_row_stride_q, launch_src1_stride_q;
  logic [8:0]           launch_length_q;
  logic [1:0]           launch_online_stats_mode_q;
  logic                 launch_online_int16_q;
  logic [7:0]           launch_online_valid_length_q;
  logic [3:0]           launch_online_score_exp_q;
  logic [5:0]           launch_online_value_exp_q;
  logic [12:0]          launch_dynamic_length_q;
  logic                 launch_dynamic_source_int8_q;
  logic [5:0]           launch_rows_q;
  // Descriptor checks are captured in the existing route-to-validate stage.
  // Grouping them keeps the following launch cycle to a shallow selection
  // without inserting another issue cycle.
  logic                 route_common_desc_q;
  logic                 stream_format_q, stream_address_q;
  logic                 quant_stream_format_q, quant_stream_address_q;
  logic                 qact_stream_format_q, qact_stream_address_q;
  logic                 argmax_stream_format_q, argmax_stream_address_q;
  logic                 fp32_format_q, fp32_address_q;
  logic                 sum_format_q, sum_address_q;
  logic                 mac_format_q, mac_address_q;
  logic                 mixed_format_q, mixed_address_q;
  logic                 route_reserved_common_q;
  logic                 route_reserved_full_tail_q;
  logic                 route_reserved_qact_q;
  logic                 route_reserved_sum_mac_tail_q;
  logic                 route_reserved_mixed_tail_q;
  logic                 route_src2_stride_zero_q;
  logic                 dynamic_format_q, dynamic_address_q;
  logic                 online_format_q, online_address_q;
  logic [24:0]          route_src0_end_q, route_src1_end_q, route_dst_end_q;
  logic [24:0]          route_mac_dst_end_q, route_src2_end_q;
  logic [24:0]          route_sum_dst_end_q;
  logic [24:0]          route_argmax_src_end_q, route_argmax_dst_end_q;
  logic [24:0]          route_online_src0_end_q, route_online_src1_end_q;
  logic [24:0]          route_online_dst_end_q;

  logic [50:0] input_word, ctl_input_word;
  logic [108:0] slow_mem_req_fifo_data;
  logic unused_slow_mem_req_fifo_empty;
  logic [67:0] slow_math_req_fifo_data;
  logic unused_slow_math_req_fifo_empty;
  logic [31:0] metadata_rsp_value;
  wire [63:0] source_response_element;
  wire unused_command_id = ^command_id_i;
  assign mem_rsp_element = {{32{metadata_rsp_value[31]}}, metadata_rsp_value};

  wire [63:0] route_src0_base = desc_route_q[64 +: 64];
  wire [63:0] route_src1_base = desc_route_q[128 +: 64];
  wire [63:0] route_src2_base = desc_route_q[192 +: 64];
  wire [63:0] route_dst_base = desc_route_q[256 +: 64];
  wire [63:0] route_aux0_base = desc_route_q[320 +: 64];
  wire [63:0] route_qparams_base = desc_route_q[16'ha0 * 8 +: 64];
  wire [31:0] route_numeric_cfg = desc_route_q[448 +: 32];
  wire [1:0] route_src0_dtype = route_numeric_cfg[1:0];
  wire [1:0] route_src1_dtype = route_numeric_cfg[3:2];
  wire [1:0] route_dst_dtype = route_numeric_cfg[7:6];
  wire [31:0] route_rows = desc_route_q[16'h40 * 8 +: 32];
  wire [31:0] route_length = desc_route_q[16'h44 * 8 +: 32];
  wire [31:0] route_valid_length = desc_route_q[16'h48 * 8 +: 32];
  wire [31:0] route_function = desc_route_q[16'h4c * 8 +: 32];
  wire [31:0] route_src0_stride = desc_route_q[16'h50 * 8 +: 32];
  wire [31:0] route_src1_stride = desc_route_q[16'h54 * 8 +: 32];
  wire [31:0] route_src2_stride = desc_route_q[16'h58 * 8 +: 32];
  wire [31:0] route_dst_stride = desc_route_q[16'h5c * 8 +: 32];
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
  wire route_mixed_fp16 = route_numeric_cfg[1:0] == NPU_DTYPE_INT16;
  wire [8:0] route_fp16_blocks =
      (route_length[8:0] + 9'd7) >> 3;
  wire [19:0] route_mixed_stride = route_mixed_fp16
      ? {7'd0, route_fp16_blocks, 4'b0000} : route_fp32_stride;
  wire reduce_mac_opcode = opcode_route_q == NPU_COMPLEX_FP32_REDUCE_MAC;
  wire mul_scale_opcode = opcode_route_q == NPU_COMPLEX_FP32_MUL_SCALE;
  wire mac_opcode = opcode_route_q == NPU_COMPLEX_FP32_MAC ||
      reduce_mac_opcode || mul_scale_opcode;
  wire mac_fp16_mode = mac_opcode && route_mixed_fp16;
  wire [19:0] route_mac_stride =
      mac_fp16_mode ? route_mixed_stride :
      reduce_mac_opcode && route_fp32_stride < 20'd64
          ? 20'd64 : route_fp32_stride;
  wire [24:0] route_mac_dst_end = {5'd0, route_dst_base[19:0]} +
      (reduce_mac_opcode ? {5'd0, route_mac_stride} : route_tensor_bytes);
  wire route_dst_src0_safe = route_dst_base == route_src0_base ||
      route_dst_end_q <= {5'd0, route_src0_base[19:0]} ||
      route_src0_end_q <= {5'd0, route_dst_base[19:0]};
  wire route_dst_src1_safe =
      route_dst_end_q <= {5'd0, route_src1_base[19:0]} ||
      route_src1_end_q <= {5'd0, route_dst_base[19:0]};
  wire route_mac_dst_src0_safe =
      route_mac_dst_end_q <= {5'd0, route_src0_base[19:0]} ||
      route_src0_end_q <= {5'd0, route_dst_base[19:0]};
  wire route_mac_dst_src1_safe =
      route_mac_dst_end_q <= {5'd0, route_src1_base[19:0]} ||
      route_src1_end_q <= {5'd0, route_dst_base[19:0]};
  wire [2:0] route_slice_role = desc_route_q[16'hac * 8 +: 3];
  wire [18:0] route_complex_meta = desc_route_q[16'hac * 8 +: 19];
  wire route_fp32_mac_i32 = desc_route_q[16'hac * 8];
  wire route_fp32_mac_row_scale = desc_route_q[16'hac * 8 + 1];
  wire route_fp32_mac_src1_feature = desc_route_q[16'hac * 8 + 2];
  wire [24:0] route_row_scale_bytes =
      {15'd0, route_rows[5:0], 4'b0000};
  wire [24:0] route_src2_end = {5'd0, route_src2_base[19:0]} +
                               route_row_scale_bytes;
  wire [24:0] route_sum_dst_bytes = {16'd0, route_rows[5:0], 3'b000};
  wire [24:0] route_sum_dst_end =
      {5'd0, route_dst_base[19:0]} + route_sum_dst_bytes;
  wire [4:0] route_argmax_tiles =
      route_length[8:4] + {4'd0, |route_length[3:0]};
  wire [24:0] route_argmax_src_end =
      {5'd0, route_src0_base[19:0]} +
      {14'd0, route_argmax_tiles, 6'b000000};
  wire [24:0] route_argmax_dst_end =
      {5'd0, route_dst_base[19:0]} + 25'd4;
  wire [2:0] route_quant_src0_bytes = dtype_bytes(route_src0_dtype);
  wire [2:0] route_quant_src1_bytes = dtype_bytes(route_src1_dtype);
  wire [2:0] route_quant_dst_bytes = dtype_bytes(route_dst_dtype);
  wire [24:0] route_quant_src0_size =
      25'(route_length[8:0]) * 25'(route_quant_src0_bytes);
  wire [24:0] route_quant_src1_size =
      25'(route_length[8:0]) * 25'(route_quant_src1_bytes);
  wire [24:0] route_quant_dst_size =
      25'(route_length[8:0]) * 25'(route_quant_dst_bytes);
  wire [24:0] route_quant_src0_end =
      {5'd0, route_src0_base[19:0]} + route_quant_src0_size;
  wire [24:0] route_quant_src1_end =
      {5'd0, route_src1_base[19:0]} + route_quant_src1_size;
  wire [24:0] route_quant_dst_end =
      {5'd0, route_dst_base[19:0]} + route_quant_dst_size;
  wire [24:0] route_quant_qparams_end =
      {5'd0, route_qparams_base[19:0]} + 25'd64;
  wire dynamic_opcode = opcode_route_q == NPU_COMPLEX_DYNAMIC_A8;
  wire route_dynamic_source_int8 = route_numeric_cfg[1:0] == NPU_DTYPE_INT8;
  wire [12:0] route_dynamic_length = route_length[12:0];
  wire [12:0] route_dynamic_src_beats =
      route_dynamic_source_int8
          ? ({3'd0, route_dynamic_length[12:3]} +
             {12'd0, |route_dynamic_length[2:0]})
          : ({1'b0, route_dynamic_length[12:1]} +
             {12'd0, route_dynamic_length[0]});
  wire [9:0] route_dynamic_dst_beats =
      route_dynamic_length[12:3] +
      {9'd0, |route_dynamic_length[2:0]};
  wire [24:0] route_dynamic_src_end = {5'd0, route_src0_base[19:0]} +
      {9'd0, route_dynamic_src_beats, 3'b000};
  wire [24:0] route_dynamic_dst_end = {5'd0, route_dst_base[19:0]} +
      {12'd0, route_dynamic_dst_beats, 3'b000};
  wire rms_a8_function = route_function == 32'd25;
  wire [12:0] route_rms_src_beats =
      {2'd0, route_dynamic_length[12:2]} +
      {12'd0, |route_dynamic_length[1:0]};
  wire [24:0] route_rms_src0_end = {5'd0, route_src0_base[19:0]} +
      {9'd0, route_rms_src_beats, 3'b000};
  wire [24:0] route_rms_src1_end = {5'd0, route_src1_base[19:0]} +
      {9'd0, route_rms_src_beats, 3'b000};
  wire [24:0] route_rms_src0_data_end =
      {5'd0, route_src0_base[19:0]} + {11'd0, route_dynamic_length, 1'b0};
  wire [24:0] route_rms_src1_data_end =
      {5'd0, route_src1_base[19:0]} + {11'd0, route_dynamic_length, 1'b0};
  wire [24:0] route_rms_state_end = {5'd0, route_src2_base[19:0]} + 25'd64;
  wire [24:0] route_rms_qparams_end =
      {5'd0, route_aux0_base[19:0]} + 25'd64;
  wire [24:0] route_rms_dst_end = {5'd0, route_dst_base[19:0]} +
      {12'd0, route_dynamic_dst_beats, 3'b000};
  wire [24:0] route_rms_dst_data_end =
      {5'd0, route_dst_base[19:0]} + {12'd0, route_dynamic_length};

  // The online attention reduction uses a distinct state record: scores are
  // packed FP32 values, V is a row-major 64-lane FP32 matrix, and dst points
  // at the 320-byte running (max,sum,numerator[64]) record.  Keep this route
  // separate from the generic FP32 streams so the state span is checked
  // rather than inferred from the score row stride.
  wire online_opcode = opcode_route_q == NPU_COMPLEX_ONLINE_SOFTMAX_PV;
  wire online_int16 = route_src0_dtype == NPU_DTYPE_INT16 &&
      route_src1_dtype == NPU_DTYPE_INT16 &&
      route_dst_dtype == NPU_DTYPE_INT32;
  wire online_raw = route_src0_dtype == NPU_DTYPE_INT32 &&
      route_src1_dtype == NPU_DTYPE_INT32 &&
      route_dst_dtype == NPU_DTYPE_INT32 &&
      route_complex_meta[16:7] == 10'd0;
  // INT16 metadata [6:0] is valid_length-1.  For raw FP32, zero preserves
  // the legacy full-chunk encoding; a nonzero value is the tail's actual
  // valid element count.  This permits one reusable 128-entry command body
  // to serve a short final FP32 history chunk without a fallback operator.
  wire [7:0] route_online_valid_length = online_int16
      ? ({1'b0, route_complex_meta[6:0]} + 8'd1)
      : (route_complex_meta[6:0] == 7'd0
          ? route_length[7:0] : {1'b0, route_complex_meta[6:0]});
  wire [1:0] route_online_stats_mode = desc_route_q[16'h9f * 8 +: 2];
  wire [24:0] route_online_src0_span =
      online_int16
          ? ((({16'd0, route_length[8:0]} + 25'd7) >> 3) << 4)
          : ((({16'd0, route_length[8:0]} + 25'd1) >> 1) << 3);
  wire [24:0] route_online_src0_end =
      {5'd0, route_src0_base[19:0]} + route_online_src0_span;
  wire [24:0] route_online_src1_span =
      online_int16
          ? {9'd0, route_length[8:0], 7'd0}
          : {8'd0, route_length[8:0], 8'd0};
  wire [24:0] route_online_src1_end =
      {5'd0, route_src1_base[19:0]} + route_online_src1_span;
  wire [24:0] route_online_dst_end =
      {5'd0, route_dst_base[19:0]} + 25'd320;
  wire route_online_reserved_zero =
      desc_route_q[340 +: 44] == 0 &&
      desc_route_q[16'h60 * 8 +: 63*8] == 0 &&
      // 0x9f carries the online stats mode and 0xac..0xae carries the
      // compact INT16 format/valid-length/exponent metadata.  Check only
      // the truly reserved bytes around those live fields; the previous
      // 0xa0..0xcb span accidentally included 0xac and rejected every
      // compact ONLINE_SOFTMAX_PV descriptor at runtime.
      desc_route_q[16'ha0 * 8 +: 12*8] == 0 &&
      desc_route_q[16'haf * 8 +: 29*8] == 0;
  wire online_format = online_opcode &&
      (online_raw ||
       (online_int16 && route_numeric_cfg == 32'h0000_108f &&
        route_online_valid_length <= route_length[7:0])) &&
      route_function == 32'd23 &&
      route_rows == 32'd1 && route_length >= 32'd1 &&
      route_length <= 32'd128 && route_valid_length == route_length &&
      route_online_valid_length >= 8'd1 &&
      route_online_valid_length <= route_length[7:0] &&
      route_src0_stride == (online_int16
          ? (((route_length + 32'd7) >> 3) << 4)
          : (((route_length + 32'd1) >> 1) << 3)) &&
      route_src1_stride == (online_int16 ? 32'd128 : 32'd256) &&
      route_src2_stride == 0 &&
      route_dst_stride == 32'd4 && route_online_stats_mode <= 2'd2 &&
      route_online_reserved_zero;
  wire online_address =
      route_src0_base[63:20] == 0 && route_src1_base[63:20] == 0 &&
      route_dst_base[63:20] == 0 && route_src2_base == 0 &&
      route_aux0_base == 0 && route_src0_base[2:0] == 0 &&
      route_src1_base[7:0] == 0 && route_dst_base[5:0] == 0;

  wire fp32_opcode = opcode_route_q == NPU_COMPLEX_FP32_ADD;
  wire sum_opcode = opcode_route_q == NPU_COMPLEX_FP32_SUM;
  wire mixed_fma_opcode = opcode_route_q == NPU_COMPLEX_MIXED_FMA;
  wire i2f_opcode = opcode_route_q == NPU_COMPLEX_I2F;
  wire conversion_f2i = i2f_opcode && route_complex_meta[5];
  wire mixed_opcode = mixed_fma_opcode || i2f_opcode || fp32_opcode ||
      mac_fp16_mode;
  wire mixed_input_fixed = (mixed_fma_opcode && route_complex_meta[0]) ||
      (i2f_opcode && !conversion_f2i);
  wire mixed_output_fixed = (mixed_fma_opcode && route_complex_meta[1]) ||
      conversion_f2i;

  // Every accelerated floating-point descriptor reserves the same header
  // gaps and bytes 0x60..0xab.  Form that wide zero reduction once, then add
  // only the opcode-specific control bytes below.  Keeping the shared term
  // explicit prevents separate wide trees at each registered validator.
  wire route_reserved_common_zero =
      desc_route_q[340 +: 44] == 0 && desc_route_q[404 +: 44] == 0 &&
      desc_route_q[16'h60 * 8 +: 76*8] == 0;
  wire route_reserved_full_tail_zero =
      desc_route_q[16'hac * 8 +: 32*8] == 0;
  // Quantized ACT owns 0xa0..0xa7 for qparams_base.  Keep the surrounding
  // descriptor bytes reserved without folding that live field into the
  // generic floating-point tail check.
  wire route_reserved_qact_zero =
      desc_route_q[340 +: 44] == 0 && desc_route_q[404 +: 44] == 0 &&
      desc_route_q[16'h60 * 8 +: 64*8] == 0 &&
      desc_route_q[16'ha8 * 8 +: 36*8] == 0;
  wire route_reserved_sum_mac_tail_zero =
      desc_route_q[16'hac * 8 + 3 +: 5] == 0 &&
      desc_route_q[16'had * 8 +: 31*8] == 0;
  wire route_reserved_mixed_tail_zero =
      (i2f_opcode ? route_complex_meta[18:6] == 0 :
       route_complex_meta[18:12] == 0) &&
      desc_route_q[16'haf * 8 +: 29*8] == 0;

  wire route_common_desc =
      desc_route_q[7:0] == 8'h01 && desc_route_q[15:8] == 8'h04 &&
      desc_route_q[31:16] == 16'd256 && desc_route_q[63:32] == 0 &&
      route_rows >= 1 && route_rows <= 32 &&
      route_length >= 1 && route_length <= 256 &&
      route_valid_length == route_length;

  /*
   * Compiler-generated Qwen RoPE rows are 64-bit aligned and contain an
   * integral number of four-pair blocks.  Those commands use the beat stream;
   * short, unaligned, or otherwise unusual legal commands keep the compatible
   * element controller below.
   */
  wire stream_format = opcode_route_q == NPU_COMPLEX_ROPE &&
      route_numeric_cfg == 32'h0000_10cf && route_function == 32'd15 &&
      route_length >= 8 && route_length[2:0] == 0 &&
      route_src0_stride == {22'd0, route_length[8:0], 1'b0} &&
      route_src1_stride == {22'd0, route_length[8:0], 1'b0} &&
      route_dst_stride == {22'd0, route_length[8:0], 1'b0};
  wire stream_address =
      route_src0_base[63:20] == 0 && route_src1_base[63:20] == 0 &&
      route_dst_base[63:20] == 0 && route_src2_base == 0 &&
      route_src0_base[2:0] == 0 && route_src1_base[2:0] == 0 &&
      route_dst_base[2:0] == 0;
  // Function 26 tells the engine that an earlier function-3 tile using the
  // same QLT1 record has established the cached SiLU table.  Cache hits use
  // an eight-element beat pipeline; a miss falls back to the compatible
  // controller, which executes exactly the ordinary SiLU sequence.
  wire qact_stream_format = opcode_route_q == NPU_COMPLEX_ACT &&
      route_numeric_cfg == 32'h0001_9055 && route_function == 32'd26 &&
      route_rows == 32'd1 && route_length >= 8 &&
      route_length[2:0] == 0 &&
      route_src0_stride == {23'd0, route_length[8:0]} &&
      route_dst_stride == {23'd0, route_length[8:0]} &&
      route_src1_stride == 0 && route_src2_stride == 0;
  wire qact_stream_address =
      route_src0_base[63:20] == 0 && route_dst_base[63:20] == 0 &&
      route_qparams_base[63:20] == 0 && route_src1_base == 0 &&
      route_src2_base == 0 && route_src0_base[2:0] == 0 &&
      route_dst_base[2:0] == 0 && route_qparams_base[5:0] == 0;
  // The LM-head epilogue exposes sixteen packed INT8 columns in the first
  // sixteen bytes of each 64-byte Matrix C tile.  Eight-way compare reduction
  // consumes two L1 beats per tile and retains the first maximum across the
  // compiler's PARTIAL/FINAL vocabulary slices.
  wire argmax_stream_format = opcode_route_q == NPU_COMPLEX_ARGMAX &&
      route_numeric_cfg == 32'h0002_1095 && route_function == 32'd20 &&
      route_rows == 32'd1 && route_length >= 1 && route_length <= 256 &&
      route_valid_length == route_length &&
      route_src1_stride == 0 && route_src2_stride == 0 &&
      route_dst_stride == 32'd4 && route_slice_role <= 3'd2;
  wire argmax_stream_address =
      route_src0_base[63:20] == 0 && route_dst_base[63:20] == 0 &&
      route_src1_base == 0 && route_src2_base == 0 &&
      route_aux0_base == 0 && route_src0_base[5:0] == 0 &&
      route_dst_base[1:0] == 0;
  wire quant_stream_opcode =
      opcode_route_q == NPU_COMPLEX_ADD_RESCALE ||
      opcode_route_q == NPU_COMPLEX_MUL_RESCALE ||
      opcode_route_q == NPU_COMPLEX_REQUANTIZE;
  wire quant_stream_binary =
      opcode_route_q == NPU_COMPLEX_ADD_RESCALE ||
      opcode_route_q == NPU_COMPLEX_MUL_RESCALE;
  wire quant_stream_same_dtype =
      route_src0_dtype == route_src1_dtype &&
      route_src0_dtype == route_dst_dtype &&
      (route_dst_dtype == NPU_DTYPE_INT8 ||
       route_dst_dtype == NPU_DTYPE_INT16);
  wire quant_stream_requant_dtype =
      (route_src0_dtype == NPU_DTYPE_INT8 ||
       route_src0_dtype == NPU_DTYPE_INT16 ||
       route_src0_dtype == NPU_DTYPE_INT32) &&
      (route_dst_dtype == NPU_DTYPE_INT8 ||
       route_dst_dtype == NPU_DTYPE_INT16);
  wire quant_stream_format = quant_stream_opcode &&
      route_numeric_cfg[31:16] == 0 &&
      route_numeric_cfg[15:8] == 8'h90 &&
      route_function == (opcode_route_q == NPU_COMPLEX_ADD_RESCALE ? 32'd12 :
                         opcode_route_q == NPU_COMPLEX_MUL_RESCALE ? 32'd13 :
                                                                    32'd14) &&
      route_rows == 32'd1 && route_length >= 32'd16 &&
      (route_dst_dtype == NPU_DTYPE_INT8 ? route_length[2:0] == 0 :
                                           route_length[1:0] == 0) &&
      (quant_stream_binary ? quant_stream_same_dtype :
                             quant_stream_requant_dtype) &&
      route_src0_stride[31:25] == 0 &&
      route_src0_stride[24:0] == route_quant_src0_size &&
      route_src1_stride[31:25] == 0 &&
      route_src1_stride[24:0] ==
          (quant_stream_binary ? route_quant_src1_size : 25'd0) &&
      route_src2_stride == 0 &&
      route_dst_stride[31:25] == 0 &&
      route_dst_stride[24:0] == route_quant_dst_size;
  wire quant_stream_address =
      route_src0_base[63:20] == 0 && route_dst_base[63:20] == 0 &&
      route_qparams_base[63:20] == 0 &&
      (!quant_stream_binary || route_src1_base[63:20] == 0) &&
      (quant_stream_binary || route_src1_base == 0) &&
      route_src2_base == 0 && route_aux0_base == 0 &&
      route_src0_base[2:0] == 0 && route_dst_base[2:0] == 0 &&
      (!quant_stream_binary || route_src1_base[2:0] == 0) &&
      route_qparams_base[5:0] == 0;
  wire fp32_format =
      (route_numeric_cfg == 32'h0000_108a ||
       route_numeric_cfg == 32'h0000_10cf) && route_function == 32'd16 &&
      route_src0_stride == {12'd0, route_mixed_stride} &&
      route_src1_stride == {12'd0, route_mixed_stride} &&
      route_dst_stride == {12'd0, route_mixed_stride};
  wire fp32_address =
      route_src0_base[63:20] == 0 && route_src1_base[63:20] == 0 &&
      route_dst_base[63:20] == 0 && route_src2_base == 0 &&
      route_src0_base[2:0] == 0 && route_src1_base[2:0] == 0 &&
      route_dst_base[2:0] == 0;
  wire sum_format =
      (route_numeric_cfg == 32'h0000_1082 ||
       route_numeric_cfg == 32'h0000_10c3) && route_function == 32'd17 &&
      route_src0_stride == {12'd0, route_mixed_stride} &&
      route_src1_stride == 0 && route_dst_stride == 32'd8 &&
      route_slice_role <= 3'd2 &&
      (route_slice_role == 0 || route_rows == 1);
  wire sum_address =
      route_src0_base[63:20] == 0 && route_dst_base[63:20] == 0 &&
      route_src1_base == 0 && route_src2_base == 0 &&
      route_src0_base[2:0] == 0 && route_dst_base[2:0] == 0;
  wire mac_format =
      route_numeric_cfg == (mac_fp16_mode ? 32'h0000_10cf :
          (route_fp32_mac_row_scale ? 32'h0000_10aa : 32'h0000_108a)) &&
      route_function == 32'd18 &&
      (!mac_fp16_mode || (!reduce_mac_opcode && !route_fp32_mac_i32 &&
        !route_fp32_mac_row_scale && !route_fp32_mac_src1_feature)) &&
      (!reduce_mac_opcode ||
       (route_fp32_mac_i32 && !route_fp32_mac_row_scale &&
        !route_fp32_mac_src1_feature)) &&
      (!mul_scale_opcode ||
       (route_fp32_mac_i32 && route_fp32_mac_row_scale &&
        route_fp32_mac_src1_feature && !mac_fp16_mode)) &&
      route_src0_stride == {12'd0, route_mac_stride} &&
      route_src1_stride == (route_fp32_mac_src1_feature
          ? 32'd0 : {12'd0, route_mac_stride}) &&
      route_dst_stride == {12'd0, route_mac_stride} &&
      route_src2_stride == (route_fp32_mac_row_scale ? 32'd16 : 32'd0);
  wire mac_address =
      route_src0_base[63:20] == 0 && route_src1_base[63:20] == 0 &&
      route_dst_base[63:20] == 0 &&
      (route_fp32_mac_row_scale
          ? route_src2_base[63:20] == 0 : route_src2_base == 0) &&
      route_src0_base[2:0] == 0 && route_src1_base[2:0] == 0 &&
      route_dst_base[2:0] == 0 &&
      (!route_fp32_mac_row_scale || route_src2_base[3:0] == 0) &&
      route_dst_base != route_src0_base &&
      route_dst_base != route_src1_base;
  wire mixed_format =
      ((mixed_fma_opcode && (route_numeric_cfg == 32'h0000_108a ||
                             route_numeric_cfg == 32'h0000_10cf)) ||
       (i2f_opcode && (route_numeric_cfg == 32'h0000_1082 ||
                       route_numeric_cfg == 32'h0000_10c3))) &&
      ((mixed_fma_opcode && route_function == 32'd21) ||
       (i2f_opcode && route_function == 32'd22)) &&
      route_src0_stride == {12'd0, route_mixed_stride} &&
      route_src1_stride == (i2f_opcode ? 32'd0 : {12'd0, route_mixed_stride}) &&
      route_dst_stride == {12'd0, route_mixed_stride};
  wire mixed_address = route_src2_base == 0 &&
      route_src0_base[63:20] == 0 &&
      (i2f_opcode ? route_src1_base == 0 : route_src1_base[63:20] == 0) &&
      route_dst_base[63:20] == 0 &&
      route_src0_base[2:0] == 0 &&
      (i2f_opcode || route_src1_base[2:0] == 0) &&
      route_dst_base[2:0] == 0 &&
      (i2f_opcode || (route_dst_base != route_src0_base &&
       route_dst_base != route_src1_base));
  wire plain_dynamic_format = dynamic_opcode && !rms_a8_function &&
      desc_route_q[7:0] == 8'h01 && desc_route_q[15:8] == 8'h04 &&
      desc_route_q[31:16] == 16'd256 && desc_route_q[63:32] == 0 &&
      (route_numeric_cfg == 32'h0001_1046 ||
       route_numeric_cfg == 32'h0001_1045) && route_function == 32'd24 &&
      route_rows == 32'd1 && route_length >= 1 && route_length <= 4864 &&
      route_valid_length == route_length &&
      route_src0_stride == {16'd0, route_dynamic_src_beats, 3'b000} &&
      route_src1_stride == 32'd64 && route_src2_stride == 0 &&
      route_dst_stride == {19'd0, route_dynamic_dst_beats, 3'b000};
  wire plain_dynamic_address = route_src0_base[63:20] == 0 &&
      route_src1_base[63:20] == 0 && route_src2_base == 0 &&
      route_dst_base[63:20] == 0 && route_src0_base[2:0] == 0 &&
      route_src1_base[5:0] == 0 && route_dst_base[2:0] == 0 &&
      route_dynamic_src_end <= 25'h10_0000 &&
      ({5'd0, route_src1_base[19:0]} + 25'd64) <= 25'h10_0000 &&
      route_dynamic_dst_end <= 25'h10_0000 &&
      (route_dynamic_dst_end <= {5'd0, route_src0_base[19:0]} ||
       route_dynamic_src_end <= {5'd0, route_dst_base[19:0]}) &&
      (route_dynamic_dst_end <= {5'd0, route_src1_base[19:0]} ||
       ({5'd0, route_src1_base[19:0]} + 25'd64) <=
        {5'd0, route_dst_base[19:0]});
  wire rms_a8_format = dynamic_opcode && rms_a8_function &&
      desc_route_q[7:0] == 8'h01 && desc_route_q[15:8] == 8'h04 &&
      desc_route_q[31:16] == 16'd256 && desc_route_q[63:32] == 0 &&
      route_numeric_cfg == 32'h0001_105f &&
      route_rows == 32'd1 && route_length >= 1 && route_length <= 4864 &&
      route_valid_length == route_length &&
      route_src0_stride == {16'd0, route_rms_src_beats, 3'b000} &&
      route_src1_stride == {16'd0, route_rms_src_beats, 3'b000} &&
      route_src2_stride == 32'd64 &&
      route_dst_stride == {19'd0, route_dynamic_dst_beats, 3'b000};
  wire rms_a8_address =
      route_src0_base[63:20] == 0 && route_src1_base[63:20] == 0 &&
      route_src2_base[63:20] == 0 && route_aux0_base[63:20] == 0 &&
      route_dst_base[63:20] == 0 &&
      route_src0_base[2:0] == 0 && route_src1_base[2:0] == 0 &&
      route_src2_base[5:0] == 0 && route_aux0_base[5:0] == 0 &&
      route_dst_base[2:0] == 0 &&
      route_rms_src0_end <= 25'h10_0000 &&
      route_rms_src1_end <= 25'h10_0000 &&
      route_rms_state_end <= 25'h10_0000 &&
      route_rms_qparams_end <= 25'h10_0000 &&
      route_rms_dst_end <= 25'h10_0000 &&
      (route_rms_src0_data_end <= {5'd0, route_src1_base[19:0]} ||
       route_rms_src1_data_end <= {5'd0, route_src0_base[19:0]}) &&
      (route_rms_src0_data_end <= {5'd0, route_src2_base[19:0]} ||
       route_rms_state_end <= {5'd0, route_src0_base[19:0]}) &&
      (route_rms_src0_data_end <= {5'd0, route_aux0_base[19:0]} ||
       route_rms_qparams_end <= {5'd0, route_src0_base[19:0]}) &&
      (route_rms_src1_data_end <= {5'd0, route_src2_base[19:0]} ||
       route_rms_state_end <= {5'd0, route_src1_base[19:0]}) &&
      (route_rms_src1_data_end <= {5'd0, route_aux0_base[19:0]} ||
       route_rms_qparams_end <= {5'd0, route_src1_base[19:0]}) &&
      (route_rms_state_end <= {5'd0, route_aux0_base[19:0]} ||
       route_rms_qparams_end <= {5'd0, route_src2_base[19:0]}) &&
      (route_rms_dst_data_end <= {5'd0, route_src0_base[19:0]} ||
       route_rms_src0_data_end <= {5'd0, route_dst_base[19:0]}) &&
      (route_rms_dst_data_end <= {5'd0, route_src1_base[19:0]} ||
       route_rms_src1_data_end <= {5'd0, route_dst_base[19:0]}) &&
      (route_rms_dst_data_end <= {5'd0, route_src2_base[19:0]} ||
       route_rms_state_end <= {5'd0, route_dst_base[19:0]}) &&
      (route_rms_dst_data_end <= {5'd0, route_aux0_base[19:0]} ||
       route_rms_qparams_end <= {5'd0, route_dst_base[19:0]});
  wire dynamic_format = rms_a8_function ? rms_a8_format : plain_dynamic_format;
  wire dynamic_address = rms_a8_function ? rms_a8_address : plain_dynamic_address;
  wire routed_rope_stream_eligible = route_common_desc_q && stream_format_q &&
      stream_address_q && route_src2_stride_zero_q &&
      route_reserved_common_q && route_reserved_full_tail_q &&
      route_src0_end_q <= 25'h10_0000 &&
      route_src1_end_q <= 25'h10_0000 && route_dst_end_q <= 25'h10_0000 &&
      route_dst_src0_safe && route_dst_src1_safe;
  wire routed_qact_stream_eligible = route_common_desc_q &&
      qact_stream_format_q && qact_stream_address_q &&
      route_reserved_qact_q &&
      route_src0_end_q <= 25'h10_0000 && route_dst_end_q <= 25'h10_0000 &&
      route_dst_src0_safe && qact_lut_cache_valid &&
      qact_lut_cache_params_addr == route_qparams_base[19:0];
  wire routed_argmax_stream_eligible = route_common_desc_q &&
      argmax_stream_format_q && argmax_stream_address_q &&
      route_reserved_common_q && route_reserved_sum_mac_tail_q &&
      route_argmax_src_end_q <= 25'h10_0000 &&
      route_argmax_dst_end_q <= 25'h10_0000 &&
      (route_argmax_dst_end_q <= {5'd0, route_src0_base[19:0]} ||
       route_argmax_src_end_q <= {5'd0, route_dst_base[19:0]});
  wire routed_quant_stream_eligible = route_common_desc_q &&
      quant_stream_format_q && quant_stream_address_q &&
      route_reserved_qact_q &&
      route_quant_src0_end <= 25'h10_0000 &&
      (!quant_stream_binary || route_quant_src1_end <= 25'h10_0000) &&
      route_quant_dst_end <= 25'h10_0000 &&
      route_quant_qparams_end <= 25'h10_0000 &&
      (route_quant_dst_end <= {5'd0, route_src0_base[19:0]} ||
       route_quant_src0_end <= {5'd0, route_dst_base[19:0]} ||
       (!quant_stream_binary && route_dst_base == route_src0_base &&
        route_quant_dst_size == route_quant_src0_size)) &&
      (!quant_stream_binary ||
       route_quant_dst_end <= {5'd0, route_src1_base[19:0]} ||
       route_quant_src1_end <= {5'd0, route_dst_base[19:0]});
  wire routed_stream_eligible = routed_rope_stream_eligible ||
                                routed_qact_stream_eligible ||
                                routed_argmax_stream_eligible ||
                                routed_quant_stream_eligible;
  wire routed_fp32_desc_valid = route_common_desc_q && fp32_format_q &&
      fp32_address_q && route_src2_stride_zero_q &&
      route_reserved_common_q && route_reserved_full_tail_q &&
      route_src0_end_q <= 25'h10_0000 &&
      route_src1_end_q <= 25'h10_0000 && route_dst_end_q <= 25'h10_0000 &&
      route_dst_src0_safe &&
      (route_dst_src1_safe || route_dst_base == route_src1_base);
  wire routed_sum_desc_valid = route_common_desc_q && sum_format_q &&
      sum_address_q && route_src2_stride_zero_q &&
      route_reserved_common_q && route_reserved_sum_mac_tail_q &&
      route_src0_end_q <= 25'h10_0000 &&
      route_sum_dst_end_q <= 25'h10_0000 &&
      (route_sum_dst_end_q <= {5'd0, route_src0_base[19:0]} ||
       route_src0_end_q <= {5'd0, route_dst_base[19:0]});
  wire routed_mac_desc_valid = route_common_desc_q && mac_format_q &&
      mac_address_q && route_reserved_common_q &&
      route_reserved_sum_mac_tail_q &&
      route_src0_end_q <= 25'h10_0000 &&
      route_src1_end_q <= 25'h10_0000 &&
      route_mac_dst_end_q <= 25'h10_0000 &&
      (!route_fp32_mac_row_scale || route_src2_end_q <= 25'h10_0000) &&
      route_mac_dst_src0_safe && route_mac_dst_src1_safe;
  wire routed_mixed_desc_valid = route_common_desc_q && mixed_format_q &&
      mixed_address_q && route_src2_stride_zero_q &&
      route_reserved_common_q && route_reserved_mixed_tail_q &&
      route_src0_end_q <= 25'h10_0000 &&
      (i2f_opcode || route_src1_end_q <= 25'h10_0000) &&
      route_dst_end_q <= 25'h10_0000 &&
      (i2f_opcode || (route_dst_src0_safe && route_dst_src1_safe));
  wire routed_dynamic_desc_valid = dynamic_format_q && dynamic_address_q &&
      route_reserved_common_q && route_reserved_full_tail_q;
  wire routed_online_desc_valid = online_format_q && online_address_q &&
      route_online_src0_end_q <= 25'h10_0000 &&
      route_online_src1_end_q <= 25'h10_0000 &&
      route_online_dst_end_q <= 25'h10_0000 &&
      (route_online_src0_end_q <= {5'd0, route_src1_base[19:0]} ||
       route_online_src1_end_q <= {5'd0, route_src0_base[19:0]}) &&
      (route_online_src0_end_q <= {5'd0, route_dst_base[19:0]} ||
       route_online_dst_end_q <= {5'd0, route_src0_base[19:0]}) &&
      (route_online_src1_end_q <= {5'd0, route_dst_base[19:0]} ||
       route_online_dst_end_q <= {5'd0, route_src1_base[19:0]});

  wire selected_done_valid = dynamic_selected_q
      ? (dynamic_rms_q ? rms_done_valid : dynamic_done_valid) :
      online_selected_q ? online_done_valid :
      mixed_selected_q ? mixed_done_valid :
      mac_selected_q ? mac_done_valid :
      sum_selected_q ? (sum_fp16_q ? hsum_done_valid : sum_done_valid) :
      fp32_selected_q ? fp32_done_valid :
      stream_selected_q ? stream_done_valid : slow_done_valid;
  wire selected_done_ready = selected_done_valid && done_ready_i;
  wire slow_task_valid = launch_q && !stream_selected_q &&
      !fp32_selected_q && !sum_selected_q && !mac_selected_q &&
      !mixed_selected_q && !dynamic_selected_q && !online_selected_q;
  wire slow_profile_unsupported = !ENABLE_LEGACY_SLOW_CONTROLLER &&
      (!ENABLE_QWEN_NORM_ONLY_CONTROLLER ||
       opcode_route_q != NPU_COMPLEX_NORM);
  wire controller_task_valid = slow_task_valid &&
      !slow_profile_unsupported;
  assign slow_task_ready = slow_profile_unsupported
      ? 1'b1 : controller_task_ready;
  assign slow_done_valid = slow_profile_unsupported
      ? slow_task_valid : controller_done_valid;
  assign slow_done_status = slow_profile_unsupported
      ? NPU_STATUS_ILLEGAL_OPCODE : controller_done_status;
  assign slow_done_fault_addr = slow_profile_unsupported
      ? 48'd0 : controller_done_fault_addr;
  assign slow_done_progress = slow_profile_unsupported
      ? 64'd0 : controller_done_progress;
  assign slow_l1_req_valid = controller_l1_req_valid;
  assign slow_l1_req_write = controller_l1_req_write;
  assign slow_l1_req_addr = controller_l1_req_addr;
  assign slow_l1_req_wdata = controller_l1_req_wdata;
  assign slow_l1_req_wstrb = controller_l1_req_wstrb;
  assign slow_l1_rsp_ready = controller_l1_rsp_ready;
  wire stream_task_valid = launch_q && stream_selected_q;
  wire fp32_task_valid = launch_q && fp32_selected_q;
  wire sum_task_valid = launch_q && sum_selected_q && !sum_fp16_q;
  wire hsum_task_valid = launch_q && sum_selected_q && sum_fp16_q;
  wire mac_task_valid = launch_q && mac_selected_q;
  wire mixed_task_valid = launch_q && mixed_selected_q;
  wire dynamic_task_valid = launch_q && dynamic_selected_q && !dynamic_rms_q;
  wire rms_task_valid = launch_q && dynamic_selected_q && dynamic_rms_q;
  wire online_task_valid = launch_q && online_selected_q;
  wire slow_task_start = slow_task_valid && slow_task_ready;
  assign stream_task_ready = stream_argmax_q ? argmax_stream_task_ready :
      stream_qact_q ? qact_stream_task_ready :
      stream_quant_q ? quant_stream_task_ready : rope_stream_task_ready;
  assign stream_done_valid = stream_argmax_q ? argmax_stream_done_valid :
      stream_qact_q ? qact_stream_done_valid :
      stream_quant_q ? quant_stream_done_valid : rope_stream_done_valid;
  assign stream_done_status = stream_argmax_q ? argmax_stream_done_status :
      stream_qact_q ? qact_stream_done_status :
      stream_quant_q ? quant_stream_done_status : rope_stream_done_status;
  assign stream_done_fault_addr = stream_argmax_q
      ? argmax_stream_done_fault_addr :
      stream_qact_q ? qact_stream_done_fault_addr :
      stream_quant_q ? quant_stream_done_fault_addr :
                       rope_stream_done_fault_addr;
  assign stream_done_progress = stream_argmax_q
      ? argmax_stream_done_progress :
      stream_qact_q ? qact_stream_done_progress :
      stream_quant_q ? quant_stream_done_progress : rope_stream_done_progress;
  wire launch_ready = dynamic_selected_q
      ? (dynamic_rms_q ? rms_task_ready : dynamic_task_ready) :
      online_selected_q ? online_task_ready :
      mixed_selected_q ? mixed_task_ready :
      mac_selected_q ? mac_task_ready :
      sum_selected_q ? (sum_fp16_q ? hsum_task_ready : sum_task_ready) :
      fp32_selected_q ? fp32_task_ready :
      stream_selected_q ? stream_task_ready : slow_task_ready;

  assign task_ready_o = !task_active_q;
  assign done_valid_o = task_active_q && selected_done_valid;
  assign done_status_o = dynamic_selected_q
      ? (dynamic_rms_q ? rms_done_status : dynamic_done_status) :
      online_selected_q ? online_done_status :
      mixed_selected_q ? mixed_done_status :
      mac_selected_q ? mac_done_status :
      sum_selected_q ? (sum_fp16_q ? hsum_done_status : sum_done_status) :
      fp32_selected_q ? fp32_done_status :
      stream_selected_q ? stream_done_status : slow_done_status;
  assign done_fault_addr_o = dynamic_selected_q
      ? (dynamic_rms_q ? rms_done_fault_addr : dynamic_done_fault_addr) :
      online_selected_q ? online_done_fault_addr :
      mixed_selected_q ? mixed_done_fault_addr :
      mac_selected_q ? mac_done_fault_addr :
      sum_selected_q ? (sum_fp16_q ? hsum_done_fault_addr :
                                      sum_done_fault_addr) :
      fp32_selected_q ? fp32_done_fault_addr :
      stream_selected_q ? stream_done_fault_addr : slow_done_fault_addr;
  assign done_progress_o = dynamic_selected_q
      ? (dynamic_rms_q ? rms_done_progress : dynamic_done_progress) :
      online_selected_q ? online_done_progress :
      mixed_selected_q ? mixed_done_progress :
      mac_selected_q ? mac_done_progress :
      sum_selected_q ? (sum_fp16_q ? hsum_done_progress :
                                      sum_done_progress) :
      fp32_selected_q ? fp32_done_progress :
      stream_selected_q ? stream_done_progress : slow_done_progress;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      task_active_q <= 1'b0;
      stream_selected_q <= 1'b0;
      stream_qact_q <= 1'b0;
      stream_argmax_q <= 1'b0;
      stream_quant_q <= 1'b0;
      fp32_selected_q <= 1'b0;
      sum_selected_q <= 1'b0;
      sum_fp16_q <= 1'b0;
      mac_selected_q <= 1'b0;
      mixed_selected_q <= 1'b0;
      dynamic_selected_q <= 1'b0;
      online_selected_q <= 1'b0;
      dynamic_rms_q <= 1'b0;
      mixed_fp16_q <= 1'b0;
      mixed_add_q <= 1'b0;
      mixed_convert_only_q <= 1'b0;
      mixed_f2i_only_q <= 1'b0;
      mixed_input_fixed_q <= 1'b0;
      mixed_output_fixed_q <= 1'b0;
      mixed_input_fraction_bits_q <= 5'd0;
      mixed_output_fraction_bits_q <= 5'd0;
      route_pending_q <= 1'b0;
      validate_pending_q <= 1'b0;
      launch_q <= 1'b0;
      opcode_route_q <= 8'd0;
      launch_quant_opcode_q <= 8'd0;
      desc_route_q <= '0;
      launch_desc_valid_q <= 1'b0;
      launch_mac_i32_q <= 1'b0;
      launch_mac_row_scale_q <= 1'b0;
      launch_mac_dst_zero_q <= 1'b0;
      launch_reduce_mac_q <= 1'b0;
      launch_slice_role_q <= 3'd0;
      launch_src0_base_q <= 20'd0;
      launch_src1_base_q <= 20'd0;
      launch_src2_base_q <= 20'd0;
      launch_dst_base_q <= 20'd0;
      launch_qparams_base_q <= 20'd0;
      launch_quant_qparams_base_q <= 20'd0;
      launch_src0_dtype_q <= NPU_DTYPE_INT8;
      launch_src1_dtype_q <= NPU_DTYPE_INT8;
      launch_dst_dtype_q <= NPU_DTYPE_INT8;
      launch_row_stride_q <= 20'd0;
      launch_src1_stride_q <= 20'd0;
      launch_length_q <= 9'd0;
      launch_online_stats_mode_q <= 2'd0;
      launch_online_int16_q <= 1'b0;
      launch_online_valid_length_q <= 8'd0;
      launch_online_score_exp_q <= 4'd0;
      launch_online_value_exp_q <= 6'd0;
      launch_dynamic_length_q <= 13'd0;
      launch_dynamic_source_int8_q <= 1'b0;
      launch_rows_q <= 6'd0;
      route_src0_end_q <= 25'd0;
      route_src1_end_q <= 25'd0;
      route_dst_end_q <= 25'd0;
      route_mac_dst_end_q <= 25'd0;
      route_src2_end_q <= 25'd0;
      route_sum_dst_end_q <= 25'd0;
      route_argmax_src_end_q <= 25'd0;
      route_argmax_dst_end_q <= 25'd0;
      route_online_src0_end_q <= 25'd0;
      route_online_src1_end_q <= 25'd0;
      route_online_dst_end_q <= 25'd0;
    end else begin
      if (task_valid_i && task_ready_o) begin
        task_active_q <= 1'b1;
        route_pending_q <= 1'b1;
        opcode_route_q <= opcode_i;
        desc_route_q <= desc_i;
      end else begin
        route_pending_q <= 1'b0;
      end

      if (route_pending_q) begin
        validate_pending_q <= 1'b1;
        route_common_desc_q <= route_common_desc;
        stream_format_q <= stream_format;
        stream_address_q <= stream_address;
        qact_stream_format_q <= qact_stream_format;
        qact_stream_address_q <= qact_stream_address;
        argmax_stream_format_q <= argmax_stream_format;
        argmax_stream_address_q <= argmax_stream_address;
        quant_stream_format_q <= quant_stream_format;
        quant_stream_address_q <= quant_stream_address;
        fp32_format_q <= fp32_format;
        fp32_address_q <= fp32_address;
        sum_format_q <= sum_format;
        sum_address_q <= sum_address;
        mac_format_q <= mac_format;
        mac_address_q <= mac_address;
        mixed_format_q <= mixed_format;
        mixed_address_q <= mixed_address;
        dynamic_format_q <= dynamic_format;
        dynamic_address_q <= dynamic_address;
        online_format_q <= online_format;
        online_address_q <= online_address;
        route_reserved_common_q <= route_reserved_common_zero;
        route_reserved_full_tail_q <= route_reserved_full_tail_zero;
        route_reserved_qact_q <= route_reserved_qact_zero;
        route_reserved_sum_mac_tail_q <= route_reserved_sum_mac_tail_zero;
        route_reserved_mixed_tail_q <= route_reserved_mixed_tail_zero;
        route_src2_stride_zero_q <= route_src2_stride == 0;
        route_src0_end_q <= route_src0_end;
        route_src1_end_q <= route_src1_end;
        route_dst_end_q <= route_dst_end;
        route_mac_dst_end_q <= route_mac_dst_end;
        route_src2_end_q <= route_src2_end;
        route_sum_dst_end_q <= route_sum_dst_end;
        route_argmax_src_end_q <= route_argmax_src_end;
        route_argmax_dst_end_q <= route_argmax_dst_end;
        route_online_src0_end_q <= route_online_src0_end;
        route_online_src1_end_q <= route_online_src1_end;
        route_online_dst_end_q <= route_online_dst_end;
      end else begin
        validate_pending_q <= 1'b0;
      end

      if (validate_pending_q) begin
        launch_q <= 1'b1;
        stream_selected_q <= routed_stream_eligible;
        stream_qact_q <= routed_qact_stream_eligible;
        stream_argmax_q <= routed_argmax_stream_eligible;
        stream_quant_q <= routed_quant_stream_eligible;
        online_selected_q <= routed_online_desc_valid;
        fp32_selected_q <= 1'b0;
        sum_selected_q <= ENABLE_GENERIC_SUM_STREAMS && sum_opcode;
        sum_fp16_q <= ENABLE_GENERIC_SUM_STREAMS && sum_opcode &&
                      route_mixed_fp16;
        mac_selected_q <= mac_opcode && !mac_fp16_mode;
        mixed_selected_q <= ENABLE_MIXED_FMA_STREAM && mixed_opcode &&
            (ENABLE_FP16_MIXED_PIPELINE || !route_mixed_fp16);
        dynamic_selected_q <= dynamic_opcode;
        dynamic_rms_q <= dynamic_opcode && rms_a8_function;
        mixed_fp16_q <= route_mixed_fp16;
        mixed_add_q <= fp32_opcode;
        mixed_convert_only_q <= i2f_opcode && !conversion_f2i;
        mixed_f2i_only_q <= conversion_f2i;
        mixed_input_fixed_q <= mixed_input_fixed;
        mixed_output_fixed_q <= mixed_output_fixed;
        mixed_input_fraction_bits_q <= i2f_opcode
            ? route_complex_meta[4:0] : route_complex_meta[6:2];
        mixed_output_fraction_bits_q <= conversion_f2i
            ? route_complex_meta[4:0] : route_complex_meta[11:7];
        launch_desc_valid_q <=
            (routed_qact_stream_eligible ||
             routed_argmax_stream_eligible ||
             routed_quant_stream_eligible ||
             routed_online_desc_valid) ? 1'b1 :
            dynamic_opcode ? routed_dynamic_desc_valid :
            (mixed_fma_opcode || i2f_opcode)
            ? routed_mixed_desc_valid :
            fp32_opcode ? routed_fp32_desc_valid :
            mac_opcode ? routed_mac_desc_valid :
            sum_opcode ? routed_sum_desc_valid : routed_fp32_desc_valid;
        if (!ENABLE_FP16_MIXED_PIPELINE && route_mixed_fp16 &&
            (mixed_opcode || mac_opcode || sum_opcode))
          launch_desc_valid_q <= 1'b0;
        launch_mac_i32_q <= route_fp32_mac_i32;
        launch_mac_row_scale_q <= route_fp32_mac_row_scale;
        launch_mac_dst_zero_q <= mul_scale_opcode;
        launch_reduce_mac_q <= reduce_mac_opcode;
        launch_slice_role_q <= route_slice_role;
        launch_src0_base_q <= route_src0_base[19:0];
        launch_src1_base_q <= route_src1_base[19:0];
        launch_src2_base_q <= route_src2_base[19:0];
        launch_dst_base_q <= route_dst_base[19:0];
        launch_qparams_base_q <= route_aux0_base[19:0];
        launch_quant_qparams_base_q <= route_qparams_base[19:0];
        launch_quant_opcode_q <= opcode_route_q;
        launch_online_stats_mode_q <= route_online_stats_mode;
        launch_online_int16_q <= online_int16;
        launch_online_valid_length_q <= route_online_valid_length;
        launch_online_score_exp_q <= route_complex_meta[10:7];
        launch_online_value_exp_q <= route_complex_meta[16:11];
        launch_src0_dtype_q <= route_src0_dtype;
        launch_src1_dtype_q <= route_src1_dtype;
        launch_dst_dtype_q <= route_dst_dtype;
        launch_row_stride_q <= mixed_opcode ? route_mixed_stride :
            mac_opcode ? route_mac_stride :
            sum_opcode ? route_mixed_stride :
            fp32_opcode ? route_fp32_stride :
            route_src0_stride[19:0];
        launch_src1_stride_q <= route_src1_stride[19:0];
        launch_length_q <= route_length[8:0];
        launch_dynamic_length_q <= route_dynamic_length;
        launch_dynamic_source_int8_q <= route_dynamic_source_int8;
        launch_rows_q <= route_rows[5:0];
      end else if (launch_q && launch_ready) begin
        launch_q <= 1'b0;
      end else if (task_active_q && selected_done_ready) begin
        task_active_q <= 1'b0;
        launch_q <= 1'b0;
        stream_selected_q <= 1'b0;
        stream_qact_q <= 1'b0;
        stream_argmax_q <= 1'b0;
        stream_quant_q <= 1'b0;
        fp32_selected_q <= 1'b0;
        sum_selected_q <= 1'b0;
        sum_fp16_q <= 1'b0;
        mac_selected_q <= 1'b0;
        mixed_selected_q <= 1'b0;
        dynamic_selected_q <= 1'b0;
        online_selected_q <= 1'b0;
        dynamic_rms_q <= 1'b0;
        mixed_fp16_q <= 1'b0;
        mixed_add_q <= 1'b0;
        mixed_convert_only_q <= 1'b0;
        mixed_f2i_only_q <= 1'b0;
        mixed_input_fixed_q <= 1'b0;
        mixed_output_fixed_q <= 1'b0;
      end
    end
  end

  // A write becomes externally visible only after entering the registered L1
  // request boundary.  Advertise that retained FIFO head as the hazard intent;
  // a source-side request waiting to enter the FIFO cannot yet modify L1.
  assign l1_write_req_valid_o = mixed_selected_q && mixed_l1_write_req_valid;
  assign l1_write_req_addr_o = mixed_l1_write_req_addr;
  assign l1_write_req_wdata_o = mixed_l1_write_req_wdata;
  assign l1_write_req_wstrb_o = mixed_l1_write_req_wstrb;
  assign l1_write_rsp_ready_o = mixed_selected_q && mixed_l1_write_rsp_ready;
  assign write_intent_o = l1_write_req_valid_o ||
      (l1_req_valid_o && l1_req_write_o);
  assign write_intent_addr_o = l1_write_req_valid_o
      ? l1_write_req_addr_o : l1_req_addr_o;

  // RoPE, cached activation, tiled-C ARGMAX and packed integer post-ops
  // share one stream slot.
  // Selection is fixed for a task; only valid/ready dataflow controls beats.
  assign stream_l1_req_valid = stream_argmax_q
      ? argmax_stream_l1_req_valid :
      stream_qact_q ? qact_stream_l1_req_valid :
      stream_quant_q ? quant_stream_l1_req_valid : rope_stream_l1_req_valid;
  assign stream_l1_req_write = stream_argmax_q
      ? argmax_stream_l1_req_write :
      stream_qact_q ? qact_stream_l1_req_write :
      stream_quant_q ? quant_stream_l1_req_write : rope_stream_l1_req_write;
  assign stream_l1_req_addr = stream_argmax_q
      ? argmax_stream_l1_req_addr :
      stream_qact_q ? qact_stream_l1_req_addr :
      stream_quant_q ? quant_stream_l1_req_addr : rope_stream_l1_req_addr;
  assign stream_l1_req_wdata = stream_argmax_q
      ? argmax_stream_l1_req_wdata :
      stream_qact_q ? qact_stream_l1_req_wdata :
      stream_quant_q ? quant_stream_l1_req_wdata : rope_stream_l1_req_wdata;
  assign stream_l1_req_wstrb = stream_argmax_q
      ? argmax_stream_l1_req_wstrb :
      stream_qact_q ? qact_stream_l1_req_wstrb :
      stream_quant_q ? quant_stream_l1_req_wstrb : rope_stream_l1_req_wstrb;
  assign argmax_stream_l1_req_ready = stream_argmax_q && stream_l1_req_ready;
  assign qact_stream_l1_req_ready = !stream_argmax_q && stream_qact_q &&
      stream_l1_req_ready;
  assign quant_stream_l1_req_ready = !stream_argmax_q && !stream_qact_q &&
      stream_quant_q && stream_l1_req_ready;
  assign rope_stream_l1_req_ready = !stream_argmax_q && !stream_qact_q &&
      !stream_quant_q && stream_l1_req_ready;
  assign argmax_stream_l1_rsp_valid = stream_argmax_q && stream_l1_rsp_valid;
  assign qact_stream_l1_rsp_valid = !stream_argmax_q && stream_qact_q &&
      stream_l1_rsp_valid;
  assign quant_stream_l1_rsp_valid = !stream_argmax_q && !stream_qact_q &&
      stream_quant_q && stream_l1_rsp_valid;
  assign rope_stream_l1_rsp_valid = !stream_argmax_q && !stream_qact_q &&
      !stream_quant_q && stream_l1_rsp_valid;
  assign stream_l1_rsp_ready = stream_argmax_q
      ? argmax_stream_l1_rsp_ready :
      stream_qact_q ? qact_stream_l1_rsp_ready :
      stream_quant_q ? quant_stream_l1_rsp_ready : rope_stream_l1_rsp_ready;

  assign l1_req_mux_valid = dynamic_selected_q
      ? (dynamic_rms_q ? rms_l1_req_valid : dynamic_l1_req_valid) :
      online_selected_q ? online_l1_req_valid :
      mixed_selected_q ? mixed_l1_req_valid :
      mac_selected_q ? mac_l1_req_valid :
      sum_selected_q ? (sum_fp16_q ? hsum_l1_req_valid : sum_l1_req_valid) :
      fp32_selected_q ? fp32_l1_req_valid :
      stream_selected_q ? stream_l1_req_valid : slow_l1_req_valid;
  assign l1_req_mux_write = dynamic_selected_q
      ? (dynamic_rms_q ? rms_l1_req_write : dynamic_l1_req_write) :
      online_selected_q ? online_l1_req_write :
      mixed_selected_q ? mixed_l1_req_write :
      mac_selected_q ? mac_l1_req_write :
      sum_selected_q ? (sum_fp16_q ? hsum_l1_req_write : sum_l1_req_write) :
      fp32_selected_q ? fp32_l1_req_write :
      stream_selected_q ? stream_l1_req_write : slow_l1_req_write;
  assign l1_req_mux_addr = dynamic_selected_q
      ? (dynamic_rms_q ? rms_l1_req_addr : dynamic_l1_req_addr) :
      online_selected_q ? online_l1_req_addr :
      mixed_selected_q ? mixed_l1_req_addr :
      mac_selected_q ? mac_l1_req_addr :
      sum_selected_q ? (sum_fp16_q ? hsum_l1_req_addr : sum_l1_req_addr) :
      fp32_selected_q ? fp32_l1_req_addr :
      stream_selected_q ? stream_l1_req_addr : slow_l1_req_addr;
  assign l1_req_mux_wdata = dynamic_selected_q
      ? (dynamic_rms_q ? rms_l1_req_wdata : dynamic_l1_req_wdata) :
      online_selected_q ? online_l1_req_wdata :
      mixed_selected_q ? mixed_l1_req_wdata :
      mac_selected_q ? mac_l1_req_wdata :
      sum_selected_q ? (sum_fp16_q ? hsum_l1_req_wdata : sum_l1_req_wdata) :
      fp32_selected_q ? fp32_l1_req_wdata :
      stream_selected_q ? stream_l1_req_wdata : slow_l1_req_wdata;
  assign l1_req_mux_wstrb = dynamic_selected_q
      ? (dynamic_rms_q ? rms_l1_req_wstrb : dynamic_l1_req_wstrb) :
      online_selected_q ? online_l1_req_wstrb :
      mixed_selected_q ? mixed_l1_req_wstrb :
      mac_selected_q ? mac_l1_req_wstrb :
      sum_selected_q ? (sum_fp16_q ? hsum_l1_req_wstrb : sum_l1_req_wstrb) :
      fp32_selected_q ? fp32_l1_req_wstrb :
      stream_selected_q ? stream_l1_req_wstrb : slow_l1_req_wstrb;
  assign slow_l1_req_ready = !stream_selected_q && !fp32_selected_q &&
      !sum_selected_q && !mac_selected_q && !mixed_selected_q &&
      !dynamic_selected_q && !online_selected_q && l1_req_mux_ready;
  assign stream_l1_req_ready = stream_selected_q && !sum_selected_q &&
      !mac_selected_q && !mixed_selected_q &&
      !dynamic_selected_q && l1_req_mux_ready;
  assign fp32_l1_req_ready = fp32_selected_q && !sum_selected_q &&
      !mac_selected_q && !mixed_selected_q &&
      !dynamic_selected_q && l1_req_mux_ready;
  assign sum_l1_req_ready = sum_selected_q && !sum_fp16_q && !mac_selected_q &&
      !mixed_selected_q && !dynamic_selected_q && l1_req_mux_ready;
  assign hsum_l1_req_ready = sum_selected_q && sum_fp16_q &&
      !mac_selected_q && !mixed_selected_q && !dynamic_selected_q &&
      l1_req_mux_ready;
  assign mac_l1_req_ready = mac_selected_q && !mixed_selected_q &&
      !dynamic_selected_q &&
      l1_req_mux_ready;
  assign mixed_l1_req_ready = mixed_selected_q && !dynamic_selected_q &&
      l1_req_mux_ready;
  assign dynamic_l1_req_ready = dynamic_selected_q && !dynamic_rms_q &&
      l1_req_mux_ready;
  assign online_l1_req_ready = online_selected_q && l1_req_mux_ready;
  assign rms_l1_req_ready = dynamic_selected_q && dynamic_rms_q &&
      l1_req_mux_ready;
  assign slow_l1_rsp_valid = !stream_selected_q && !fp32_selected_q &&
      !sum_selected_q && !mac_selected_q && !mixed_selected_q &&
      !dynamic_selected_q && !online_selected_q && l1_rsp_valid_i;
  assign stream_l1_rsp_valid = stream_selected_q && !sum_selected_q &&
      !mac_selected_q && !mixed_selected_q &&
      !dynamic_selected_q && l1_rsp_valid_i;
  assign fp32_l1_rsp_valid = fp32_selected_q && !sum_selected_q &&
      !mac_selected_q && !mixed_selected_q &&
      !dynamic_selected_q && l1_rsp_valid_i;
  assign sum_l1_rsp_valid = sum_selected_q && !sum_fp16_q && !mac_selected_q &&
      !mixed_selected_q && !dynamic_selected_q && l1_rsp_valid_i;
  assign hsum_l1_rsp_valid = sum_selected_q && sum_fp16_q &&
      !mac_selected_q && !mixed_selected_q && !dynamic_selected_q &&
      l1_rsp_valid_i;
  assign mac_l1_rsp_valid = mac_selected_q && !mixed_selected_q &&
      !dynamic_selected_q && l1_rsp_valid_i;
  assign mixed_l1_rsp_valid = mixed_selected_q && !dynamic_selected_q &&
      l1_rsp_valid_i;
  assign dynamic_l1_rsp_valid = dynamic_selected_q && !dynamic_rms_q &&
      l1_rsp_valid_i;
  assign online_l1_rsp_valid = online_selected_q && l1_rsp_valid_i;
  assign rms_l1_rsp_valid = dynamic_selected_q && dynamic_rms_q &&
      l1_rsp_valid_i;
  assign slow_l1_rsp_rdata = l1_rsp_rdata_i;
  assign stream_l1_rsp_rdata = l1_rsp_rdata_i;
  assign fp32_l1_rsp_rdata = l1_rsp_rdata_i;
  assign sum_l1_rsp_rdata = l1_rsp_rdata_i;
  assign mac_l1_rsp_rdata = l1_rsp_rdata_i;
  assign mixed_l1_rsp_rdata = l1_rsp_rdata_i;
  assign dynamic_l1_rsp_rdata = l1_rsp_rdata_i;
  assign online_l1_rsp_rdata = l1_rsp_rdata_i;
  assign slow_l1_rsp_status = l1_rsp_status_i;
  assign stream_l1_rsp_status = l1_rsp_status_i;
  assign fp32_l1_rsp_status = l1_rsp_status_i;
  assign sum_l1_rsp_status = l1_rsp_status_i;
  assign mac_l1_rsp_status = l1_rsp_status_i;
  assign mixed_l1_rsp_status = l1_rsp_status_i;
  assign mixed_l1_write_req_ready = mixed_selected_q &&
      l1_write_req_ready_i;
  assign mixed_l1_write_rsp_valid = mixed_selected_q &&
      l1_write_rsp_valid_i;
  assign mixed_l1_write_rsp_status = l1_write_rsp_status_i;
  assign dynamic_l1_rsp_status = l1_rsp_status_i;
  assign online_l1_rsp_status = l1_rsp_status_i;
  assign l1_rsp_ready_o = dynamic_selected_q
      ? (dynamic_rms_q ? rms_l1_rsp_ready : dynamic_l1_rsp_ready) :
      online_selected_q ? online_l1_rsp_ready :
      mixed_selected_q ? mixed_l1_rsp_ready :
      mac_selected_q ? mac_l1_rsp_ready :
      sum_selected_q ? (sum_fp16_q ? hsum_l1_rsp_ready : sum_l1_rsp_ready) :
      fp32_selected_q ? fp32_l1_rsp_ready :
      stream_selected_q ? stream_l1_rsp_ready : slow_l1_rsp_ready;

  // Register the selected request before the OOC boundary.  This prevents a
  // stream's issue state (and, for the slow path, cache lookup) from driving
  // a top-level output through the full arbitration cone in one cycle.
  npu_sync_fifo #(.WIDTH(93), .DEPTH(2), .CUT_READY(1'b1))
      u_l1_request_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(!task_active_q),
    .s_valid_i(l1_req_mux_valid), .s_ready_o(l1_req_mux_ready),
    .s_data_i({l1_req_mux_write, l1_req_mux_addr,
               l1_req_mux_wdata, l1_req_mux_wstrb}),
    .m_valid_o(l1_req_valid_o), .m_ready_i(l1_req_ready_i),
    .m_data_o(l1_req_fifo_data),
    .empty_after_o(unused_l1_req_empty_after)
  );
  assign {l1_req_write_o, l1_req_addr_o, l1_req_wdata_o,
          l1_req_wstrb_o} = l1_req_fifo_data;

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
      !fp32_selected_q && !sum_selected_q && !mac_selected_q &&
      !mixed_selected_q && !dynamic_selected_q && !online_selected_q;
  wire stream_math_selected = online_selected_q || dynamic_selected_q;
  wire stream_math_req_valid = online_selected_q ? online_math_req_valid :
      (dynamic_rms_q ? rms_math_req_valid : dynamic_math_req_valid);
  wire [3:0] stream_math_operation = online_selected_q
      ? online_math_operation
      : (dynamic_rms_q ? rms_math_operation : dynamic_math_operation);
  wire [31:0] stream_math_operand0 = online_selected_q
      ? online_math_operand0
      : (dynamic_rms_q ? rms_math_operand0 : dynamic_math_operand0);
  wire [31:0] stream_math_operand1 = online_selected_q
      ? online_math_operand1
      : (dynamic_rms_q ? rms_math_operand1 : dynamic_math_operand1);
  wire stream_math_rsp_ready = online_selected_q ? online_math_rsp_ready :
      (dynamic_rms_q ? rms_math_rsp_ready : dynamic_math_rsp_ready);
  assign datapath_math_req_valid = stream_math_selected
      ? stream_math_req_valid : math_req_valid;
  assign datapath_math_operation = stream_math_selected
      ? stream_math_operation : math_operation;
  assign datapath_math_operand0 = stream_math_selected
      ? stream_math_operand0 : math_operand0;
  assign datapath_math_operand1 = stream_math_selected
      ? stream_math_operand1 : math_operand1;
  assign math_req_ready = !stream_math_selected && datapath_math_req_ready;
  assign {online_math_req_ready, dynamic_math_req_ready, rms_math_req_ready} =
      {3{datapath_math_req_ready}} &
      {stream_math_selected && online_selected_q,
       stream_math_selected && dynamic_selected_q && !dynamic_rms_q,
       stream_math_selected && dynamic_selected_q && dynamic_rms_q};
  assign math_rsp_valid = datapath_math_rsp_valid && !stream_math_selected;
  assign math_rsp_result = datapath_math_rsp_result;
  assign datapath_math_rsp_ready = stream_math_selected
      ? stream_math_rsp_ready : math_rsp_ready;
  assign online_math_rsp_valid = datapath_math_rsp_valid && online_selected_q;
  assign dynamic_math_rsp_valid = datapath_math_rsp_valid &&
      dynamic_selected_q && !dynamic_rms_q;
  assign rms_math_rsp_valid = datapath_math_rsp_valid &&
      dynamic_selected_q && dynamic_rms_q;
  assign online_math_result = datapath_math_rsp_result;
  assign dynamic_math_result = datapath_math_rsp_result;
  assign rms_math_result = datapath_math_rsp_result;
  // Keep arithmetic valids cleared for the entire idle interval.  This both
  // guarantees a clean task boundary and avoids feeding the wide descriptor
  // acceptance decode into every pipeline register's synchronous clear pin.
  wire fp_arith_clear = !task_active_q;
  wire math_alu_selected = slow_selected || stream_math_selected;
  // The microcoded datapath accepts one scalar ALU operation at a time.
  // Hold lane zero until its response has been consumed; otherwise a second
  // request can overtake the single in-flight ownership bit and be routed to
  // the wrong client.
  logic scalar_add_flight_q, scalar_add_ready, scalar_add_valid;
  logic [31:0] scalar_add_result;
  wire scalar_add_request = math_alu_selected && fp_alu_req_valid &&
      fp_alu_operation != FP_ALU_MUL && !scalar_add_flight_q && !shared_alu_flight_q;
  wire math_alu_request = math_alu_selected && fp_alu_req_valid &&
      fp_alu_operation == FP_ALU_MUL && !scalar_add_flight_q &&
      !shared_alu_flight_q && (fma0_vector_outstanding_q == 0);
  wire [31:0] scalar_add_rhs_raw = fp_alu_operation == FP_ALU_SUB ?
      {~fp_alu_operand1[31],fp_alu_operand1[30:0]} : fp_alu_operand1;
  // Match the shared FMA's RNE signed-zero result for (+0)+(-0).
  wire [31:0] scalar_add_rhs = fp_alu_operand0[30:0] == 0 &&
      scalar_add_rhs_raw[30:0] == 0 ?
      {fp_alu_operand0[31] && scalar_add_rhs_raw[31],31'd0} : scalar_add_rhs_raw;
  npu_fp32_add_pipeline #(.TAG_WIDTH(1)) u_scalar_add (
    .clk_i(clk_i),.reset_n(reset_n),.clear_i(fp_arith_clear),
    .s_valid_i(scalar_add_request),.s_ready_o(scalar_add_ready),
    .s_lhs_i(fp_alu_operand0),
    .s_rhs_i(scalar_add_rhs),
    .s_tag_i(1'b0),.m_valid_o(scalar_add_valid),
    .m_ready_i(fp_alu_rsp_ready && scalar_add_flight_q),
    .m_result_o(scalar_add_result),.m_tag_o()
  );
  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n) scalar_add_flight_q <= 1'b0;
    else if(!task_active_q) scalar_add_flight_q <= 1'b0;
    else if(scalar_add_request && scalar_add_ready) scalar_add_flight_q <= 1'b1;
    else if(scalar_add_valid && fp_alu_rsp_ready) scalar_add_flight_q <= 1'b0;
  end
  wire slow_add_request = math_alu_request &&
      fp_alu_operation != FP_ALU_MUL;
  wire slow_mul_request = math_alu_request &&
      fp_alu_operation == FP_ALU_MUL;

  wire [31:0] slow_c = fp_alu_operation == FP_ALU_MUL ? 32'd0 :
      (fp_alu_operation == FP_ALU_SUB
       ? {~fp_alu_operand1[31], fp_alu_operand1[30:0]}
       : fp_alu_operand1);
  wire [31:0] slow_b = fp_alu_operation == FP_ALU_MUL
      ? fp_alu_operand1 : 32'h3f80_0000;

  assign fma0_s_valid = math_alu_request ? 1'b1 :
      shared_alu_flight_q ? 1'b0 :
      online_selected_q ? online_pair_req_valid[0] : dynamic_selected_q
      ? (dynamic_rms_q ? rms_fma0_req_valid : dynamic_fma0_req_valid) :
      mixed_selected_q ? mixed_fma0_req_valid :
      mac_selected_q ? mac_fma0_req_valid :
      sum_selected_q ? (sum_fp16_q ? hsum_fma0_req_valid :
                                      sum_pair_req_valid) :
      fp32_selected_q ? fp32_add0_req_valid :
      (slow_add_request || slow_mul_request);
  assign fma0_s_a = math_alu_request ? {32'd0, fp_alu_operand0} :
      online_selected_q ? online_pair_req_a[0*64 +: 64] :
      dynamic_selected_q
      ? {32'd0, (dynamic_rms_q ? rms_fma0_req_a : dynamic_fma0_req_a)} :
      mixed_selected_q ? mixed_fma0_req_a :
      mac_selected_q ? {32'd0, mac_fma0_req_a} :
      sum_selected_q ? (sum_fp16_q ? hsum_fma0_req_a :
                                      {32'd0, sum_pair_req_lhs}) :
      fp32_selected_q ? {32'd0, fp32_add0_req_lhs} :
                        {32'd0, fp_alu_operand0};
  assign fma0_s_b = math_alu_request ? {32'd0, slow_b} :
      online_selected_q ? online_pair_req_b[0*64 +: 64] :
      dynamic_selected_q
      ? {32'd0, (dynamic_rms_q ? rms_fma0_req_b : dynamic_fma0_req_b)} :
      mixed_selected_q ? mixed_fma0_req_b :
      mac_selected_q ? {32'd0, mac_fma0_req_b} :
      sum_selected_q ? (sum_fp16_q ? hsum_fma0_req_b :
                                      64'h0000_0000_3f80_0000) :
      fp32_selected_q ? 64'h0000_0000_3f80_0000 : {32'd0, slow_b};
  assign fma0_s_c = math_alu_request ? {32'd0, slow_c} :
      online_selected_q ? online_pair_req_c[0*64 +: 64] :
      dynamic_selected_q
      ? {32'd0, (dynamic_rms_q ? rms_fma0_req_c : dynamic_fma0_req_c)} :
      mixed_selected_q ? mixed_fma0_req_c :
      mac_selected_q ? {32'd0, mac_fma0_req_c} :
      sum_selected_q ? (sum_fp16_q ? hsum_fma0_req_c :
                                      {32'd0, sum_pair_req_rhs}) :
      fp32_selected_q ? {32'd0, fp32_add0_req_rhs} : {32'd0, slow_c};
  assign fma0_s_a_i32 = (math_alu_request || online_selected_q) ? 1'b0 : dynamic_selected_q ? 1'b0 :
      mixed_selected_q ? mixed_fma0_req_a_i32 :
      (mac_selected_q && mac_fma0_req_a_i32);
  assign fma0_s_a_fraction_bits = (math_alu_request || online_selected_q || dynamic_selected_q)
      ? 5'd0 : mixed_selected_q
      ? mixed_fma0_req_fraction_bits : 5'd0;
  assign fma0_s_tag = math_alu_request ? 23'd0 :
      online_selected_q ? online_pair_req_tag[0*23 +: 23] : dynamic_selected_q
      ? (dynamic_rms_q ? rms_fma0_req_tag : dynamic_fma0_req_tag) :
      mixed_selected_q ? mixed_fma0_req_tag :
      mac_selected_q ? mac_fma0_req_tag :
      sum_selected_q ? (sum_fp16_q ? hsum_fma0_req_tag :
                                      {18'd0, sum_pair_req_tag}) :
      fp32_selected_q ? {1'b0, fp32_add0_req_tag} : 23'd0;
  assign fma0_m_ready = shared_alu_flight_q ? fp_alu_rsp_ready :
      online_selected_q ? online_pair_rsp_ready[0] : dynamic_selected_q
      ? (dynamic_rms_q ? rms_fma0_rsp_ready : dynamic_fma0_rsp_ready) :
      mixed_selected_q ? mixed_fma0_rsp_ready :
      mac_selected_q ? mac_fma0_rsp_ready :
      sum_selected_q ? (sum_fp16_q ? hsum_fma0_rsp_ready :
                                      sum_pair_rsp_ready) :
      fp32_selected_q ? fp32_add0_rsp_ready :
      1'b1;

  assign fma1_s_valid = online_selected_q ? online_pair_req_valid[1] :
      dynamic_selected_q
      ? (dynamic_rms_q ? rms_fma1_req_valid : dynamic_fma1_req_valid) :
      mixed_selected_q ? mixed_fma1_req_valid :
      mac_selected_q ? mac_fma1_req_valid :
      sum_selected_q ? (sum_fp16_q ? hsum_fma1_req_valid :
                                      sum_accum_req_valid) :
      fp32_selected_q ? fp32_add1_req_valid : 1'b0;
  assign fma1_s_a = online_selected_q ? online_pair_req_a[1*64 +: 64] :
      dynamic_selected_q
      ? {32'd0, (dynamic_rms_q ? rms_fma1_req_a : dynamic_fma1_req_a)} :
      mixed_selected_q ? mixed_fma1_req_a :
      mac_selected_q ? {32'd0, mac_fma1_req_a} :
      sum_selected_q ? (sum_fp16_q ? hsum_fma1_req_a :
                                      {32'd0, sum_accum_req_lhs}) :
      {32'd0, fp32_add1_req_lhs};
  assign fma1_s_b = online_selected_q ? online_pair_req_b[1*64 +: 64] :
      dynamic_selected_q
      ? {32'd0, (dynamic_rms_q ? rms_fma1_req_b : dynamic_fma1_req_b)} :
      mixed_selected_q ? mixed_fma1_req_b :
      mac_selected_q ? {32'd0, mac_fma1_req_b} :
      sum_selected_q && sum_fp16_q ? hsum_fma1_req_b :
      64'h0000_0000_3f80_0000;
  assign fma1_s_c = online_selected_q ? online_pair_req_c[1*64 +: 64] :
      dynamic_selected_q
      ? {32'd0, (dynamic_rms_q ? rms_fma1_req_c : dynamic_fma1_req_c)} :
      mixed_selected_q ? mixed_fma1_req_c :
      mac_selected_q ? {32'd0, mac_fma1_req_c} :
      sum_selected_q ? (sum_fp16_q ? hsum_fma1_req_c :
                                      {32'd0, sum_accum_req_rhs}) :
      {32'd0, fp32_add1_req_rhs};
  assign fma1_s_a_i32 = online_selected_q ? 1'b0 : dynamic_selected_q ? 1'b0 :
      mixed_selected_q ? mixed_fma1_req_a_i32 :
      (mac_selected_q && mac_fma1_req_a_i32);
  assign fma1_s_a_fraction_bits = (online_selected_q || dynamic_selected_q) ? 5'd0 : mixed_selected_q
      ? mixed_fma1_req_fraction_bits : 5'd0;
  assign fma1_s_tag = online_selected_q ? online_pair_req_tag[1*23 +: 23] :
      dynamic_selected_q
      ? (dynamic_rms_q ? rms_fma1_req_tag : dynamic_fma1_req_tag) :
      mixed_selected_q ? mixed_fma1_req_tag :
      mac_selected_q ? mac_fma1_req_tag :
      sum_selected_q ? (sum_fp16_q ? hsum_fma1_req_tag :
                                      {20'd0, sum_accum_req_tag}) :
      {1'b0, fp32_add1_req_tag};
  assign fma1_m_ready = online_selected_q ? online_pair_rsp_ready[1] :
      dynamic_selected_q
      ? (dynamic_rms_q ? rms_fma1_rsp_ready : dynamic_fma1_rsp_ready) :
      mixed_selected_q ? mixed_fma1_rsp_ready :
      mac_selected_q ? mac_fma1_rsp_ready :
      sum_selected_q ? (sum_fp16_q ? hsum_fma1_rsp_ready :
                                      sum_accum_rsp_ready) :
      fp32_selected_q ? fp32_add1_rsp_ready : 1'b1;

  // Composite stream math and vector FMAs can be live together.  Lane zero
  // gives the scalar math request priority; backpressure the vector client
  // for that cycle so it cannot retire an operand that the FMA did not take.
  assign online_pair_req_ready[0] = online_selected_q && !math_alu_request &&
      !shared_alu_flight_q && fma0_s_ready;
  assign online_pair_req_ready[1] = online_selected_q && fma1_s_ready;
  assign online_pair_rsp_valid[0] = online_selected_q &&
      !shared_alu_flight_q && fma0_m_valid;
  assign online_pair_rsp_valid[1] = online_selected_q && fma1_m_valid;
  assign online_pair_rsp_result = {fma1_m_result, fma0_m_result};
  assign online_pair_rsp_tag = {fma1_m_tag, fma0_m_tag};

  npu_complex_fma_pair_share u_online_fma_share (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(fp_arith_clear),
    .s_valid_i(online_fma_req_valid), .s_ready_o(online_fma_req_ready),
    .s_a_i(online_fma_req_a), .s_b_i(online_fma_req_b),
    .s_c_i(online_fma_req_c), .s_tag_i(online_fma_req_tag),
    .m_valid_o(online_fma_rsp_valid), .m_ready_i(online_fma_rsp_ready),
    .m_result_o(online_fma_rsp_result), .m_tag_o(online_fma_rsp_tag),
    .p_valid_o(online_pair_req_valid), .p_ready_i(online_pair_req_ready),
    .p_a_o(online_pair_req_a), .p_b_o(online_pair_req_b),
    .p_c_o(online_pair_req_c), .p_tag_o(online_pair_req_tag),
    .r_valid_i(online_pair_rsp_valid), .r_ready_o(online_pair_rsp_ready),
    .r_result_i(online_pair_rsp_result), .r_tag_i(online_pair_rsp_tag)
  );

  assign fp32_add0_req_ready = fp32_selected_q && fma0_s_ready;
  assign fp32_add1_req_ready = fp32_selected_q && fma1_s_ready;
  assign fp32_add0_rsp_valid = fp32_selected_q && fma0_m_valid;
  assign fp32_add1_rsp_valid = fp32_selected_q && fma1_m_valid;
  assign fp32_add0_rsp_result = fma0_m_result[31:0];
  assign fp32_add1_rsp_result = fma1_m_result[31:0];
  assign fp32_add0_rsp_tag = fma0_m_tag[21:0];
  assign fp32_add1_rsp_tag = fma1_m_tag[21:0];

  assign sum_pair_req_ready = sum_selected_q && !sum_fp16_q && fma0_s_ready;
  assign sum_accum_req_ready = sum_selected_q && !sum_fp16_q && fma1_s_ready;
  assign sum_pair_rsp_valid = sum_selected_q && !sum_fp16_q && fma0_m_valid;
  assign sum_accum_rsp_valid = sum_selected_q && !sum_fp16_q && fma1_m_valid;
  assign sum_pair_rsp_result = fma0_m_result[31:0];
  assign sum_accum_rsp_result = fma1_m_result[31:0];
  assign sum_pair_rsp_tag = fma0_m_tag[4:0];
  assign sum_accum_rsp_tag = fma1_m_tag[2:0];

  assign hsum_fma0_req_ready = sum_selected_q && sum_fp16_q && fma0_s_ready;
  assign hsum_fma1_req_ready = sum_selected_q && sum_fp16_q && fma1_s_ready;
  assign hsum_fma0_rsp_valid = sum_selected_q && sum_fp16_q && fma0_m_valid;
  assign hsum_fma1_rsp_valid = sum_selected_q && sum_fp16_q && fma1_m_valid;
  assign hsum_fma0_rsp_result = fma0_m_result;
  assign hsum_fma1_rsp_result = fma1_m_result;
  assign hsum_fma0_rsp_tag = fma0_m_tag;
  assign hsum_fma1_rsp_tag = fma1_m_tag;

  assign mac_fma0_req_ready = mac_selected_q && fma0_s_ready;
  assign mac_fma1_req_ready = mac_selected_q && fma1_s_ready;
  assign mac_fma0_rsp_valid = mac_selected_q && fma0_m_valid;
  assign mac_fma1_rsp_valid = mac_selected_q && fma1_m_valid;
  assign mac_fma0_rsp_result = fma0_m_result[31:0];
  assign mac_fma1_rsp_result = fma1_m_result[31:0];
  assign mac_fma0_rsp_tag = fma0_m_tag;
  assign mac_fma1_rsp_tag = fma1_m_tag;

  assign mixed_fma0_req_ready = mixed_selected_q && fma0_s_ready;
  assign mixed_fma1_req_ready = mixed_selected_q && fma1_s_ready;
  assign mixed_fma0_rsp_valid = mixed_selected_q && fma0_m_valid;
  assign mixed_fma1_rsp_valid = mixed_selected_q && fma1_m_valid;
  assign mixed_fma0_rsp_result = fma0_m_result;
  assign mixed_fma1_rsp_result = fma1_m_result;
  assign mixed_fma0_rsp_tag = fma0_m_tag;
  assign mixed_fma1_rsp_tag = fma1_m_tag;

  assign dynamic_fma0_req_ready = dynamic_selected_q && !dynamic_rms_q &&
      !math_alu_request && !shared_alu_flight_q && fma0_s_ready;
  assign dynamic_fma1_req_ready = dynamic_selected_q && !dynamic_rms_q &&
      fma1_s_ready;
  assign dynamic_fma0_rsp_valid = dynamic_selected_q && !dynamic_rms_q &&
      !shared_alu_flight_q && fma0_m_valid;
  assign dynamic_fma1_rsp_valid = dynamic_selected_q && !dynamic_rms_q &&
      fma1_m_valid;
  assign dynamic_fma0_rsp_result = fma0_m_result[31:0];
  assign dynamic_fma1_rsp_result = fma1_m_result[31:0];
  assign dynamic_fma0_rsp_tag = fma0_m_tag;
  assign dynamic_fma1_rsp_tag = fma1_m_tag;
  assign rms_fma0_req_ready = dynamic_selected_q && dynamic_rms_q &&
      !math_alu_request && !shared_alu_flight_q && fma0_s_ready;
  assign rms_fma1_req_ready = dynamic_selected_q && dynamic_rms_q && fma1_s_ready;
  assign rms_fma0_rsp_valid = dynamic_selected_q && dynamic_rms_q &&
      !shared_alu_flight_q && fma0_m_valid;
  assign rms_fma1_rsp_valid = dynamic_selected_q && dynamic_rms_q && fma1_m_valid;

  assign fp_alu_req_ready = fp_alu_operation != FP_ALU_MUL ?
      math_alu_selected && !scalar_add_flight_q && !shared_alu_flight_q && scalar_add_ready :
      math_alu_selected && !scalar_add_flight_q && !shared_alu_flight_q &&
      (fma0_vector_outstanding_q == 0) && fma0_s_ready;
  assign fp_alu_rsp_valid = scalar_add_flight_q ? scalar_add_valid :
      shared_alu_flight_q && fma0_m_valid;
  assign fp_alu_rsp_result = scalar_add_flight_q ? scalar_add_result : fma0_m_result[31:0];

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      shared_alu_flight_q <= 1'b0;
      fma0_vector_outstanding_q <= 6'd0;
    end else if (!task_active_q) begin
      shared_alu_flight_q <= 1'b0;
      fma0_vector_outstanding_q <= 6'd0;
    end else begin
      if (math_alu_request && fma0_s_ready)
        shared_alu_flight_q <= 1'b1;
      else if (fp_alu_rsp_valid && fp_alu_rsp_ready)
        shared_alu_flight_q <= 1'b0;
      case ({fma0_s_valid && fma0_s_ready && !math_alu_request,
             fma0_m_valid && fma0_m_ready && !shared_alu_flight_q})
        2'b10: fma0_vector_outstanding_q <= fma0_vector_outstanding_q + 1'b1;
        2'b01: fma0_vector_outstanding_q <= fma0_vector_outstanding_q - 1'b1;
        default: begin end
      endcase
    end
  end

  npu_complex_shared_fma_pipeline u_shared_mixed_fma (
    .clk_i(clk_i),.reset_n(reset_n),.clear_i(fp_arith_clear),
    .fp16_i(ENABLE_FP16_MIXED_PIPELINE && ((mixed_selected_q && mixed_fp16_q) ||
               (sum_selected_q && sum_fp16_q))),
    .s_valid_i({fma1_s_valid,fma0_s_valid}),
    .s_ready_o({fma1_s_ready,fma0_s_ready}),
    .s_a_i({fma1_s_a,fma0_s_a}),.s_b_i({fma1_s_b,fma0_s_b}),
    .s_c_i({fma1_s_c,fma0_s_c}),
    .s_a_i32_i({fma1_s_a_i32,fma0_s_a_i32}),
    .s_fraction_i({fma1_s_a_fraction_bits,fma0_s_a_fraction_bits}),
    .s_tag_i({fma1_s_tag,fma0_s_tag}),
    .m_valid_o({fma1_pipe_valid,fma0_pipe_valid}),
    .m_ready_i({fma1_pipe_ready,fma0_pipe_ready}),
    .m_result_o({fma1_pipe_result,fma0_pipe_result}),
    .m_tag_o({fma1_pipe_tag,fma0_pipe_tag})
  );

  /*
   * Isolate each arithmetic pipeline from the stream controllers.  Without
   * this registered boundary, a returned tag can affect a stream's error and
   * request state, propagate through all shared-FMA ready muxes, and reach the
   * external L1 interface in the same cycle.  Two entries preserve one-result
   * per cycle throughput while cutting that cross-module control path.
   */
  npu_sync_fifo #(.WIDTH(87), .DEPTH(2), .CUT_READY(1'b1),
                  .CIRCULAR_DEPTH2(1'b1))
      u_fma0_result_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(fp_arith_clear),
    .s_valid_i(fma0_pipe_valid), .s_ready_o(fma0_pipe_ready),
    .s_data_i({fma0_pipe_tag, fma0_pipe_result}),
    .m_valid_o(fma0_m_valid), .m_ready_i(fma0_m_ready),
    .m_data_o(fma0_fifo_data), .empty_after_o(unused_fma0_empty_after)
  );
  assign {fma0_m_tag, fma0_m_result} = fma0_fifo_data;

  npu_sync_fifo #(.WIDTH(87), .DEPTH(2), .CUT_READY(1'b1),
                  .CIRCULAR_DEPTH2(1'b1))
      u_fma1_result_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(fp_arith_clear),
    .s_valid_i(fma1_pipe_valid), .s_ready_o(fma1_pipe_ready),
    .s_data_i({fma1_pipe_tag, fma1_pipe_result}),
    .m_valid_o(fma1_m_valid), .m_ready_i(fma1_m_ready),
    .m_data_o(fma1_fifo_data), .empty_after_o(unused_fma1_empty_after)
  );
  assign {fma1_m_tag, fma1_m_result} = fma1_fifo_data;

  generate
  if (ENABLE_LEGACY_SLOW_CONTROLLER ||
      ENABLE_QWEN_NORM_ONLY_CONTROLLER) begin : g_slow_controller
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
    .write_intent_addr_o(unused_slow_write_intent_addr),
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
    .rope_rsp_dst1_addr_i(rope_rsp_dst1_addr),
    .qact_lut_cache_valid_o(qact_lut_cache_valid),
    .qact_lut_cache_params_addr_o(qact_lut_cache_params_addr),
    .qact_source_byte_i(source_response_element[7:0]),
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
  npu_sync_fifo #(.WIDTH(109), .DEPTH(2), .CUT_READY(1'b1))
      u_slow_mem_request_fifo (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(slow_task_start),
    .s_valid_i(ctl_mem_req_valid), .s_ready_o(ctl_mem_req_ready),
    .s_data_i({ctl_mem_req_write, ctl_mem_req_kind, ctl_mem_req_addr,
               ctl_input_word, ctl_mem_req_dtype, ctl_mem_req_value}),
    .m_valid_o(mem_req_valid), .m_ready_i(mem_req_ready),
    .m_data_o(slow_mem_req_fifo_data),
    .empty_after_o(unused_slow_mem_req_fifo_empty)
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
    .empty_after_o(unused_slow_math_req_fifo_empty)
  );
  assign {math_operation, math_operand0, math_operand1} =
    slow_math_req_fifo_data;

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
    assign ctl_input_word = 51'd0;
    assign ctl_math_req_valid = 1'b0;
    assign ctl_math_operation = 4'd0;
    assign ctl_math_operand0 = 32'd0;
    assign ctl_math_operand1 = 32'd0;
  end
  endgenerate

  assign unused_slow_write_intent = mem_req_write;

  npu_complex_rope_stream u_rope_stream (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(stream_task_valid && !stream_qact_q && !stream_argmax_q &&
                  !stream_quant_q),
    .task_ready_o(rope_stream_task_ready),
    .src0_base_i(launch_src0_base_q),
    .src1_base_i(launch_src1_base_q),
    .dst_base_i(launch_dst_base_q),
    .row_stride_i(launch_row_stride_q),
    .length_i(launch_length_q),
    .rows_i(launch_rows_q),
    .done_valid_o(rope_stream_done_valid),
    .done_ready_i(task_active_q && stream_selected_q &&
                  !stream_qact_q && !stream_argmax_q && !stream_quant_q &&
                  done_ready_i),
    .done_status_o(rope_stream_done_status),
    .done_fault_addr_o(rope_stream_done_fault_addr),
    .done_progress_o(rope_stream_done_progress),
    .write_intent_o(unused_stream_write_intent),
    .write_intent_addr_o(unused_stream_write_intent_addr),
    .l1_req_valid_o(rope_stream_l1_req_valid),
    .l1_req_ready_i(rope_stream_l1_req_ready),
    .l1_req_write_o(rope_stream_l1_req_write),
    .l1_req_addr_o(rope_stream_l1_req_addr),
    .l1_req_wdata_o(rope_stream_l1_req_wdata),
    .l1_req_wstrb_o(rope_stream_l1_req_wstrb),
    .l1_rsp_valid_i(rope_stream_l1_rsp_valid),
    .l1_rsp_ready_o(rope_stream_l1_rsp_ready),
    .l1_rsp_rdata_i(stream_l1_rsp_rdata),
    .l1_rsp_status_i(stream_l1_rsp_status)
  );

  npu_complex_int8_lut_stream u_qact_lut_stream (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(stream_task_valid && stream_qact_q && !stream_argmax_q &&
                  !stream_quant_q),
    .task_ready_o(qact_stream_task_ready),
    .desc_valid_i(launch_desc_valid_q),
    .src_base_i(launch_src0_base_q),
    .dst_base_i(launch_dst_base_q),
    .length_i(launch_length_q),
    .done_valid_o(qact_stream_done_valid),
    .done_ready_i(task_active_q && stream_selected_q &&
                  stream_qact_q && !stream_argmax_q && !stream_quant_q &&
                  done_ready_i),
    .done_status_o(qact_stream_done_status),
    .done_fault_addr_o(qact_stream_done_fault_addr),
    .done_progress_o(qact_stream_done_progress),
    .write_intent_o(unused_qact_stream_write_intent),
    .write_intent_addr_o(unused_qact_stream_write_intent_addr),
    .lut_read_valid_o(qact_lut_read_valid),
    .lut_index0_o(qact_lut_index0), .lut_value0_i(qact_lut_value0),
    .lut_index1_o(qact_lut_index1), .lut_value1_i(qact_lut_value1),
    .lut_index2_o(qact_lut_index2), .lut_value2_i(qact_lut_value2),
    .lut_index3_o(qact_lut_index3), .lut_value3_i(qact_lut_value3),
    .lut_index4_o(qact_lut_index4), .lut_value4_i(qact_lut_value4),
    .lut_index5_o(qact_lut_index5), .lut_value5_i(qact_lut_value5),
    .lut_index6_o(qact_lut_index6), .lut_value6_i(qact_lut_value6),
    .lut_index7_o(qact_lut_index7), .lut_value7_i(qact_lut_value7),
    .l1_req_valid_o(qact_stream_l1_req_valid),
    .l1_req_ready_i(qact_stream_l1_req_ready),
    .l1_req_write_o(qact_stream_l1_req_write),
    .l1_req_addr_o(qact_stream_l1_req_addr),
    .l1_req_wdata_o(qact_stream_l1_req_wdata),
    .l1_req_wstrb_o(qact_stream_l1_req_wstrb),
    .l1_rsp_valid_i(qact_stream_l1_rsp_valid),
    .l1_rsp_ready_o(qact_stream_l1_rsp_ready),
    .l1_rsp_rdata_i(stream_l1_rsp_rdata),
    .l1_rsp_status_i(stream_l1_rsp_status)
  );

  npu_complex_int8_argmax_stream u_int8_argmax_stream (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(stream_task_valid && stream_argmax_q && !stream_quant_q),
    .task_ready_o(argmax_stream_task_ready),
    .desc_valid_i(launch_desc_valid_q),
    .src_base_i(launch_src0_base_q),
    .dst_base_i(launch_dst_base_q),
    .length_i(launch_length_q),
    .slice_role_i(launch_slice_role_q),
    .done_valid_o(argmax_stream_done_valid),
    .done_ready_i(task_active_q && stream_selected_q &&
                  stream_argmax_q && !stream_quant_q && done_ready_i),
    .done_status_o(argmax_stream_done_status),
    .done_fault_addr_o(argmax_stream_done_fault_addr),
    .done_progress_o(argmax_stream_done_progress),
    .write_intent_o(unused_argmax_stream_write_intent),
    .write_intent_addr_o(unused_argmax_stream_write_intent_addr),
    .l1_req_valid_o(argmax_stream_l1_req_valid),
    .l1_req_ready_i(argmax_stream_l1_req_ready),
    .l1_req_write_o(argmax_stream_l1_req_write),
    .l1_req_addr_o(argmax_stream_l1_req_addr),
    .l1_req_wdata_o(argmax_stream_l1_req_wdata),
    .l1_req_wstrb_o(argmax_stream_l1_req_wstrb),
    .l1_rsp_valid_i(argmax_stream_l1_rsp_valid),
    .l1_rsp_ready_o(argmax_stream_l1_rsp_ready),
    .l1_rsp_rdata_i(stream_l1_rsp_rdata),
    .l1_rsp_status_i(stream_l1_rsp_status)
  );

  npu_complex_quant_stream u_quant_stream (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(stream_task_valid && stream_quant_q),
    .task_ready_o(quant_stream_task_ready),
    .desc_valid_i(launch_desc_valid_q),
    .opcode_i(launch_quant_opcode_q),
    .src0_dtype_i(launch_src0_dtype_q),
    .src1_dtype_i(launch_src1_dtype_q),
    .dst_dtype_i(launch_dst_dtype_q),
    .src0_base_i(launch_src0_base_q),
    .src1_base_i(launch_src1_base_q),
    .dst_base_i(launch_dst_base_q),
    .qparams_base_i(launch_quant_qparams_base_q),
    .length_i(launch_length_q),
    .done_valid_o(quant_stream_done_valid),
    .done_ready_i(task_active_q && stream_selected_q && stream_quant_q &&
                  done_ready_i),
    .done_status_o(quant_stream_done_status),
    .done_fault_addr_o(quant_stream_done_fault_addr),
    .done_progress_o(quant_stream_done_progress),
    .write_intent_o(unused_quant_stream_write_intent),
    .write_intent_addr_o(unused_quant_stream_write_intent_addr),
    .l1_req_valid_o(quant_stream_l1_req_valid),
    .l1_req_ready_i(quant_stream_l1_req_ready),
    .l1_req_write_o(quant_stream_l1_req_write),
    .l1_req_addr_o(quant_stream_l1_req_addr),
    .l1_req_wdata_o(quant_stream_l1_req_wdata),
    .l1_req_wstrb_o(quant_stream_l1_req_wstrb),
    .l1_rsp_valid_i(quant_stream_l1_rsp_valid),
    .l1_rsp_ready_o(quant_stream_l1_rsp_ready),
    .l1_rsp_rdata_i(stream_l1_rsp_rdata),
    .l1_rsp_status_i(stream_l1_rsp_status)
  );

  npu_complex_fp32_add_stream u_fp32_add_stream (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(fp32_task_valid),
    .task_ready_o(fp32_task_ready),
    .desc_valid_i(launch_desc_valid_q),
    .src0_base_i(launch_src0_base_q),
    .src1_base_i(launch_src1_base_q),
    .dst_base_i(launch_dst_base_q),
    .row_stride_i(launch_row_stride_q),
    .length_i(launch_length_q),
    .rows_i(launch_rows_q),
    .done_valid_o(fp32_done_valid),
    .done_ready_i(task_active_q && fp32_selected_q && done_ready_i),
    .done_status_o(fp32_done_status),
    .done_fault_addr_o(fp32_done_fault_addr),
    .done_progress_o(fp32_done_progress),
    .write_intent_o(unused_fp32_write_intent),
    .write_intent_addr_o(unused_fp32_write_intent_addr),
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
    .desc_valid_i(launch_desc_valid_q),
    .src0_base_i(launch_src0_base_q),
    .src1_base_i(launch_src1_base_q),
    .row_scale_base_i(launch_src2_base_q),
    .dst_base_i(launch_dst_base_q),
    .row_stride_i(launch_row_stride_q),
    .src1_row_stride_i(launch_src1_stride_q),
    .length_i(launch_length_q),
    .rows_i(launch_rows_q),
    .src0_i32_i(launch_mac_i32_q),
    .row_scale_enable_i(launch_mac_row_scale_q),
    .reduce_rows_i(launch_reduce_mac_q),
    .dst_zero_i(launch_mac_dst_zero_q),
    .done_valid_o(mac_done_valid),
    .done_ready_i(task_active_q && mac_selected_q && done_ready_i),
    .done_status_o(mac_done_status),
    .done_fault_addr_o(mac_done_fault_addr),
    .done_progress_o(mac_done_progress),
    .write_intent_o(unused_mac_write_intent),
    .write_intent_addr_o(unused_mac_write_intent_addr),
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
    .fma0_req_valid_o(mac_fma0_req_valid),
    .fma0_req_ready_i(mac_fma0_req_ready),
    .fma0_req_a_o(mac_fma0_req_a), .fma0_req_b_o(mac_fma0_req_b),
    .fma0_req_c_o(mac_fma0_req_c), .fma0_req_a_i32_o(mac_fma0_req_a_i32),
    .fma0_req_tag_o(mac_fma0_req_tag),
    .fma0_rsp_valid_i(mac_fma0_rsp_valid),
    .fma0_rsp_ready_o(mac_fma0_rsp_ready),
    .fma0_rsp_result_i(mac_fma0_rsp_result), .fma0_rsp_tag_i(mac_fma0_rsp_tag),
    .fma1_req_valid_o(mac_fma1_req_valid),
    .fma1_req_ready_i(mac_fma1_req_ready),
    .fma1_req_a_o(mac_fma1_req_a), .fma1_req_b_o(mac_fma1_req_b),
    .fma1_req_c_o(mac_fma1_req_c), .fma1_req_a_i32_o(mac_fma1_req_a_i32),
    .fma1_req_tag_o(mac_fma1_req_tag),
    .fma1_rsp_valid_i(mac_fma1_rsp_valid),
    .fma1_rsp_ready_o(mac_fma1_rsp_ready),
    .fma1_rsp_result_i(mac_fma1_rsp_result), .fma1_rsp_tag_i(mac_fma1_rsp_tag)
  );

  generate
  if (ENABLE_MIXED_FMA_STREAM) begin : g_mixed_fma_stream
  npu_complex_mixed_fma_stream u_mixed_fma_stream (
    .clk_i(clk_i), .reset_n(reset_n),
    .task_valid_i(mixed_task_valid), .task_ready_o(mixed_task_ready),
    .desc_valid_i(launch_desc_valid_q), .fp16_i(mixed_fp16_q),
    .add_i(mixed_add_q),
    .convert_only_i(mixed_convert_only_q),
    .f2i_only_i(mixed_f2i_only_q),
    .input_fixed_i(mixed_input_fixed_q),
    .output_fixed_i(mixed_output_fixed_q),
    .input_fraction_bits_i(mixed_input_fraction_bits_q),
    .output_fraction_bits_i(mixed_output_fraction_bits_q),
    .src0_base_i(launch_src0_base_q),
    .src1_base_i(launch_src1_base_q), .dst_base_i(launch_dst_base_q),
    .row_stride_i(launch_row_stride_q), .length_i(launch_length_q),
    .rows_i(launch_rows_q), .done_valid_o(mixed_done_valid),
    .done_ready_i(task_active_q && mixed_selected_q && done_ready_i),
    .done_status_o(mixed_done_status),
    .done_fault_addr_o(mixed_done_fault_addr),
    .done_progress_o(mixed_done_progress),
    .write_intent_o(unused_mixed_write_intent),
    .write_intent_addr_o(unused_mixed_write_intent_addr),
    .l1_req_valid_o(mixed_l1_req_valid), .l1_req_ready_i(mixed_l1_req_ready),
    .l1_req_write_o(mixed_l1_req_write), .l1_req_addr_o(mixed_l1_req_addr),
    .l1_req_wdata_o(mixed_l1_req_wdata), .l1_req_wstrb_o(mixed_l1_req_wstrb),
    .l1_rsp_valid_i(mixed_l1_rsp_valid), .l1_rsp_ready_o(mixed_l1_rsp_ready),
    .l1_rsp_rdata_i(mixed_l1_rsp_rdata), .l1_rsp_status_i(mixed_l1_rsp_status),
    .l1_write_req_valid_o(mixed_l1_write_req_valid),
    .l1_write_req_ready_i(mixed_l1_write_req_ready),
    .l1_write_req_addr_o(mixed_l1_write_req_addr),
    .l1_write_req_wdata_o(mixed_l1_write_req_wdata),
    .l1_write_req_wstrb_o(mixed_l1_write_req_wstrb),
    .l1_write_rsp_valid_i(mixed_l1_write_rsp_valid),
    .l1_write_rsp_ready_o(mixed_l1_write_rsp_ready),
    .l1_write_rsp_status_i(mixed_l1_write_rsp_status),
    .fma0_req_valid_o(mixed_fma0_req_valid),
    .fma0_req_ready_i(mixed_fma0_req_ready),
    .fma0_req_a_o(mixed_fma0_req_a), .fma0_req_b_o(mixed_fma0_req_b),
    .fma0_req_c_o(mixed_fma0_req_c),
    .fma0_req_a_i32_o(mixed_fma0_req_a_i32),
    .fma0_req_fraction_bits_o(mixed_fma0_req_fraction_bits),
    .fma0_req_tag_o(mixed_fma0_req_tag),
    .fma0_rsp_valid_i(mixed_fma0_rsp_valid),
    .fma0_rsp_ready_o(mixed_fma0_rsp_ready),
    .fma0_rsp_result_i(mixed_fma0_rsp_result),
    .fma0_rsp_tag_i(mixed_fma0_rsp_tag),
    .fma1_req_valid_o(mixed_fma1_req_valid),
    .fma1_req_ready_i(mixed_fma1_req_ready),
    .fma1_req_a_o(mixed_fma1_req_a), .fma1_req_b_o(mixed_fma1_req_b),
    .fma1_req_c_o(mixed_fma1_req_c),
    .fma1_req_a_i32_o(mixed_fma1_req_a_i32),
    .fma1_req_fraction_bits_o(mixed_fma1_req_fraction_bits),
    .fma1_req_tag_o(mixed_fma1_req_tag),
    .fma1_rsp_valid_i(mixed_fma1_rsp_valid),
    .fma1_rsp_ready_o(mixed_fma1_rsp_ready),
    .fma1_rsp_result_i(mixed_fma1_rsp_result),
    .fma1_rsp_tag_i(mixed_fma1_rsp_tag)
  );
  end else begin : g_no_mixed_fma_stream
    assign mixed_task_ready = 1'b0;
    assign mixed_done_valid = 1'b0;
    assign mixed_done_status = NPU_STATUS_ILLEGAL_OPCODE;
    assign mixed_done_fault_addr = 48'd0;
    assign mixed_done_progress = 64'd0;
    assign unused_mixed_write_intent = 1'b0;
    assign unused_mixed_write_intent_addr = 20'd0;
    assign mixed_l1_req_valid = 1'b0;
    assign mixed_l1_req_write = 1'b0;
    assign mixed_l1_req_addr = 20'd0;
    assign mixed_l1_req_wdata = 64'd0;
    assign mixed_l1_req_wstrb = 8'd0;
    assign mixed_l1_rsp_ready = 1'b0;
    assign mixed_l1_write_req_valid = 1'b0;
    assign mixed_l1_write_req_addr = 20'd0;
    assign mixed_l1_write_req_wdata = 64'd0;
    assign mixed_l1_write_req_wstrb = 8'd0;
    assign mixed_l1_write_rsp_ready = 1'b0;
    assign mixed_fma0_req_valid = 1'b0;
    assign mixed_fma0_req_ready = 1'b0;
    assign mixed_fma0_req_a = 64'd0;
    assign mixed_fma0_req_b = 64'd0;
    assign mixed_fma0_req_c = 64'd0;
    assign mixed_fma0_req_a_i32 = 1'b0;
    assign mixed_fma0_req_fraction_bits = 5'd0;
    assign mixed_fma0_req_tag = 23'd0;
    assign mixed_fma0_rsp_valid = 1'b0;
    assign mixed_fma0_rsp_ready = 1'b0;
    assign mixed_fma0_rsp_result = 64'd0;
    assign mixed_fma0_rsp_tag = 23'd0;
    assign mixed_fma1_req_valid = 1'b0;
    assign mixed_fma1_req_ready = 1'b0;
    assign mixed_fma1_req_a = 64'd0;
    assign mixed_fma1_req_b = 64'd0;
    assign mixed_fma1_req_c = 64'd0;
    assign mixed_fma1_req_a_i32 = 1'b0;
    assign mixed_fma1_req_fraction_bits = 5'd0;
    assign mixed_fma1_req_tag = 23'd0;
    assign mixed_fma1_rsp_valid = 1'b0;
    assign mixed_fma1_rsp_ready = 1'b0;
    assign mixed_fma1_rsp_result = 64'd0;
    assign mixed_fma1_rsp_tag = 23'd0;
  end
  endgenerate

  // All four engine FMAs are available while this stream owns the Complex
  // engine. Reuse them as a matched-latency lane group instead of building a
  // second local set; keeping all lanes on the same result-FIFO path preserves
  // the vector's cycle alignment.
  npu_complex_online_softmax_pv #(.EXTERNAL_FMA_MASK(4'b1111)) u_online_softmax_pv (
    .clk_i(clk_i), .reset_n(reset_n),
    .task_valid_i(online_task_valid), .task_ready_o(online_task_ready),
    .desc_valid_i(launch_desc_valid_q),
    .src0_base_i(launch_src0_base_q),
    .src1_base_i(launch_src1_base_q),
    .dst_base_i(launch_dst_base_q),
    .length_i(launch_length_q[7:0]),
    .valid_length_i(launch_online_valid_length_q),
    .stats_mode_i(launch_online_stats_mode_q),
    .int16_mode_i(launch_online_int16_q),
    .score_exponent_i(launch_online_score_exp_q),
    .value_exponent_i(launch_online_value_exp_q),
    .fma_req_valid_o(online_fma_req_valid),
    .fma_req_ready_i(online_fma_req_ready),
    .fma_req_a_o(online_fma_req_a),
    .fma_req_b_o(online_fma_req_b),
    .fma_req_c_o(online_fma_req_c),
    .fma_req_tag_o(online_fma_req_tag),
    .fma_rsp_valid_i(online_fma_rsp_valid),
    .fma_rsp_ready_o(online_fma_rsp_ready),
    .fma_rsp_result_i(online_fma_rsp_result),
    .fma_rsp_tag_i(online_fma_rsp_tag),
    .math_req_valid_o(online_math_req_valid),
    .math_req_ready_i(online_math_req_ready),
    .math_operation_o(online_math_operation),
    .math_operand0_o(online_math_operand0),
    .math_operand1_o(online_math_operand1),
    .math_rsp_valid_i(online_math_rsp_valid),
    .math_rsp_ready_o(online_math_rsp_ready),
    .math_result_i(online_math_result),
    .done_valid_o(online_done_valid),
    .done_ready_i(task_active_q && online_selected_q && done_ready_i),
    .done_status_o(online_done_status),
    .done_fault_addr_o(online_done_fault_addr),
    .done_progress_o(online_done_progress),
    .write_intent_o(unused_online_write_intent),
    .write_intent_addr_o(unused_online_write_intent_addr),
    .l1_req_valid_o(online_l1_req_valid),
    .l1_req_ready_i(online_l1_req_ready),
    .l1_req_write_o(online_l1_req_write),
    .l1_req_addr_o(online_l1_req_addr),
    .l1_req_wdata_o(online_l1_req_wdata),
    .l1_req_wstrb_o(online_l1_req_wstrb),
    .l1_rsp_valid_i(online_l1_rsp_valid),
    .l1_rsp_ready_o(online_l1_rsp_ready),
    .l1_rsp_rdata_i(online_l1_rsp_rdata),
    .l1_rsp_status_i(online_l1_rsp_status)
  );

  npu_complex_dynamic_a8_stream u_dynamic_a8_stream (
    .clk_i(clk_i), .reset_n(reset_n),
    .task_valid_i(dynamic_task_valid), .task_ready_o(dynamic_task_ready),
    .desc_valid_i(launch_desc_valid_q),
    .source_int8_i(launch_dynamic_source_int8_q),
    .src_base_i(launch_src0_base_q), .state_base_i(launch_src1_base_q),
    .dst_base_i(launch_dst_base_q), .length_i(launch_dynamic_length_q),
    .done_valid_o(dynamic_done_valid),
    .done_ready_i(task_active_q && dynamic_selected_q && !dynamic_rms_q &&
                  done_ready_i),
    .done_status_o(dynamic_done_status),
    .done_fault_addr_o(dynamic_done_fault_addr),
    .done_progress_o(dynamic_done_progress),
    .write_intent_o(unused_dynamic_write_intent),
    .write_intent_addr_o(unused_dynamic_write_intent_addr),
    .l1_req_valid_o(dynamic_l1_req_valid),
    .l1_req_ready_i(dynamic_l1_req_ready),
    .l1_req_write_o(dynamic_l1_req_write),
    .l1_req_addr_o(dynamic_l1_req_addr),
    .l1_req_wdata_o(dynamic_l1_req_wdata),
    .l1_req_wstrb_o(dynamic_l1_req_wstrb),
    .l1_rsp_valid_i(dynamic_l1_rsp_valid),
    .l1_rsp_ready_o(dynamic_l1_rsp_ready),
    .l1_rsp_rdata_i(dynamic_l1_rsp_rdata),
    .l1_rsp_status_i(dynamic_l1_rsp_status),
    .fma0_req_valid_o(dynamic_fma0_req_valid),
    .fma0_req_ready_i(dynamic_fma0_req_ready),
    .fma0_req_a_o(dynamic_fma0_req_a),
    .fma0_req_b_o(dynamic_fma0_req_b),
    .fma0_req_c_o(dynamic_fma0_req_c),
    .fma0_req_tag_o(dynamic_fma0_req_tag),
    .fma0_rsp_valid_i(dynamic_fma0_rsp_valid),
    .fma0_rsp_ready_o(dynamic_fma0_rsp_ready),
    .fma0_rsp_result_i(dynamic_fma0_rsp_result),
    .fma0_rsp_tag_i(dynamic_fma0_rsp_tag),
    .fma1_req_valid_o(dynamic_fma1_req_valid),
    .fma1_req_ready_i(dynamic_fma1_req_ready),
    .fma1_req_a_o(dynamic_fma1_req_a),
    .fma1_req_b_o(dynamic_fma1_req_b),
    .fma1_req_c_o(dynamic_fma1_req_c),
    .fma1_req_tag_o(dynamic_fma1_req_tag),
    .fma1_rsp_valid_i(dynamic_fma1_rsp_valid),
    .fma1_rsp_ready_o(dynamic_fma1_rsp_ready),
    .fma1_rsp_result_i(dynamic_fma1_rsp_result),
    .fma1_rsp_tag_i(dynamic_fma1_rsp_tag),
    .math_req_valid_o(dynamic_math_req_valid),
    .math_req_ready_i(dynamic_math_req_ready),
    .math_operation_o(dynamic_math_operation),
    .math_operand0_o(dynamic_math_operand0),
    .math_operand1_o(dynamic_math_operand1),
    .math_rsp_valid_i(dynamic_math_rsp_valid),
    .math_rsp_ready_o(dynamic_math_rsp_ready),
    .math_result_i(dynamic_math_result)
  );

  npu_complex_rms_a8_stream #(
    .CACHE_DEPTH(RMS_A8_CACHE_DEPTH)
  ) u_rms_a8_stream (
    .clk_i(clk_i), .reset_n(reset_n),
    .task_valid_i(rms_task_valid), .task_ready_o(rms_task_ready),
    .desc_valid_i(launch_desc_valid_q),
    .src_base_i(launch_src0_base_q),
    .gamma_base_i(launch_src1_base_q),
    .state_base_i(launch_src2_base_q),
    .qparams_base_i(launch_qparams_base_q),
    .dst_base_i(launch_dst_base_q), .length_i(launch_dynamic_length_q),
    .done_valid_o(rms_done_valid),
    .done_ready_i(task_active_q && dynamic_selected_q && dynamic_rms_q &&
                  done_ready_i),
    .done_status_o(rms_done_status),
    .done_fault_addr_o(rms_done_fault_addr),
    .done_progress_o(rms_done_progress),
    .write_intent_o(unused_rms_write_intent),
    .write_intent_addr_o(unused_rms_write_intent_addr),
    .l1_req_valid_o(rms_l1_req_valid),
    .l1_req_ready_i(rms_l1_req_ready),
    .l1_req_write_o(rms_l1_req_write),
    .l1_req_addr_o(rms_l1_req_addr),
    .l1_req_wdata_o(rms_l1_req_wdata),
    .l1_req_wstrb_o(rms_l1_req_wstrb),
    .l1_rsp_valid_i(rms_l1_rsp_valid),
    .l1_rsp_ready_o(rms_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .fma0_req_valid_o(rms_fma0_req_valid),
    .fma0_req_ready_i(rms_fma0_req_ready),
    .fma0_req_a_o(rms_fma0_req_a),
    .fma0_req_b_o(rms_fma0_req_b),
    .fma0_req_c_o(rms_fma0_req_c),
    .fma0_req_tag_o(rms_fma0_req_tag),
    .fma0_rsp_valid_i(rms_fma0_rsp_valid),
    .fma0_rsp_ready_o(rms_fma0_rsp_ready),
    .fma0_rsp_result_i(fma0_m_result[31:0]),
    .fma0_rsp_tag_i(fma0_m_tag),
    .fma1_req_valid_o(rms_fma1_req_valid),
    .fma1_req_ready_i(rms_fma1_req_ready),
    .fma1_req_a_o(rms_fma1_req_a),
    .fma1_req_b_o(rms_fma1_req_b),
    .fma1_req_c_o(rms_fma1_req_c),
    .fma1_req_tag_o(rms_fma1_req_tag),
    .fma1_rsp_valid_i(rms_fma1_rsp_valid),
    .fma1_rsp_ready_o(rms_fma1_rsp_ready),
    .fma1_rsp_result_i(fma1_m_result[31:0]),
    .fma1_rsp_tag_i(fma1_m_tag),
    .math_req_valid_o(rms_math_req_valid),
    .math_req_ready_i(rms_math_req_ready),
    .math_operation_o(rms_math_operation),
    .math_operand0_o(rms_math_operand0),
    .math_operand1_o(rms_math_operand1),
    .math_rsp_valid_i(rms_math_rsp_valid),
    .math_rsp_ready_o(rms_math_rsp_ready),
    .math_result_i(rms_math_result)
  );

  npu_complex_fp32_sum_stream u_fp32_sum_stream (
    .clk_i(clk_i),
    .reset_n(reset_n),
    .task_valid_i(sum_task_valid),
    .task_ready_o(sum_task_ready),
    .desc_valid_i(launch_desc_valid_q),
    .src_base_i(launch_src0_base_q),
    .dst_base_i(launch_dst_base_q),
    .src_row_stride_i(launch_row_stride_q),
    .dst_row_stride_i(20'd8),
    .length_i(launch_length_q),
    .rows_i(launch_rows_q),
    .slice_role_i(launch_slice_role_q),
    .done_valid_o(sum_done_valid),
    .done_ready_i(task_active_q && sum_selected_q && !sum_fp16_q &&
                  done_ready_i),
    .done_status_o(sum_done_status),
    .done_fault_addr_o(sum_done_fault_addr),
    .done_progress_o(sum_done_progress),
    .write_intent_o(unused_sum_write_intent),
    .write_intent_addr_o(unused_sum_write_intent_addr),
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

  npu_complex_fp16_sum_stream u_fp16_sum_stream (
    .clk_i(clk_i), .reset_n(reset_n),
    .task_valid_i(hsum_task_valid), .task_ready_o(hsum_task_ready),
    .desc_valid_i(launch_desc_valid_q),
    .src_base_i(launch_src0_base_q), .dst_base_i(launch_dst_base_q),
    .src_row_stride_i(launch_row_stride_q), .dst_row_stride_i(20'd8),
    .length_i(launch_length_q), .rows_i(launch_rows_q),
    .slice_role_i(launch_slice_role_q), .done_valid_o(hsum_done_valid),
    .done_ready_i(task_active_q && sum_selected_q && sum_fp16_q &&
                  done_ready_i),
    .done_status_o(hsum_done_status),
    .done_fault_addr_o(hsum_done_fault_addr),
    .done_progress_o(hsum_done_progress),
    .write_intent_o(unused_hsum_write_intent),
    .write_intent_addr_o(unused_hsum_write_intent_addr),
    .l1_req_valid_o(hsum_l1_req_valid), .l1_req_ready_i(hsum_l1_req_ready),
    .l1_req_write_o(hsum_l1_req_write), .l1_req_addr_o(hsum_l1_req_addr),
    .l1_req_wdata_o(hsum_l1_req_wdata), .l1_req_wstrb_o(hsum_l1_req_wstrb),
    .l1_rsp_valid_i(hsum_l1_rsp_valid), .l1_rsp_ready_o(hsum_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata_i), .l1_rsp_status_i(l1_rsp_status_i),
    .fma0_req_valid_o(hsum_fma0_req_valid),
    .fma0_req_ready_i(hsum_fma0_req_ready),
    .fma0_req_a_o(hsum_fma0_req_a), .fma0_req_b_o(hsum_fma0_req_b),
    .fma0_req_c_o(hsum_fma0_req_c), .fma0_req_tag_o(hsum_fma0_req_tag),
    .fma0_rsp_valid_i(hsum_fma0_rsp_valid),
    .fma0_rsp_ready_o(hsum_fma0_rsp_ready),
    .fma0_rsp_result_i(hsum_fma0_rsp_result),
    .fma0_rsp_tag_i(hsum_fma0_rsp_tag),
    .fma1_req_valid_o(hsum_fma1_req_valid),
    .fma1_req_ready_i(hsum_fma1_req_ready),
    .fma1_req_a_o(hsum_fma1_req_a), .fma1_req_b_o(hsum_fma1_req_b),
    .fma1_req_c_o(hsum_fma1_req_c), .fma1_req_tag_o(hsum_fma1_req_tag),
    .fma1_rsp_valid_i(hsum_fma1_rsp_valid),
    .fma1_rsp_ready_o(hsum_fma1_rsp_ready),
    .fma1_rsp_result_i(hsum_fma1_rsp_result),
    .fma1_rsp_tag_i(hsum_fma1_rsp_tag)
  );

endmodule
