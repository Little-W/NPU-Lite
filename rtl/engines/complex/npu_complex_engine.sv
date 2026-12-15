module npu_complex_engine #(
  // Qwen's 32K reusable instruction graph does not contain FP32_SUM/FP16_SUM
  // commands.  Keep the general-purpose implementation as the default, and
  // let the FPGA deployment profile prove this legacy route unreachable at
  // elaboration so its stream datapaths can be removed by synthesis.
  parameter bit ENABLE_FP32_REQUANT_STREAM=1'b1,
  parameter bit REUSE_SCALE_RECIPROCAL=1'b1,
  parameter bit NATIVE_FMA_FAST_PATH=1'b1,
  parameter int ONLINE_LANES=4,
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
  output logic pv_read_valid_o,input logic pv_read_ready_i,
  output logic [20:0] pv_read_addr_o,
  input logic pv_read_rsp_valid_i,output logic pv_read_rsp_ready_o,
  input logic [127:0] pv_read_rsp_data_i,input logic [2:0] pv_read_rsp_status_i,
  input  logic          clk_i,
  input  logic          reset_n,
  input  logic          external_write_hazard_i,
  output logic          write_intent_o,
  output logic [20:0]   write_intent_addr_o,

  input  logic          task_valid_i,
  output logic          task_ready_o,
  input  logic [7:0]    opcode_i,
  // 任务握手时锁定命令 ID，用于数值诊断生产者身份。
  input  logic [11:0]   command_id_i,
  input  logic [2047:0] desc_i,

  output logic          done_valid_o,
  input  logic          done_ready_i,
  output logic [7:0]    done_status_o,
  output logic [47:0]   done_fault_addr_o,
  output logic [63:0]   done_progress_o,
  output npu_rtl_pkg::npu_numeric_event_t numeric_event_o,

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

  // Mixed FMA can issue one L1 read and one L1 write in the same cycle.
  // Other Complex operators continue to use the original unified port.
  output logic          l1_write_req_valid_o,
  input  logic          l1_write_req_ready_i,
  output logic [20:0]   l1_write_req_addr_o,
  output logic [63:0]   l1_write_req_wdata_o,
  output logic [7:0]    l1_write_req_wstrb_o,
  input  logic          l1_write_rsp_valid_i,
  output logic          l1_write_rsp_ready_o,
  input  logic [2:0]    l1_write_rsp_status_i
);

  import npu_engine_pkg::*;
  import npu_complex_engine_partition_pkg::*;

  // 按功能分区复制末级复位FF，避免单个释放寄存器驱动万级异步清零端点。
  // 所有分区同拍释放；仅复位后增加三拍启动等待，不改变行内流水或数值顺序。
  localparam int RESET_BRANCHES=15;
  wire [RESET_BRANCHES-1:0] local_reset_n;
  wire reset_ready;
  npu_reset_distribution #(.BRANCHES(RESET_BRANCHES)) u_reset_distribution (
    .clk_i, .reset_n, .reset_n_o(local_reset_n), .ready_o(reset_ready));


  logic                 rope_stream_task_ready, rope_stream_done_valid;
  logic [7:0]           rope_stream_done_status;
  logic [47:0]          rope_stream_done_fault_addr;
  logic [63:0]          rope_stream_done_progress;
  logic rope_stream_l1_req_valid;
  logic [1:0] rope_stream_saturations;
  logic [11:0] numeric_command_q;
  always_ff @(posedge clk_i or negedge local_reset_n[0]) begin
    if(!local_reset_n[0]) numeric_command_q<=0;
    else if(task_valid_i&&task_ready_o) numeric_command_q<=command_id_i;
  end
  logic                 rope_stream_l1_req_write;
  logic [20:0]          rope_stream_l1_req_addr;
  logic [63:0]          rope_stream_l1_req_wdata;
  logic [7:0]           rope_stream_l1_req_wstrb;
  logic rope_stream_l1_rsp_ready;
  logic                 qact_stream_task_ready, qact_stream_done_valid;
  logic [7:0]           qact_stream_done_status;
  logic [47:0]          qact_stream_done_fault_addr;
  logic [63:0]          qact_stream_done_progress;
  logic qact_stream_l1_req_valid;
  logic                 qact_stream_l1_req_write;
  logic [20:0]          qact_stream_l1_req_addr;
  logic [63:0]          qact_stream_l1_req_wdata;
  logic [7:0]           qact_stream_l1_req_wstrb;
  logic qact_stream_l1_rsp_ready;

  logic                 argmax_stream_task_ready, argmax_stream_done_valid;
  logic [7:0]           argmax_stream_done_status;
  logic [47:0]          argmax_stream_done_fault_addr;
  logic [63:0]          argmax_stream_done_progress;
  logic                 argmax_stream_l1_req_valid;

  logic                 argmax_stream_l1_req_write;
  logic [20:0]          argmax_stream_l1_req_addr;
  logic [63:0]          argmax_stream_l1_req_wdata;
  logic [7:0]           argmax_stream_l1_req_wstrb;

  logic                 argmax_stream_l1_rsp_ready;

  logic                 quant_stream_task_ready, quant_stream_done_valid;
  logic [7:0]           quant_stream_done_status;
  logic [47:0]          quant_stream_done_fault_addr;
  logic [63:0]          quant_stream_done_progress;
  logic                 quant_stream_l1_req_valid;

  logic                 quant_stream_l1_req_write;
  logic [20:0]          quant_stream_l1_req_addr;
  logic [63:0]          quant_stream_l1_req_wdata;
  logic [7:0]           quant_stream_l1_req_wstrb;

  logic                 quant_stream_l1_rsp_ready;


  logic                 qact_lut_read_valid;
  logic [7:0]           qact_lut_index0, qact_lut_index1;
  logic [7:0]           qact_lut_index2, qact_lut_index3;
  logic [7:0]           qact_lut_index4, qact_lut_index5;
  logic [7:0]           qact_lut_index6, qact_lut_index7;

  logic                 fp32_task_ready;
  logic                 fp32_done_valid;
  logic [7:0]           fp32_done_status;
  logic [47:0]          fp32_done_fault_addr;
  logic [63:0]          fp32_done_progress;
  logic                 fp32_l1_req_valid;

  logic                 fp32_l1_req_write;
  logic [20:0]          fp32_l1_req_addr;
  logic [63:0]          fp32_l1_req_wdata;
  logic [7:0]           fp32_l1_req_wstrb;

  logic                 fp32_l1_rsp_ready;


  logic                 sum_task_ready;
  logic                 sum_done_valid;
  logic [7:0]           sum_done_status;
  logic [47:0]          sum_done_fault_addr;
  logic [63:0]          sum_done_progress;
  logic                 sum_l1_req_valid;

  logic                 sum_l1_req_write;
  logic [20:0]          sum_l1_req_addr;
  logic [63:0]          sum_l1_req_wdata;
  logic [7:0]           sum_l1_req_wstrb;

  logic                 sum_l1_rsp_ready;

  logic                 hsum_task_ready, hsum_done_valid;
  logic [7:0]           hsum_done_status;
  logic [47:0]          hsum_done_fault_addr;
  logic [63:0]          hsum_done_progress;
  logic hsum_l1_req_valid;
  logic                 hsum_l1_req_write;
  logic [20:0]          hsum_l1_req_addr;
  logic [63:0]          hsum_l1_req_wdata;
  logic [7:0]           hsum_l1_req_wstrb;
  logic hsum_l1_rsp_ready;

  logic hsum_fma0_req_valid;
  logic hsum_fma1_req_valid;
  logic [63:0]          hsum_fma0_req_a, hsum_fma0_req_b, hsum_fma0_req_c;
  logic [63:0]          hsum_fma1_req_a, hsum_fma1_req_b, hsum_fma1_req_c;
  logic [22:0]          hsum_fma0_req_tag, hsum_fma1_req_tag;
  logic hsum_fma0_rsp_ready;
  logic hsum_fma1_rsp_ready;

  logic                 mac_task_ready;
  logic                 mac_done_valid;
  logic [7:0]           mac_done_status;
  logic [47:0]          mac_done_fault_addr;
  logic [63:0]          mac_done_progress;
  logic                 mac_l1_req_valid;

  logic                 mac_l1_req_write;
  logic [20:0]          mac_l1_req_addr;
  logic [63:0]          mac_l1_req_wdata;
  logic [7:0]           mac_l1_req_wstrb;

  logic                 mac_l1_rsp_ready;


  logic                 mixed_task_ready, mixed_done_valid;
  logic [7:0]           mixed_done_status;
  logic [47:0]          mixed_done_fault_addr;
  logic [63:0]          mixed_done_progress;
  logic mixed_l1_req_valid;
  logic                 mixed_l1_req_write;
  logic [20:0]          mixed_l1_req_addr;
  logic [63:0]          mixed_l1_req_wdata;
  logic [7:0]           mixed_l1_req_wstrb;
  logic mixed_l1_rsp_ready;

  logic mixed_l1_write_req_valid;
  logic [20:0]          mixed_l1_write_req_addr;
  logic [63:0]          mixed_l1_write_req_wdata;
  logic [7:0]           mixed_l1_write_req_wstrb;
  logic mixed_l1_write_rsp_ready;

  logic mixed_fma0_req_valid;
  logic mixed_fma1_req_valid;
  logic [63:0]          mixed_fma0_req_a, mixed_fma0_req_b, mixed_fma0_req_c;
  logic [63:0]          mixed_fma1_req_a, mixed_fma1_req_b, mixed_fma1_req_c;
  logic                 mixed_fma0_req_a_i32, mixed_fma1_req_a_i32;
  logic [4:0]           mixed_fma0_req_fraction_bits;
  logic [4:0]           mixed_fma1_req_fraction_bits;
  logic [22:0]          mixed_fma0_req_tag, mixed_fma1_req_tag;
  logic mixed_fma0_rsp_ready;
  logic mixed_fma1_rsp_ready;

  logic                 dynamic_task_ready, dynamic_done_valid;
  logic [7:0]           dynamic_done_status;
  logic [47:0]          dynamic_done_fault_addr;
  logic [63:0]          dynamic_done_progress;
  logic dynamic_l1_req_valid;
  logic                 dynamic_l1_req_write;
  logic [20:0]          dynamic_l1_req_addr;
  logic [63:0]          dynamic_l1_req_wdata;
  logic [7:0]           dynamic_l1_req_wstrb;
  logic dynamic_l1_rsp_ready;

  logic                 online_task_ready, online_done_valid;
  logic [7:0] online_fma_req_valid;
  logic [511:0]         online_fma_req_a, online_fma_req_b, online_fma_req_c;
  logic [47:0]          online_fma_req_tag;
  logic [7:0] online_fma_rsp_ready;

  logic online_math_req_valid;
  logic [3:0]           online_math_operation;
  logic [31:0]          online_math_operand0, online_math_operand1;
  logic online_math_rsp_ready;

  logic dynamic_math_req_valid;
  logic [3:0]           dynamic_math_operation;
  logic [31:0]          dynamic_math_operand0, dynamic_math_operand1;
  logic dynamic_math_rsp_ready;

  logic [7:0]           online_done_status;
  logic [47:0]          online_done_fault_addr;
  logic [63:0]          online_done_progress;
  logic online_l1_req_valid;
  logic                 online_l1_req_write;
  logic [20:0]          online_l1_req_addr;
  logic [63:0]          online_l1_req_wdata;
  logic [7:0]           online_l1_req_wstrb;
  logic online_l1_rsp_ready;

  logic dynamic_fma0_req_valid;
  logic dynamic_fma1_req_valid;
  logic [31:0]          dynamic_fma0_req_a, dynamic_fma0_req_b;
  logic [31:0]          dynamic_fma0_req_c;
  logic [31:0]          dynamic_fma1_req_a, dynamic_fma1_req_b;
  logic [31:0]          dynamic_fma1_req_c;
  logic [22:0]          dynamic_fma0_req_tag, dynamic_fma1_req_tag;
  logic dynamic_fma0_rsp_ready;
  logic dynamic_fma1_rsp_ready;

  logic                 rms_task_ready, rms_done_valid;
  logic [7:0]           rms_done_status;
  logic [47:0]          rms_done_fault_addr;
  logic [63:0]          rms_done_progress;
  logic rms_l1_req_valid;
  logic                 rms_l1_req_write;
  logic [20:0]          rms_l1_req_addr;
  logic [63:0]          rms_l1_req_wdata;
  logic [7:0]           rms_l1_req_wstrb;
  logic rms_l1_rsp_ready;
  logic rms_math_req_valid;
  logic [3:0]           rms_math_operation;
  logic [31:0]          rms_math_operand0, rms_math_operand1;
  logic rms_math_rsp_ready;

  logic fp32_add0_req_valid;
  logic fp32_add1_req_valid;
  logic [31:0]          fp32_add0_req_lhs, fp32_add0_req_rhs;
  logic [31:0]          fp32_add1_req_lhs, fp32_add1_req_rhs;
  logic [21:0]          fp32_add0_req_tag, fp32_add1_req_tag;
  logic fp32_add0_rsp_ready;
  logic fp32_add1_rsp_ready;

  logic mac_fma0_req_valid;
  logic mac_fma1_req_valid;
  logic [31:0]          mac_fma0_req_a, mac_fma0_req_b, mac_fma0_req_c;
  logic [31:0]          mac_fma1_req_a, mac_fma1_req_b, mac_fma1_req_c;
  logic                 mac_fma0_req_a_i32, mac_fma1_req_a_i32;
  logic [22:0]          mac_fma0_req_tag, mac_fma1_req_tag;
  logic mac_fma0_rsp_ready;
  logic mac_fma1_rsp_ready;

  logic sum_pair_req_valid;
  logic [31:0]          sum_pair_req_lhs, sum_pair_req_rhs;
  logic [4:0]           sum_pair_req_tag;
  logic sum_pair_rsp_ready;

  logic sum_accum_req_valid;
  logic [31:0]          sum_accum_req_lhs, sum_accum_req_rhs;
  logic [2:0]           sum_accum_req_tag;
  logic sum_accum_rsp_ready;

  // Complex descriptor ABI 在字节 0xaf 之后结束；仅缓存实际校验和执行的 1632 位。

  // Descriptor checks are captured in the existing route-to-validate stage.
  // Grouping them keeps the following launch cycle to a shallow selection
  // without inserting another issue cycle.

  wire unused_command_id = ^command_id_i;

  complex_task_router_req_t task_router_req;
  complex_task_router_rsp_t task_router_rsp;
  assign task_router_req.argmax_stream_done_fault_addr = argmax_stream_done_fault_addr; assign task_router_req.argmax_stream_done_progress = argmax_stream_done_progress; assign task_router_req.argmax_stream_done_status = argmax_stream_done_status;
  assign task_router_req.argmax_stream_done_valid = argmax_stream_done_valid; assign task_router_req.argmax_stream_task_ready = argmax_stream_task_ready; assign task_router_req.controller_done_fault_addr = legacy_path_rsp.controller_done_fault_addr;
  assign task_router_req.controller_done_progress = legacy_path_rsp.controller_done_progress; assign task_router_req.controller_done_status = legacy_path_rsp.controller_done_status; assign task_router_req.controller_done_valid = legacy_path_rsp.controller_done_valid;
  assign task_router_req.controller_l1_req_addr = legacy_path_rsp.controller_l1_req_addr; assign task_router_req.controller_l1_req_valid = legacy_path_rsp.controller_l1_req_valid; assign task_router_req.controller_l1_req_wdata = legacy_path_rsp.controller_l1_req_wdata;
  assign task_router_req.controller_l1_req_write = legacy_path_rsp.controller_l1_req_write; assign task_router_req.controller_l1_req_wstrb = legacy_path_rsp.controller_l1_req_wstrb; assign task_router_req.controller_l1_rsp_ready = legacy_path_rsp.controller_l1_rsp_ready;
  assign task_router_req.controller_task_ready = legacy_path_rsp.controller_task_ready; assign task_router_req.desc_i = desc_i; assign task_router_req.done_ready_i = done_ready_i;
  assign task_router_req.dynamic_done_fault_addr = dynamic_done_fault_addr; assign task_router_req.dynamic_done_progress = dynamic_done_progress; assign task_router_req.dynamic_done_status = dynamic_done_status;
  assign task_router_req.dynamic_done_valid = dynamic_done_valid; assign task_router_req.dynamic_task_ready = dynamic_task_ready; assign task_router_req.fp32_done_fault_addr = fp32_done_fault_addr;
  assign task_router_req.fp32_done_progress = fp32_done_progress; assign task_router_req.fp32_done_status = fp32_done_status; assign task_router_req.fp32_done_valid = fp32_done_valid;
  assign task_router_req.fp32_task_ready = fp32_task_ready; assign task_router_req.hsum_done_fault_addr = hsum_done_fault_addr; assign task_router_req.hsum_done_progress = hsum_done_progress;
  assign task_router_req.hsum_done_status = hsum_done_status; assign task_router_req.hsum_done_valid = hsum_done_valid; assign task_router_req.hsum_task_ready = hsum_task_ready;
  assign task_router_req.mac_done_fault_addr = mac_done_fault_addr; assign task_router_req.mac_done_progress = mac_done_progress; assign task_router_req.mac_done_status = mac_done_status;
  assign task_router_req.mac_done_valid = mac_done_valid; assign task_router_req.mac_task_ready = mac_task_ready; assign task_router_req.mixed_done_fault_addr = mixed_done_fault_addr;
  assign task_router_req.mixed_done_progress = mixed_done_progress; assign task_router_req.mixed_done_status = mixed_done_status; assign task_router_req.mixed_done_valid = mixed_done_valid;
  assign task_router_req.mixed_task_ready = mixed_task_ready; assign task_router_req.online_done_fault_addr = online_done_fault_addr; assign task_router_req.online_done_progress = online_done_progress;
  assign task_router_req.online_done_status = online_done_status; assign task_router_req.online_done_valid = online_done_valid; assign task_router_req.online_task_ready = online_task_ready;
  assign task_router_req.opcode_i = opcode_i; assign task_router_req.qact_lut_cache_params_addr = legacy_path_rsp.qact_lut_cache_params_addr; assign task_router_req.qact_lut_cache_valid = legacy_path_rsp.qact_lut_cache_valid;
  assign task_router_req.qact_stream_done_fault_addr = qact_stream_done_fault_addr; assign task_router_req.qact_stream_done_progress = qact_stream_done_progress; assign task_router_req.qact_stream_done_status = qact_stream_done_status;
  assign task_router_req.qact_stream_done_valid = qact_stream_done_valid; assign task_router_req.qact_stream_task_ready = qact_stream_task_ready; assign task_router_req.quant_stream_done_fault_addr = quant_stream_done_fault_addr;
  assign task_router_req.quant_stream_done_progress = quant_stream_done_progress; assign task_router_req.quant_stream_done_status = quant_stream_done_status; assign task_router_req.quant_stream_done_valid = quant_stream_done_valid;
  assign task_router_req.quant_stream_task_ready = quant_stream_task_ready; assign task_router_req.rms_done_fault_addr = rms_done_fault_addr; assign task_router_req.rms_done_progress = rms_done_progress;
  assign task_router_req.rms_done_status = rms_done_status; assign task_router_req.rms_done_valid = rms_done_valid; assign task_router_req.rms_task_ready = rms_task_ready;
  assign task_router_req.rope_stream_done_fault_addr = rope_stream_done_fault_addr; assign task_router_req.rope_stream_done_progress = rope_stream_done_progress; assign task_router_req.rope_stream_done_status = rope_stream_done_status;
  assign task_router_req.rope_stream_done_valid = rope_stream_done_valid; assign task_router_req.rope_stream_task_ready = rope_stream_task_ready; assign task_router_req.sum_done_fault_addr = sum_done_fault_addr;
  assign task_router_req.sum_done_progress = sum_done_progress; assign task_router_req.sum_done_status = sum_done_status; assign task_router_req.sum_done_valid = sum_done_valid;
  assign task_router_req.sum_task_ready = sum_task_ready; assign task_router_req.task_valid_i = task_valid_i && reset_ready;
   assign done_fault_addr_o = task_router_rsp.done_fault_addr_o; assign done_progress_o = task_router_rsp.done_progress_o;
  assign done_status_o = task_router_rsp.done_status_o; assign done_valid_o = task_router_rsp.done_valid_o;

   assign task_ready_o = task_router_rsp.task_ready_o && reset_ready;
  npu_complex_task_router #(
    .ENABLE_FP32_REQUANT_STREAM(ENABLE_FP32_REQUANT_STREAM),
    .ENABLE_LEGACY_SLOW_CONTROLLER(ENABLE_LEGACY_SLOW_CONTROLLER),
    .ENABLE_QWEN_NORM_ONLY_CONTROLLER(ENABLE_QWEN_NORM_ONLY_CONTROLLER),
    .ENABLE_GENERIC_SUM_STREAMS(ENABLE_GENERIC_SUM_STREAMS),
    .ENABLE_MIXED_FMA_STREAM(ENABLE_MIXED_FMA_STREAM),
    .ENABLE_FP16_MIXED_PIPELINE(ENABLE_FP16_MIXED_PIPELINE)
  ) u_task_router (.clk_i, .reset_n(local_reset_n[0]), .req_i(task_router_req), .rsp_o(task_router_rsp));
  complex_l1_fabric_req_t l1_fabric_req;
  complex_l1_fabric_rsp_t l1_fabric_rsp;
  assign l1_fabric_req.argmax_stream_l1_req_addr = argmax_stream_l1_req_addr; assign l1_fabric_req.argmax_stream_l1_req_valid = argmax_stream_l1_req_valid; assign l1_fabric_req.argmax_stream_l1_req_wdata = argmax_stream_l1_req_wdata;
  assign l1_fabric_req.argmax_stream_l1_req_write = argmax_stream_l1_req_write; assign l1_fabric_req.argmax_stream_l1_req_wstrb = argmax_stream_l1_req_wstrb; assign l1_fabric_req.argmax_stream_l1_rsp_ready = argmax_stream_l1_rsp_ready;
  assign l1_fabric_req.dynamic_l1_req_addr = dynamic_l1_req_addr; assign l1_fabric_req.dynamic_l1_req_valid = dynamic_l1_req_valid; assign l1_fabric_req.dynamic_l1_req_wdata = dynamic_l1_req_wdata;
  assign l1_fabric_req.dynamic_l1_req_write = dynamic_l1_req_write; assign l1_fabric_req.dynamic_l1_req_wstrb = dynamic_l1_req_wstrb; assign l1_fabric_req.dynamic_l1_rsp_ready = dynamic_l1_rsp_ready;
  assign l1_fabric_req.dynamic_rms_q = task_router_rsp.dynamic_rms_q; assign l1_fabric_req.dynamic_selected_q = task_router_rsp.dynamic_selected_q; assign l1_fabric_req.fp32_l1_req_addr = fp32_l1_req_addr;
  assign l1_fabric_req.fp32_l1_req_valid = fp32_l1_req_valid; assign l1_fabric_req.fp32_l1_req_wdata = fp32_l1_req_wdata; assign l1_fabric_req.fp32_l1_req_write = fp32_l1_req_write;
  assign l1_fabric_req.fp32_l1_req_wstrb = fp32_l1_req_wstrb; assign l1_fabric_req.fp32_l1_rsp_ready = fp32_l1_rsp_ready; assign l1_fabric_req.fp32_selected_q = task_router_rsp.fp32_selected_q;
  assign l1_fabric_req.hsum_l1_req_addr = hsum_l1_req_addr; assign l1_fabric_req.hsum_l1_req_valid = hsum_l1_req_valid; assign l1_fabric_req.hsum_l1_req_wdata = hsum_l1_req_wdata;
  assign l1_fabric_req.hsum_l1_req_write = hsum_l1_req_write; assign l1_fabric_req.hsum_l1_req_wstrb = hsum_l1_req_wstrb; assign l1_fabric_req.hsum_l1_rsp_ready = hsum_l1_rsp_ready;
  assign l1_fabric_req.l1_req_ready_i = l1_req_ready_i; assign l1_fabric_req.l1_rsp_rdata_i = l1_rsp_rdata_i; assign l1_fabric_req.l1_rsp_status_i = l1_rsp_status_i;
  assign l1_fabric_req.l1_rsp_valid_i = l1_rsp_valid_i; assign l1_fabric_req.l1_write_req_ready_i = l1_write_req_ready_i; assign l1_fabric_req.l1_write_rsp_status_i = l1_write_rsp_status_i;
  assign l1_fabric_req.l1_write_rsp_valid_i = l1_write_rsp_valid_i; assign l1_fabric_req.mac_l1_req_addr = mac_l1_req_addr; assign l1_fabric_req.mac_l1_req_valid = mac_l1_req_valid;
  assign l1_fabric_req.mac_l1_req_wdata = mac_l1_req_wdata; assign l1_fabric_req.mac_l1_req_write = mac_l1_req_write; assign l1_fabric_req.mac_l1_req_wstrb = mac_l1_req_wstrb;
  assign l1_fabric_req.mac_l1_rsp_ready = mac_l1_rsp_ready; assign l1_fabric_req.mac_selected_q = task_router_rsp.mac_selected_q; assign l1_fabric_req.mixed_l1_req_addr = mixed_l1_req_addr;
  assign l1_fabric_req.mixed_l1_req_valid = mixed_l1_req_valid; assign l1_fabric_req.mixed_l1_req_wdata = mixed_l1_req_wdata; assign l1_fabric_req.mixed_l1_req_write = mixed_l1_req_write;
  assign l1_fabric_req.mixed_l1_req_wstrb = mixed_l1_req_wstrb; assign l1_fabric_req.mixed_l1_rsp_ready = mixed_l1_rsp_ready; assign l1_fabric_req.mixed_l1_write_req_addr = mixed_l1_write_req_addr;
  assign l1_fabric_req.mixed_l1_write_req_valid = mixed_l1_write_req_valid; assign l1_fabric_req.mixed_l1_write_req_wdata = mixed_l1_write_req_wdata; assign l1_fabric_req.mixed_l1_write_req_wstrb = mixed_l1_write_req_wstrb;
  assign l1_fabric_req.mixed_l1_write_rsp_ready = mixed_l1_write_rsp_ready; assign l1_fabric_req.mixed_selected_q = task_router_rsp.mixed_selected_q; assign l1_fabric_req.online_l1_req_addr = online_l1_req_addr;
  assign l1_fabric_req.online_l1_req_valid = online_l1_req_valid; assign l1_fabric_req.online_l1_req_wdata = online_l1_req_wdata; assign l1_fabric_req.online_l1_req_write = online_l1_req_write;
  assign l1_fabric_req.online_l1_req_wstrb = online_l1_req_wstrb; assign l1_fabric_req.online_l1_rsp_ready = online_l1_rsp_ready; assign l1_fabric_req.online_selected_q = task_router_rsp.online_selected_q;
  assign l1_fabric_req.qact_stream_l1_req_addr = qact_stream_l1_req_addr; assign l1_fabric_req.qact_stream_l1_req_valid = qact_stream_l1_req_valid; assign l1_fabric_req.qact_stream_l1_req_wdata = qact_stream_l1_req_wdata;
  assign l1_fabric_req.qact_stream_l1_req_write = qact_stream_l1_req_write; assign l1_fabric_req.qact_stream_l1_req_wstrb = qact_stream_l1_req_wstrb; assign l1_fabric_req.qact_stream_l1_rsp_ready = qact_stream_l1_rsp_ready;
  assign l1_fabric_req.quant_stream_l1_req_addr = quant_stream_l1_req_addr; assign l1_fabric_req.quant_stream_l1_req_valid = quant_stream_l1_req_valid; assign l1_fabric_req.quant_stream_l1_req_wdata = quant_stream_l1_req_wdata;
  assign l1_fabric_req.quant_stream_l1_req_write = quant_stream_l1_req_write; assign l1_fabric_req.quant_stream_l1_req_wstrb = quant_stream_l1_req_wstrb; assign l1_fabric_req.quant_stream_l1_rsp_ready = quant_stream_l1_rsp_ready;
  assign l1_fabric_req.rms_l1_req_addr = rms_l1_req_addr; assign l1_fabric_req.rms_l1_req_valid = rms_l1_req_valid; assign l1_fabric_req.rms_l1_req_wdata = rms_l1_req_wdata;
  assign l1_fabric_req.rms_l1_req_write = rms_l1_req_write; assign l1_fabric_req.rms_l1_req_wstrb = rms_l1_req_wstrb; assign l1_fabric_req.rms_l1_rsp_ready = rms_l1_rsp_ready;
  assign l1_fabric_req.rope_stream_l1_req_addr = rope_stream_l1_req_addr; assign l1_fabric_req.rope_stream_l1_req_valid = rope_stream_l1_req_valid; assign l1_fabric_req.rope_stream_l1_req_wdata = rope_stream_l1_req_wdata;
  assign l1_fabric_req.rope_stream_l1_req_write = rope_stream_l1_req_write; assign l1_fabric_req.rope_stream_l1_req_wstrb = rope_stream_l1_req_wstrb; assign l1_fabric_req.rope_stream_l1_rsp_ready = rope_stream_l1_rsp_ready;
  assign l1_fabric_req.slow_l1_req_addr = task_router_rsp.slow_l1_req_addr; assign l1_fabric_req.slow_l1_req_valid = task_router_rsp.slow_l1_req_valid; assign l1_fabric_req.slow_l1_req_wdata = task_router_rsp.slow_l1_req_wdata;
  assign l1_fabric_req.slow_l1_req_write = task_router_rsp.slow_l1_req_write; assign l1_fabric_req.slow_l1_req_wstrb = task_router_rsp.slow_l1_req_wstrb; assign l1_fabric_req.slow_l1_rsp_ready = task_router_rsp.slow_l1_rsp_ready;
  assign l1_fabric_req.stream_argmax_q = task_router_rsp.stream_argmax_q; assign l1_fabric_req.stream_qact_q = task_router_rsp.stream_qact_q; assign l1_fabric_req.stream_quant_q = task_router_rsp.stream_quant_q;
  assign l1_fabric_req.stream_selected_q = task_router_rsp.stream_selected_q; assign l1_fabric_req.sum_fp16_q = task_router_rsp.sum_fp16_q; assign l1_fabric_req.sum_l1_req_addr = sum_l1_req_addr;
  assign l1_fabric_req.sum_l1_req_valid = sum_l1_req_valid; assign l1_fabric_req.sum_l1_req_wdata = sum_l1_req_wdata; assign l1_fabric_req.sum_l1_req_write = sum_l1_req_write;
  assign l1_fabric_req.sum_l1_req_wstrb = sum_l1_req_wstrb; assign l1_fabric_req.sum_l1_rsp_ready = sum_l1_rsp_ready; assign l1_fabric_req.sum_selected_q = task_router_rsp.sum_selected_q;
  assign l1_fabric_req.task_active_q = task_router_rsp.task_active_q;

   assign l1_req_addr_o = l1_fabric_rsp.l1_req_addr_o; assign l1_req_valid_o = l1_fabric_rsp.l1_req_valid_o;
  assign l1_req_wdata_o = l1_fabric_rsp.l1_req_wdata_o; assign l1_req_write_o = l1_fabric_rsp.l1_req_write_o; assign l1_req_wstrb_o = l1_fabric_rsp.l1_req_wstrb_o;
  assign l1_rsp_ready_o = l1_fabric_rsp.l1_rsp_ready_o; assign l1_write_req_addr_o = l1_fabric_rsp.l1_write_req_addr_o; assign l1_write_req_valid_o = l1_fabric_rsp.l1_write_req_valid_o;
  assign l1_write_req_wdata_o = l1_fabric_rsp.l1_write_req_wdata_o; assign l1_write_req_wstrb_o = l1_fabric_rsp.l1_write_req_wstrb_o; assign l1_write_rsp_ready_o = l1_fabric_rsp.l1_write_rsp_ready_o;

  assign write_intent_addr_o = l1_fabric_rsp.write_intent_addr_o; assign write_intent_o = l1_fabric_rsp.write_intent_o;
  npu_complex_l1_fabric u_l1_fabric (.clk_i, .reset_n(local_reset_n[1]), .req_i(l1_fabric_req), .rsp_o(l1_fabric_rsp));
  complex_arithmetic_fabric_req_t arithmetic_fabric_req;
  complex_arithmetic_fabric_rsp_t arithmetic_fabric_rsp;
  assign arithmetic_fabric_req.datapath_math_req_ready = legacy_path_rsp.datapath_math_req_ready; assign arithmetic_fabric_req.datapath_math_rsp_result = legacy_path_rsp.datapath_math_rsp_result; assign arithmetic_fabric_req.datapath_math_rsp_valid = legacy_path_rsp.datapath_math_rsp_valid;
  assign arithmetic_fabric_req.dynamic_fma0_req_a = dynamic_fma0_req_a; assign arithmetic_fabric_req.dynamic_fma0_req_b = dynamic_fma0_req_b; assign arithmetic_fabric_req.dynamic_fma0_req_c = dynamic_fma0_req_c;
  assign arithmetic_fabric_req.dynamic_fma0_req_tag = dynamic_fma0_req_tag; assign arithmetic_fabric_req.dynamic_fma0_req_valid = dynamic_fma0_req_valid; assign arithmetic_fabric_req.dynamic_fma0_rsp_ready = dynamic_fma0_rsp_ready;
  assign arithmetic_fabric_req.dynamic_fma1_req_a = dynamic_fma1_req_a; assign arithmetic_fabric_req.dynamic_fma1_req_b = dynamic_fma1_req_b; assign arithmetic_fabric_req.dynamic_fma1_req_c = dynamic_fma1_req_c;
  assign arithmetic_fabric_req.dynamic_fma1_req_tag = dynamic_fma1_req_tag; assign arithmetic_fabric_req.dynamic_fma1_req_valid = dynamic_fma1_req_valid; assign arithmetic_fabric_req.dynamic_fma1_rsp_ready = dynamic_fma1_rsp_ready;
  assign arithmetic_fabric_req.dynamic_math_operand0 = dynamic_math_operand0; assign arithmetic_fabric_req.dynamic_math_operand1 = dynamic_math_operand1; assign arithmetic_fabric_req.dynamic_math_operation = dynamic_math_operation;
  assign arithmetic_fabric_req.dynamic_math_req_valid = dynamic_math_req_valid; assign arithmetic_fabric_req.dynamic_math_rsp_ready = dynamic_math_rsp_ready; assign arithmetic_fabric_req.dynamic_rms_q = task_router_rsp.dynamic_rms_q;
  assign arithmetic_fabric_req.dynamic_selected_q = task_router_rsp.dynamic_selected_q; assign arithmetic_fabric_req.fp32_add0_req_lhs = fp32_add0_req_lhs; assign arithmetic_fabric_req.fp32_add0_req_rhs = fp32_add0_req_rhs;
  assign arithmetic_fabric_req.fp32_add0_req_tag = fp32_add0_req_tag; assign arithmetic_fabric_req.fp32_add0_req_valid = fp32_add0_req_valid; assign arithmetic_fabric_req.fp32_add0_rsp_ready = fp32_add0_rsp_ready;
  assign arithmetic_fabric_req.fp32_add1_req_lhs = fp32_add1_req_lhs; assign arithmetic_fabric_req.fp32_add1_req_rhs = fp32_add1_req_rhs; assign arithmetic_fabric_req.fp32_add1_req_tag = fp32_add1_req_tag;
  assign arithmetic_fabric_req.fp32_add1_req_valid = fp32_add1_req_valid; assign arithmetic_fabric_req.fp32_add1_rsp_ready = fp32_add1_rsp_ready; assign arithmetic_fabric_req.fp32_selected_q = task_router_rsp.fp32_selected_q;
  assign arithmetic_fabric_req.fp_alu_operand0 = legacy_path_rsp.fp_alu_operand0; assign arithmetic_fabric_req.fp_alu_operand1 = legacy_path_rsp.fp_alu_operand1; assign arithmetic_fabric_req.fp_alu_operation = legacy_path_rsp.fp_alu_operation;
  assign arithmetic_fabric_req.fp_alu_req_valid = legacy_path_rsp.fp_alu_req_valid; assign arithmetic_fabric_req.fp_alu_rsp_ready = legacy_path_rsp.fp_alu_rsp_ready; assign arithmetic_fabric_req.hsum_fma0_req_a = hsum_fma0_req_a;
  assign arithmetic_fabric_req.hsum_fma0_req_b = hsum_fma0_req_b; assign arithmetic_fabric_req.hsum_fma0_req_c = hsum_fma0_req_c; assign arithmetic_fabric_req.hsum_fma0_req_tag = hsum_fma0_req_tag;
  assign arithmetic_fabric_req.hsum_fma0_req_valid = hsum_fma0_req_valid; assign arithmetic_fabric_req.hsum_fma0_rsp_ready = hsum_fma0_rsp_ready; assign arithmetic_fabric_req.hsum_fma1_req_a = hsum_fma1_req_a;
  assign arithmetic_fabric_req.hsum_fma1_req_b = hsum_fma1_req_b; assign arithmetic_fabric_req.hsum_fma1_req_c = hsum_fma1_req_c; assign arithmetic_fabric_req.hsum_fma1_req_tag = hsum_fma1_req_tag;
  assign arithmetic_fabric_req.hsum_fma1_req_valid = hsum_fma1_req_valid; assign arithmetic_fabric_req.hsum_fma1_rsp_ready = hsum_fma1_rsp_ready; assign arithmetic_fabric_req.mac_fma0_req_a = mac_fma0_req_a;
  assign arithmetic_fabric_req.mac_fma0_req_a_i32 = mac_fma0_req_a_i32; assign arithmetic_fabric_req.mac_fma0_req_b = mac_fma0_req_b; assign arithmetic_fabric_req.mac_fma0_req_c = mac_fma0_req_c;
  assign arithmetic_fabric_req.mac_fma0_req_tag = mac_fma0_req_tag; assign arithmetic_fabric_req.mac_fma0_req_valid = mac_fma0_req_valid; assign arithmetic_fabric_req.mac_fma0_rsp_ready = mac_fma0_rsp_ready;
  assign arithmetic_fabric_req.mac_fma1_req_a = mac_fma1_req_a; assign arithmetic_fabric_req.mac_fma1_req_a_i32 = mac_fma1_req_a_i32; assign arithmetic_fabric_req.mac_fma1_req_b = mac_fma1_req_b;
  assign arithmetic_fabric_req.mac_fma1_req_c = mac_fma1_req_c; assign arithmetic_fabric_req.mac_fma1_req_tag = mac_fma1_req_tag; assign arithmetic_fabric_req.mac_fma1_req_valid = mac_fma1_req_valid;
  assign arithmetic_fabric_req.mac_fma1_rsp_ready = mac_fma1_rsp_ready; assign arithmetic_fabric_req.mac_selected_q = task_router_rsp.mac_selected_q; assign arithmetic_fabric_req.math_operand0 = legacy_path_rsp.math_operand0;
  assign arithmetic_fabric_req.math_operand1 = legacy_path_rsp.math_operand1; assign arithmetic_fabric_req.math_operation = legacy_path_rsp.math_operation; assign arithmetic_fabric_req.math_req_valid = legacy_path_rsp.math_req_valid;
  assign arithmetic_fabric_req.math_rsp_ready = legacy_path_rsp.math_rsp_ready; assign arithmetic_fabric_req.mixed_fma0_req_a = mixed_fma0_req_a; assign arithmetic_fabric_req.mixed_fma0_req_a_i32 = mixed_fma0_req_a_i32;
  assign arithmetic_fabric_req.mixed_fma0_req_b = mixed_fma0_req_b; assign arithmetic_fabric_req.mixed_fma0_req_c = mixed_fma0_req_c; assign arithmetic_fabric_req.mixed_fma0_req_fraction_bits = mixed_fma0_req_fraction_bits;
  assign arithmetic_fabric_req.mixed_fma0_req_tag = mixed_fma0_req_tag; assign arithmetic_fabric_req.mixed_fma0_req_valid = mixed_fma0_req_valid; assign arithmetic_fabric_req.mixed_fma0_rsp_ready = mixed_fma0_rsp_ready;
  assign arithmetic_fabric_req.mixed_fma1_req_a = mixed_fma1_req_a; assign arithmetic_fabric_req.mixed_fma1_req_a_i32 = mixed_fma1_req_a_i32; assign arithmetic_fabric_req.mixed_fma1_req_b = mixed_fma1_req_b;
  assign arithmetic_fabric_req.mixed_fma1_req_c = mixed_fma1_req_c; assign arithmetic_fabric_req.mixed_fma1_req_fraction_bits = mixed_fma1_req_fraction_bits; assign arithmetic_fabric_req.mixed_fma1_req_tag = mixed_fma1_req_tag;
  assign arithmetic_fabric_req.mixed_fma1_req_valid = mixed_fma1_req_valid; assign arithmetic_fabric_req.mixed_fma1_rsp_ready = mixed_fma1_rsp_ready; assign arithmetic_fabric_req.mixed_fp16_q = task_router_rsp.mixed_fp16_q;
  assign arithmetic_fabric_req.mixed_selected_q = task_router_rsp.mixed_selected_q; assign arithmetic_fabric_req.online_fma_req_a = online_fma_req_a; assign arithmetic_fabric_req.online_fma_req_b = online_fma_req_b;
  assign arithmetic_fabric_req.online_fma_req_c = online_fma_req_c; assign arithmetic_fabric_req.online_fma_req_tag = online_fma_req_tag; assign arithmetic_fabric_req.online_fma_req_valid = online_fma_req_valid;
  assign arithmetic_fabric_req.online_fma_rsp_ready = online_fma_rsp_ready; assign arithmetic_fabric_req.online_math_operand0 = online_math_operand0; assign arithmetic_fabric_req.online_math_operand1 = online_math_operand1;
  assign arithmetic_fabric_req.online_math_operation = online_math_operation; assign arithmetic_fabric_req.online_math_req_valid = online_math_req_valid; assign arithmetic_fabric_req.online_math_rsp_ready = online_math_rsp_ready;
  assign arithmetic_fabric_req.online_selected_q = task_router_rsp.online_selected_q; assign arithmetic_fabric_req.rms_math_operand0 = rms_math_operand0; assign arithmetic_fabric_req.rms_math_operand1 = rms_math_operand1;
  assign arithmetic_fabric_req.rms_math_operation = rms_math_operation; assign arithmetic_fabric_req.rms_math_req_valid = rms_math_req_valid; assign arithmetic_fabric_req.rms_math_rsp_ready = rms_math_rsp_ready;
  assign arithmetic_fabric_req.stream_selected_q = task_router_rsp.stream_selected_q; assign arithmetic_fabric_req.sum_accum_req_lhs = sum_accum_req_lhs; assign arithmetic_fabric_req.sum_accum_req_rhs = sum_accum_req_rhs;
  assign arithmetic_fabric_req.sum_accum_req_tag = sum_accum_req_tag; assign arithmetic_fabric_req.sum_accum_req_valid = sum_accum_req_valid; assign arithmetic_fabric_req.sum_accum_rsp_ready = sum_accum_rsp_ready;
  assign arithmetic_fabric_req.sum_fp16_q = task_router_rsp.sum_fp16_q; assign arithmetic_fabric_req.sum_pair_req_lhs = sum_pair_req_lhs; assign arithmetic_fabric_req.sum_pair_req_rhs = sum_pair_req_rhs;
  assign arithmetic_fabric_req.sum_pair_req_tag = sum_pair_req_tag; assign arithmetic_fabric_req.sum_pair_req_valid = sum_pair_req_valid; assign arithmetic_fabric_req.sum_pair_rsp_ready = sum_pair_rsp_ready;
  assign arithmetic_fabric_req.sum_selected_q = task_router_rsp.sum_selected_q; assign arithmetic_fabric_req.task_active_q = task_router_rsp.task_active_q;

  npu_complex_arithmetic_fabric #(
    .ONLINE_LANES(ONLINE_LANES),
    .NATIVE_FMA_FAST_PATH(NATIVE_FMA_FAST_PATH),
    .ENABLE_FP16_MIXED_PIPELINE(ENABLE_FP16_MIXED_PIPELINE)
  ) u_arithmetic_fabric (.clk_i, .reset_n(local_reset_n[2]), .req_i(arithmetic_fabric_req), .rsp_o(arithmetic_fabric_rsp));
  complex_legacy_path_req_t legacy_path_req;
  complex_legacy_path_rsp_t legacy_path_rsp;
  assign legacy_path_req.controller_task_valid = task_router_rsp.controller_task_valid; assign legacy_path_req.datapath_math_operand0 = arithmetic_fabric_rsp.datapath_math_operand0; assign legacy_path_req.datapath_math_operand1 = arithmetic_fabric_rsp.datapath_math_operand1;
  assign legacy_path_req.datapath_math_operation = arithmetic_fabric_rsp.datapath_math_operation; assign legacy_path_req.datapath_math_req_valid = arithmetic_fabric_rsp.datapath_math_req_valid; assign legacy_path_req.datapath_math_rsp_ready = arithmetic_fabric_rsp.datapath_math_rsp_ready;
  assign legacy_path_req.desc_route_q = task_router_rsp.desc_route_q; assign legacy_path_req.done_ready_i = done_ready_i; assign legacy_path_req.external_write_hazard_i = external_write_hazard_i;
  assign legacy_path_req.fp_alu_req_ready = arithmetic_fabric_rsp.fp_alu_req_ready; assign legacy_path_req.fp_alu_rsp_result = arithmetic_fabric_rsp.fp_alu_rsp_result; assign legacy_path_req.fp_alu_rsp_valid = arithmetic_fabric_rsp.fp_alu_rsp_valid;
  assign legacy_path_req.math_req_ready = arithmetic_fabric_rsp.math_req_ready; assign legacy_path_req.math_rsp_result = arithmetic_fabric_rsp.math_rsp_result; assign legacy_path_req.math_rsp_valid = arithmetic_fabric_rsp.math_rsp_valid;
  assign legacy_path_req.opcode_route_q = task_router_rsp.opcode_route_q; assign legacy_path_req.qact_lut_index0 = qact_lut_index0; assign legacy_path_req.qact_lut_index1 = qact_lut_index1;
  assign legacy_path_req.qact_lut_index2 = qact_lut_index2; assign legacy_path_req.qact_lut_index3 = qact_lut_index3; assign legacy_path_req.qact_lut_index4 = qact_lut_index4;
  assign legacy_path_req.qact_lut_index5 = qact_lut_index5; assign legacy_path_req.qact_lut_index6 = qact_lut_index6; assign legacy_path_req.qact_lut_index7 = qact_lut_index7;
  assign legacy_path_req.qact_lut_read_valid = qact_lut_read_valid; assign legacy_path_req.slow_l1_req_ready = l1_fabric_rsp.slow_l1_req_ready; assign legacy_path_req.slow_l1_rsp_rdata = l1_fabric_rsp.slow_l1_rsp_rdata;
  assign legacy_path_req.slow_l1_rsp_status = l1_fabric_rsp.slow_l1_rsp_status; assign legacy_path_req.slow_l1_rsp_valid = l1_fabric_rsp.slow_l1_rsp_valid; assign legacy_path_req.slow_task_start = task_router_rsp.slow_task_start;
  assign legacy_path_req.stream_selected_q = task_router_rsp.stream_selected_q; assign legacy_path_req.task_active_q = task_router_rsp.task_active_q;

  always_comb begin
    numeric_event_o='0;
    numeric_event_o.engine=4'd4;
    numeric_event_o.command_id=numeric_command_q;
    numeric_event_o.saturations={3'd0,rope_stream_saturations}+
        {3'd0,legacy_path_rsp.rope_saturations};
  end

  npu_complex_legacy_path #(
    .ENABLE_LEGACY_SLOW_CONTROLLER(ENABLE_LEGACY_SLOW_CONTROLLER),
    .ENABLE_QWEN_NORM_ONLY_CONTROLLER(ENABLE_QWEN_NORM_ONLY_CONTROLLER),
    .ENABLE_GENERIC_SOFTMAX_STAT(ENABLE_GENERIC_SOFTMAX_STAT)
  ) u_legacy_path (.clk_i, .reset_n(local_reset_n[3]), .req_i(legacy_path_req), .rsp_o(legacy_path_rsp));

  npu_complex_rope_stream u_rope_stream (
    .clk_i(clk_i),
    .reset_n(local_reset_n[4]),
    .task_valid_i(task_router_rsp.stream_task_valid && !task_router_rsp.stream_qact_q && !task_router_rsp.stream_argmax_q &&
                  !task_router_rsp.stream_quant_q),
    .task_ready_o(rope_stream_task_ready),
    .src0_base_i(task_router_rsp.launch_src0_base_q),
    .src1_base_i(task_router_rsp.launch_src1_base_q),
    .dst_base_i(task_router_rsp.launch_dst_base_q),
    .row_stride_i(task_router_rsp.launch_row_stride_q),
    .length_i(task_router_rsp.launch_length_q),
    .rows_i(task_router_rsp.launch_rows_q),
    .done_valid_o(rope_stream_done_valid),
    .done_ready_i(task_router_rsp.task_active_q && task_router_rsp.stream_selected_q &&
                  !task_router_rsp.stream_qact_q && !task_router_rsp.stream_argmax_q && !task_router_rsp.stream_quant_q &&
                  done_ready_i),
    .done_status_o(rope_stream_done_status),
    .done_fault_addr_o(rope_stream_done_fault_addr),
    .done_progress_o(rope_stream_done_progress),
    .numeric_saturations_o(rope_stream_saturations),
    .write_intent_o(),
    .write_intent_addr_o(),
    .l1_req_valid_o(rope_stream_l1_req_valid),
    .l1_req_ready_i(l1_fabric_rsp.rope_stream_l1_req_ready),
    .l1_req_write_o(rope_stream_l1_req_write),
    .l1_req_addr_o(rope_stream_l1_req_addr),
    .l1_req_wdata_o(rope_stream_l1_req_wdata),
    .l1_req_wstrb_o(rope_stream_l1_req_wstrb),
    .l1_rsp_valid_i(l1_fabric_rsp.rope_stream_l1_rsp_valid),
    .l1_rsp_ready_o(rope_stream_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_fabric_rsp.stream_l1_rsp_rdata),
    .l1_rsp_status_i(l1_fabric_rsp.stream_l1_rsp_status)
  );

  npu_complex_int8_lut_stream u_qact_lut_stream (
    .clk_i(clk_i),
    .reset_n(local_reset_n[5]),
    .task_valid_i(task_router_rsp.stream_task_valid && task_router_rsp.stream_qact_q && !task_router_rsp.stream_argmax_q &&
                  !task_router_rsp.stream_quant_q),
    .task_ready_o(qact_stream_task_ready),
    .desc_valid_i(task_router_rsp.launch_desc_valid_q),
    .src_base_i(task_router_rsp.launch_src0_base_q),
    .dst_base_i(task_router_rsp.launch_dst_base_q),
    .length_i(task_router_rsp.launch_length_q),
    .done_valid_o(qact_stream_done_valid),
    .done_ready_i(task_router_rsp.task_active_q && task_router_rsp.stream_selected_q &&
                  task_router_rsp.stream_qact_q && !task_router_rsp.stream_argmax_q && !task_router_rsp.stream_quant_q &&
                  done_ready_i),
    .done_status_o(qact_stream_done_status),
    .done_fault_addr_o(qact_stream_done_fault_addr),
    .done_progress_o(qact_stream_done_progress),
    .write_intent_o(),
    .write_intent_addr_o(),
    .lut_read_valid_o(qact_lut_read_valid),
    .lut_index0_o(qact_lut_index0), .lut_value0_i(legacy_path_rsp.qact_lut_value0),
    .lut_index1_o(qact_lut_index1), .lut_value1_i(legacy_path_rsp.qact_lut_value1),
    .lut_index2_o(qact_lut_index2), .lut_value2_i(legacy_path_rsp.qact_lut_value2),
    .lut_index3_o(qact_lut_index3), .lut_value3_i(legacy_path_rsp.qact_lut_value3),
    .lut_index4_o(qact_lut_index4), .lut_value4_i(legacy_path_rsp.qact_lut_value4),
    .lut_index5_o(qact_lut_index5), .lut_value5_i(legacy_path_rsp.qact_lut_value5),
    .lut_index6_o(qact_lut_index6), .lut_value6_i(legacy_path_rsp.qact_lut_value6),
    .lut_index7_o(qact_lut_index7), .lut_value7_i(legacy_path_rsp.qact_lut_value7),
    .l1_req_valid_o(qact_stream_l1_req_valid),
    .l1_req_ready_i(l1_fabric_rsp.qact_stream_l1_req_ready),
    .l1_req_write_o(qact_stream_l1_req_write),
    .l1_req_addr_o(qact_stream_l1_req_addr),
    .l1_req_wdata_o(qact_stream_l1_req_wdata),
    .l1_req_wstrb_o(qact_stream_l1_req_wstrb),
    .l1_rsp_valid_i(l1_fabric_rsp.qact_stream_l1_rsp_valid),
    .l1_rsp_ready_o(qact_stream_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_fabric_rsp.stream_l1_rsp_rdata),
    .l1_rsp_status_i(l1_fabric_rsp.stream_l1_rsp_status)
  );

  npu_complex_integer_argmax_stream u_integer_argmax_stream (
    .clk_i(clk_i),
    .reset_n(local_reset_n[6]),
    .task_valid_i(task_router_rsp.stream_task_valid && task_router_rsp.stream_argmax_q && !task_router_rsp.stream_quant_q),
    .task_ready_o(argmax_stream_task_ready),
    .desc_valid_i(task_router_rsp.launch_desc_valid_q),
    .src_base_i(task_router_rsp.launch_src0_base_q),
    .dst_base_i(task_router_rsp.launch_dst_base_q),
    .length_i(task_router_rsp.launch_length_q),
    .input_int16_i(task_router_rsp.launch_src0_dtype_q==NPU_DTYPE_INT16),
    .slice_role_i(task_router_rsp.launch_slice_role_q),
    .done_valid_o(argmax_stream_done_valid),
    .done_ready_i(task_router_rsp.task_active_q && task_router_rsp.stream_selected_q &&
                  task_router_rsp.stream_argmax_q && !task_router_rsp.stream_quant_q && done_ready_i),
    .done_status_o(argmax_stream_done_status),
    .done_fault_addr_o(argmax_stream_done_fault_addr),
    .done_progress_o(argmax_stream_done_progress),
    .write_intent_o(),
    .write_intent_addr_o(),
    .l1_req_valid_o(argmax_stream_l1_req_valid),
    .l1_req_ready_i(l1_fabric_rsp.argmax_stream_l1_req_ready),
    .l1_req_write_o(argmax_stream_l1_req_write),
    .l1_req_addr_o(argmax_stream_l1_req_addr),
    .l1_req_wdata_o(argmax_stream_l1_req_wdata),
    .l1_req_wstrb_o(argmax_stream_l1_req_wstrb),
    .l1_rsp_valid_i(l1_fabric_rsp.argmax_stream_l1_rsp_valid),
    .l1_rsp_ready_o(argmax_stream_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_fabric_rsp.stream_l1_rsp_rdata),
    .l1_rsp_status_i(l1_fabric_rsp.stream_l1_rsp_status)
  );

  npu_complex_quant_stream u_quant_stream (
    .clk_i(clk_i),
    .reset_n(local_reset_n[7]),
    .task_valid_i(task_router_rsp.stream_task_valid && task_router_rsp.stream_quant_q),
    .task_ready_o(quant_stream_task_ready),
    .desc_valid_i(task_router_rsp.launch_desc_valid_q),
    .opcode_i(task_router_rsp.launch_quant_opcode_q),
    .src0_dtype_i(task_router_rsp.launch_src0_dtype_q),
    .src1_dtype_i(task_router_rsp.launch_src1_dtype_q),
    .dst_dtype_i(task_router_rsp.launch_dst_dtype_q),
    .src0_base_i(task_router_rsp.launch_src0_base_q),
    .src1_base_i(task_router_rsp.launch_src1_base_q),
    .dst_base_i(task_router_rsp.launch_dst_base_q),
    .qparams_base_i(task_router_rsp.launch_quant_qparams_base_q),
    .length_i(task_router_rsp.launch_length_q),
    .done_valid_o(quant_stream_done_valid),
    .done_ready_i(task_router_rsp.task_active_q && task_router_rsp.stream_selected_q && task_router_rsp.stream_quant_q &&
                  done_ready_i),
    .done_status_o(quant_stream_done_status),
    .done_fault_addr_o(quant_stream_done_fault_addr),
    .done_progress_o(quant_stream_done_progress),
    .write_intent_o(),
    .write_intent_addr_o(),
    .l1_req_valid_o(quant_stream_l1_req_valid),
    .l1_req_ready_i(l1_fabric_rsp.quant_stream_l1_req_ready),
    .l1_req_write_o(quant_stream_l1_req_write),
    .l1_req_addr_o(quant_stream_l1_req_addr),
    .l1_req_wdata_o(quant_stream_l1_req_wdata),
    .l1_req_wstrb_o(quant_stream_l1_req_wstrb),
    .l1_rsp_valid_i(l1_fabric_rsp.quant_stream_l1_rsp_valid),
    .l1_rsp_ready_o(quant_stream_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_fabric_rsp.stream_l1_rsp_rdata),
    .l1_rsp_status_i(l1_fabric_rsp.stream_l1_rsp_status)
  );

  // 独立 ADD stream 永远未被选中，FP32 ADD 已由 mixed FMA 处理。
  // 保留内部路由位布局；未使用客户端口固定为空闲值，不实例化重复算术通路。
  assign fp32_task_ready = 1'b1;
  assign fp32_done_valid = '0;
  assign fp32_done_status = '0;
  assign fp32_done_fault_addr = '0;
  assign fp32_done_progress = '0;

  assign fp32_l1_req_valid = '0;
  assign fp32_l1_req_write = '0;
  assign fp32_l1_req_addr = '0;
  assign fp32_l1_req_wdata = '0;
  assign fp32_l1_req_wstrb = '0;
  assign fp32_l1_rsp_ready = '0;
  assign fp32_add0_req_valid = '0;
  assign fp32_add0_req_lhs = '0;
  assign fp32_add0_req_rhs = '0;
  assign fp32_add0_req_tag = '0;
  assign fp32_add0_rsp_ready = '0;
  assign fp32_add1_req_valid = '0;
  assign fp32_add1_req_lhs = '0;
  assign fp32_add1_req_rhs = '0;
  assign fp32_add1_req_tag = '0;
  assign fp32_add1_rsp_ready = '0;

  npu_complex_fp32_mac_stream u_fp32_mac_stream (
    .clk_i(clk_i),
    .reset_n(local_reset_n[8]),
    .task_valid_i(task_router_rsp.mac_task_valid),
    .task_ready_o(mac_task_ready),
    .desc_valid_i(task_router_rsp.launch_desc_valid_q),
    .src0_base_i(task_router_rsp.launch_src0_base_q),
    .src1_base_i(task_router_rsp.launch_src1_base_q),
    .row_scale_base_i(task_router_rsp.launch_src2_base_q),
    .dst_base_i(task_router_rsp.launch_dst_base_q),
    .row_stride_i(task_router_rsp.launch_row_stride_q),
    .src1_row_stride_i(task_router_rsp.launch_src1_stride_q),
    .length_i(task_router_rsp.launch_length_q),
    .rows_i(task_router_rsp.launch_rows_q),
    .src0_i32_i(task_router_rsp.launch_mac_i32_q),
    .row_scale_enable_i(task_router_rsp.launch_mac_row_scale_q),
    .reduce_rows_i(task_router_rsp.launch_reduce_mac_q),
    .dst_zero_i(task_router_rsp.launch_mac_dst_zero_q),
    .done_valid_o(mac_done_valid),
    .done_ready_i(task_router_rsp.task_active_q && task_router_rsp.mac_selected_q && done_ready_i),
    .done_status_o(mac_done_status),
    .done_fault_addr_o(mac_done_fault_addr),
    .done_progress_o(mac_done_progress),
    .write_intent_o(),
    .write_intent_addr_o(),
    .l1_req_valid_o(mac_l1_req_valid),
    .l1_req_ready_i(l1_fabric_rsp.mac_l1_req_ready),
    .l1_req_write_o(mac_l1_req_write),
    .l1_req_addr_o(mac_l1_req_addr),
    .l1_req_wdata_o(mac_l1_req_wdata),
    .l1_req_wstrb_o(mac_l1_req_wstrb),
    .l1_rsp_valid_i(l1_fabric_rsp.mac_l1_rsp_valid),
    .l1_rsp_ready_o(mac_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_fabric_rsp.mac_l1_rsp_rdata),
    .l1_rsp_status_i(l1_fabric_rsp.mac_l1_rsp_status),
    .fma0_req_valid_o(mac_fma0_req_valid),
    .fma0_req_ready_i(arithmetic_fabric_rsp.mac_fma0_req_ready),
    .fma0_req_a_o(mac_fma0_req_a), .fma0_req_b_o(mac_fma0_req_b),
    .fma0_req_c_o(mac_fma0_req_c), .fma0_req_a_i32_o(mac_fma0_req_a_i32),
    .fma0_req_tag_o(mac_fma0_req_tag),
    .fma0_rsp_valid_i(arithmetic_fabric_rsp.mac_fma0_rsp_valid),
    .fma0_rsp_ready_o(mac_fma0_rsp_ready),
    .fma0_rsp_result_i(arithmetic_fabric_rsp.mac_fma0_rsp_result), .fma0_rsp_tag_i(arithmetic_fabric_rsp.mac_fma0_rsp_tag),
    .fma1_req_valid_o(mac_fma1_req_valid),
    .fma1_req_ready_i(arithmetic_fabric_rsp.mac_fma1_req_ready),
    .fma1_req_a_o(mac_fma1_req_a), .fma1_req_b_o(mac_fma1_req_b),
    .fma1_req_c_o(mac_fma1_req_c), .fma1_req_a_i32_o(mac_fma1_req_a_i32),
    .fma1_req_tag_o(mac_fma1_req_tag),
    .fma1_rsp_valid_i(arithmetic_fabric_rsp.mac_fma1_rsp_valid),
    .fma1_rsp_ready_o(mac_fma1_rsp_ready),
    .fma1_rsp_result_i(arithmetic_fabric_rsp.mac_fma1_rsp_result), .fma1_rsp_tag_i(arithmetic_fabric_rsp.mac_fma1_rsp_tag)
  );

  generate
  if (ENABLE_MIXED_FMA_STREAM) begin : g_mixed_fma_stream
  npu_complex_mixed_fma_stream u_mixed_fma_stream (
    .clk_i(clk_i), .reset_n(local_reset_n[9]),
    .task_valid_i(task_router_rsp.mixed_task_valid), .task_ready_o(mixed_task_ready),
    .desc_valid_i(task_router_rsp.launch_desc_valid_q), .fp16_i(task_router_rsp.mixed_fp16_q),
    .add_i(task_router_rsp.mixed_add_q),
    .convert_only_i(task_router_rsp.mixed_convert_only_q),
    .f2i_only_i(task_router_rsp.mixed_f2i_only_q),
    .input_fixed_i(task_router_rsp.mixed_input_fixed_q),
    .output_fixed_i(task_router_rsp.mixed_output_fixed_q),
    .input_fraction_bits_i(task_router_rsp.mixed_input_fraction_bits_q),
    .output_fraction_bits_i(task_router_rsp.mixed_output_fraction_bits_q),
    .src0_base_i(task_router_rsp.launch_src0_base_q),
    .src1_base_i(task_router_rsp.launch_src1_base_q), .dst_base_i(task_router_rsp.launch_dst_base_q),
    .row_stride_i(task_router_rsp.launch_row_stride_q), .length_i(task_router_rsp.launch_length_q),
    .rows_i(task_router_rsp.launch_rows_q), .done_valid_o(mixed_done_valid),
    .done_ready_i(task_router_rsp.task_active_q && task_router_rsp.mixed_selected_q && done_ready_i),
    .done_status_o(mixed_done_status),
    .done_fault_addr_o(mixed_done_fault_addr),
    .done_progress_o(mixed_done_progress),
    .write_intent_o(),
    .write_intent_addr_o(),
    .l1_req_valid_o(mixed_l1_req_valid), .l1_req_ready_i(l1_fabric_rsp.mixed_l1_req_ready),
    .l1_req_write_o(mixed_l1_req_write), .l1_req_addr_o(mixed_l1_req_addr),
    .l1_req_wdata_o(mixed_l1_req_wdata), .l1_req_wstrb_o(mixed_l1_req_wstrb),
    .l1_rsp_valid_i(l1_fabric_rsp.mixed_l1_rsp_valid), .l1_rsp_ready_o(mixed_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_fabric_rsp.mixed_l1_rsp_rdata), .l1_rsp_status_i(l1_fabric_rsp.mixed_l1_rsp_status),
    .l1_write_req_valid_o(mixed_l1_write_req_valid),
    .l1_write_req_ready_i(l1_fabric_rsp.mixed_l1_write_req_ready),
    .l1_write_req_addr_o(mixed_l1_write_req_addr),
    .l1_write_req_wdata_o(mixed_l1_write_req_wdata),
    .l1_write_req_wstrb_o(mixed_l1_write_req_wstrb),
    .l1_write_rsp_valid_i(l1_fabric_rsp.mixed_l1_write_rsp_valid),
    .l1_write_rsp_ready_o(mixed_l1_write_rsp_ready),
    .l1_write_rsp_status_i(l1_fabric_rsp.mixed_l1_write_rsp_status),
    .fma0_req_valid_o(mixed_fma0_req_valid),
    .fma0_req_ready_i(arithmetic_fabric_rsp.mixed_fma0_req_ready),
    .fma0_req_a_o(mixed_fma0_req_a), .fma0_req_b_o(mixed_fma0_req_b),
    .fma0_req_c_o(mixed_fma0_req_c),
    .fma0_req_a_i32_o(mixed_fma0_req_a_i32),
    .fma0_req_fraction_bits_o(mixed_fma0_req_fraction_bits),
    .fma0_req_tag_o(mixed_fma0_req_tag),
    .fma0_rsp_valid_i(arithmetic_fabric_rsp.mixed_fma0_rsp_valid),
    .fma0_rsp_ready_o(mixed_fma0_rsp_ready),
    .fma0_rsp_result_i(arithmetic_fabric_rsp.mixed_fma0_rsp_result),
    .fma0_rsp_tag_i(arithmetic_fabric_rsp.mixed_fma0_rsp_tag),
    .fma1_req_valid_o(mixed_fma1_req_valid),
    .fma1_req_ready_i(arithmetic_fabric_rsp.mixed_fma1_req_ready),
    .fma1_req_a_o(mixed_fma1_req_a), .fma1_req_b_o(mixed_fma1_req_b),
    .fma1_req_c_o(mixed_fma1_req_c),
    .fma1_req_a_i32_o(mixed_fma1_req_a_i32),
    .fma1_req_fraction_bits_o(mixed_fma1_req_fraction_bits),
    .fma1_req_tag_o(mixed_fma1_req_tag),
    .fma1_rsp_valid_i(arithmetic_fabric_rsp.mixed_fma1_rsp_valid),
    .fma1_rsp_ready_o(mixed_fma1_rsp_ready),
    .fma1_rsp_result_i(arithmetic_fabric_rsp.mixed_fma1_rsp_result),
    .fma1_rsp_tag_i(arithmetic_fabric_rsp.mixed_fma1_rsp_tag)
  );
  end else begin : g_no_mixed_fma_stream
    assign mixed_task_ready = 1'b0;
    assign mixed_done_valid = 1'b0;
    assign mixed_done_status = NPU_STATUS_ILLEGAL_OPCODE;
    assign mixed_done_fault_addr = 48'd0;
    assign mixed_done_progress = 64'd0;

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
    assign mixed_fma0_req_a = 64'd0;
    assign mixed_fma0_req_b = 64'd0;
    assign mixed_fma0_req_c = 64'd0;
    assign mixed_fma0_req_a_i32 = 1'b0;
    assign mixed_fma0_req_fraction_bits = 5'd0;
    assign mixed_fma0_req_tag = 23'd0;
    assign mixed_fma0_rsp_ready = 1'b0;
    assign mixed_fma1_req_valid = 1'b0;
    assign mixed_fma1_req_a = 64'd0;
    assign mixed_fma1_req_b = 64'd0;
    assign mixed_fma1_req_c = 64'd0;
    assign mixed_fma1_req_a_i32 = 1'b0;
    assign mixed_fma1_req_fraction_bits = 5'd0;
    assign mixed_fma1_req_tag = 23'd0;
    assign mixed_fma1_rsp_ready = 1'b0;
  end
  endgenerate

  if(ONLINE_LANES<8)begin:g_unused_online_lanes
    assign online_fma_req_valid[7:ONLINE_LANES]='0;
    assign online_fma_rsp_ready[7:ONLINE_LANES]='0;
    assign online_fma_req_a[511:ONLINE_LANES*64]='0;
    assign online_fma_req_b[511:ONLINE_LANES*64]='0;
    assign online_fma_req_c[511:ONLINE_LANES*64]='0;
    assign online_fma_req_tag[47:ONLINE_LANES*6]='0;
  end
  // All configured engine FMAs are available while this stream owns the Complex
  // engine. Reuse them as a matched-latency lane group instead of building a
  // second local set; keeping all lanes on the same result-FIFO path preserves
  // the vector's cycle alignment.
  npu_complex_online_softmax_pv #(.LANES(ONLINE_LANES),.EXTERNAL_FMA_MASK({ONLINE_LANES{1'b1}})) u_online_softmax_pv (
    .wide_req_valid_o(pv_read_valid_o),.wide_req_ready_i(pv_read_ready_i),
    .wide_req_addr_o(pv_read_addr_o),.wide_rsp_valid_i(pv_read_rsp_valid_i),
    .wide_rsp_ready_o(pv_read_rsp_ready_o),.wide_rsp_data_i(pv_read_rsp_data_i),
    .wide_rsp_status_i(pv_read_rsp_status_i),
    .clk_i(clk_i), .reset_n(local_reset_n[10]),
    .task_valid_i(task_router_rsp.online_task_valid), .task_ready_o(online_task_ready),
    .desc_valid_i(task_router_rsp.launch_desc_valid_q),
    .src0_base_i(task_router_rsp.launch_src0_base_q),
    .src1_base_i(task_router_rsp.launch_src1_base_q),
    .dst_base_i(task_router_rsp.launch_dst_base_q),
    .length_i(task_router_rsp.launch_length_q[7:0]),
    .valid_length_i(task_router_rsp.launch_online_valid_length_q),
    .stats_mode_i(task_router_rsp.launch_online_stats_mode_q),
    .int16_mode_i(task_router_rsp.launch_online_int16_q),
    .score_exponent_i(task_router_rsp.launch_online_score_exp_q),
    .value_exponent_i(task_router_rsp.launch_online_value_exp_q),
    .fma_req_valid_o(online_fma_req_valid[ONLINE_LANES-1:0]),
    .fma_req_ready_i(arithmetic_fabric_rsp.online_fma_req_ready[ONLINE_LANES-1:0]),
    .fma_req_a_o(online_fma_req_a[ONLINE_LANES*64-1:0]),
    .fma_req_b_o(online_fma_req_b[ONLINE_LANES*64-1:0]),
    .fma_req_c_o(online_fma_req_c[ONLINE_LANES*64-1:0]),
    .fma_req_tag_o(online_fma_req_tag[ONLINE_LANES*6-1:0]),
    .fma_rsp_valid_i(arithmetic_fabric_rsp.online_fma_rsp_valid[ONLINE_LANES-1:0]),
    .fma_rsp_ready_o(online_fma_rsp_ready[ONLINE_LANES-1:0]),
    .fma_rsp_result_i(arithmetic_fabric_rsp.online_fma_rsp_result[ONLINE_LANES*64-1:0]),
    .fma_rsp_tag_i(arithmetic_fabric_rsp.online_fma_rsp_tag[ONLINE_LANES*6-1:0]),
    .math_req_valid_o(online_math_req_valid),
    .math_req_ready_i(arithmetic_fabric_rsp.online_math_req_ready),
    .math_operation_o(online_math_operation),
    .math_operand0_o(online_math_operand0),
    .math_operand1_o(online_math_operand1),
    .math_rsp_valid_i(arithmetic_fabric_rsp.online_math_rsp_valid),
    .math_rsp_ready_o(online_math_rsp_ready),
    .math_result_i(arithmetic_fabric_rsp.online_math_result),
    .done_valid_o(online_done_valid),
    .done_ready_i(task_router_rsp.task_active_q && task_router_rsp.online_selected_q && done_ready_i),
    .done_status_o(online_done_status),
    .done_fault_addr_o(online_done_fault_addr),
    .done_progress_o(online_done_progress),
    .write_intent_o(),
    .write_intent_addr_o(),
    .l1_req_valid_o(online_l1_req_valid),
    .l1_req_ready_i(l1_fabric_rsp.online_l1_req_ready),
    .l1_req_write_o(online_l1_req_write),
    .l1_req_addr_o(online_l1_req_addr),
    .l1_req_wdata_o(online_l1_req_wdata),
    .l1_req_wstrb_o(online_l1_req_wstrb),
    .l1_rsp_valid_i(l1_fabric_rsp.online_l1_rsp_valid),
    .l1_rsp_ready_o(online_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_fabric_rsp.online_l1_rsp_rdata),
    .l1_rsp_status_i(l1_fabric_rsp.online_l1_rsp_status)
  );

  npu_complex_scaled_quant_streams #(.REUSE_SCALE_RECIPROCAL(REUSE_SCALE_RECIPROCAL)) u_dynamic_a8_stream (
    .fp32_requant_i(task_router_rsp.opcode_route_q==NPU_COMPLEX_FP32_REQUANTIZE),
    .compact_a_i(task_router_rsp.desc_route_q[16'h38*8+17]),
    .dst_dtype_i(task_router_rsp.launch_dst_dtype_q),
    .qparams_base_i(task_router_rsp.launch_quant_qparams_base_q),
    .clk_i(clk_i), .reset_n(local_reset_n[11]),
    .task_valid_i(task_router_rsp.dynamic_task_valid), .task_ready_o(dynamic_task_ready),
    .desc_valid_i(task_router_rsp.launch_desc_valid_q),
    .source_int8_i(task_router_rsp.launch_dynamic_source_int8_q),
    .src_base_i(task_router_rsp.launch_src0_base_q), .state_base_i(task_router_rsp.launch_src1_base_q),
    .dst_base_i(task_router_rsp.launch_dst_base_q), .length_i(task_router_rsp.launch_dynamic_length_q),
    .done_valid_o(dynamic_done_valid),
    .done_ready_i(task_router_rsp.task_active_q && task_router_rsp.dynamic_selected_q && !task_router_rsp.dynamic_rms_q &&
                  done_ready_i),
    .done_status_o(dynamic_done_status),
    .done_fault_addr_o(dynamic_done_fault_addr),
    .done_progress_o(dynamic_done_progress),
    .write_intent_o(),
    .write_intent_addr_o(),
    .l1_req_valid_o(dynamic_l1_req_valid),
    .l1_req_ready_i(l1_fabric_rsp.dynamic_l1_req_ready),
    .l1_req_write_o(dynamic_l1_req_write),
    .l1_req_addr_o(dynamic_l1_req_addr),
    .l1_req_wdata_o(dynamic_l1_req_wdata),
    .l1_req_wstrb_o(dynamic_l1_req_wstrb),
    .l1_rsp_valid_i(l1_fabric_rsp.dynamic_l1_rsp_valid),
    .l1_rsp_ready_o(dynamic_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_fabric_rsp.dynamic_l1_rsp_rdata),
    .l1_rsp_status_i(l1_fabric_rsp.dynamic_l1_rsp_status),
    .fma0_req_valid_o(dynamic_fma0_req_valid),
    .fma0_req_ready_i(arithmetic_fabric_rsp.dynamic_fma0_req_ready),
    .fma0_req_a_o(dynamic_fma0_req_a),
    .fma0_req_b_o(dynamic_fma0_req_b),
    .fma0_req_c_o(dynamic_fma0_req_c),
    .fma0_req_tag_o(dynamic_fma0_req_tag),
    .fma0_rsp_valid_i(arithmetic_fabric_rsp.dynamic_fma0_rsp_valid),
    .fma0_rsp_ready_o(dynamic_fma0_rsp_ready),
    .fma0_rsp_result_i(arithmetic_fabric_rsp.dynamic_fma0_rsp_result),
    .fma0_rsp_tag_i(arithmetic_fabric_rsp.dynamic_fma0_rsp_tag),
    .fma1_req_valid_o(dynamic_fma1_req_valid),
    .fma1_req_ready_i(arithmetic_fabric_rsp.dynamic_fma1_req_ready),
    .fma1_req_a_o(dynamic_fma1_req_a),
    .fma1_req_b_o(dynamic_fma1_req_b),
    .fma1_req_c_o(dynamic_fma1_req_c),
    .fma1_req_tag_o(dynamic_fma1_req_tag),
    .fma1_rsp_valid_i(arithmetic_fabric_rsp.dynamic_fma1_rsp_valid),
    .fma1_rsp_ready_o(dynamic_fma1_rsp_ready),
    .fma1_rsp_result_i(arithmetic_fabric_rsp.dynamic_fma1_rsp_result),
    .fma1_rsp_tag_i(arithmetic_fabric_rsp.dynamic_fma1_rsp_tag),
    .math_req_valid_o(dynamic_math_req_valid),
    .math_req_ready_i(arithmetic_fabric_rsp.dynamic_math_req_ready),
    .math_operation_o(dynamic_math_operation),
    .math_operand0_o(dynamic_math_operand0),
    .math_operand1_o(dynamic_math_operand1),
    .math_rsp_valid_i(arithmetic_fabric_rsp.dynamic_math_rsp_valid),
    .math_rsp_ready_o(dynamic_math_rsp_ready),
    .math_result_i(arithmetic_fabric_rsp.dynamic_math_result)
  );

  npu_complex_rms_a8_stream #(
    .CACHE_DEPTH(RMS_A8_CACHE_DEPTH)
  ) u_rms_a8_stream (
    .clk_i(clk_i), .reset_n(local_reset_n[12]),
    .task_valid_i(task_router_rsp.rms_task_valid), .task_ready_o(rms_task_ready),
    .desc_valid_i(task_router_rsp.launch_desc_valid_q),
    .src_base_i(task_router_rsp.launch_src0_base_q),
    .gamma_base_i(task_router_rsp.launch_src1_base_q),
    .state_base_i(task_router_rsp.launch_src2_base_q),
    .qparams_base_i(task_router_rsp.launch_qparams_base_q),
    .dst_base_i(task_router_rsp.launch_dst_base_q), .length_i(task_router_rsp.launch_dynamic_length_q),
    .done_valid_o(rms_done_valid),
    .done_ready_i(task_router_rsp.task_active_q && task_router_rsp.dynamic_selected_q && task_router_rsp.dynamic_rms_q &&
                  done_ready_i),
    .done_status_o(rms_done_status),
    .done_fault_addr_o(rms_done_fault_addr),
    .done_progress_o(rms_done_progress),
    .l1_req_valid_o(rms_l1_req_valid),
    .l1_req_ready_i(l1_fabric_rsp.rms_l1_req_ready),
    .l1_req_write_o(rms_l1_req_write),
    .l1_req_addr_o(rms_l1_req_addr),
    .l1_req_wdata_o(rms_l1_req_wdata),
    .l1_req_wstrb_o(rms_l1_req_wstrb),
    .l1_rsp_valid_i(l1_fabric_rsp.rms_l1_rsp_valid),
    .l1_rsp_ready_o(rms_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata_i),
    .l1_rsp_status_i(l1_rsp_status_i),
    .math_req_valid_o(rms_math_req_valid),
    .math_req_ready_i(arithmetic_fabric_rsp.rms_math_req_ready),
    .math_operation_o(rms_math_operation),
    .math_operand0_o(rms_math_operand0),
    .math_operand1_o(rms_math_operand1),
    .math_rsp_valid_i(arithmetic_fabric_rsp.rms_math_rsp_valid),
    .math_rsp_ready_o(rms_math_rsp_ready),
    .math_result_i(arithmetic_fabric_rsp.rms_math_result)
  );

  // 三种 SUM 格式共享事务身份；错误续片必须丢弃另一子通路的旧统计。
  // 不改变归约算术或 L1 吞吐，仅在命令启动/完成处维护模式。
  logic sum_slice_active_q;
  logic [1:0] sum_slice_mode_q;
  logic [2:0] sum_slice_role_q;
  wire [1:0] sum_launch_mode = task_router_rsp.launch_src0_dtype_q == NPU_DTYPE_INT16
      ? (task_router_rsp.launch_dst_dtype_q == NPU_DTYPE_INT32 ? 2'd2 : 2'd1) : 2'd0;
  wire sum_launch = (task_router_rsp.sum_task_valid && sum_task_ready) ||
      (task_router_rsp.hsum_task_valid && hsum_task_ready);
  wire sum_slice_reject = sum_launch && sum_slice_active_q &&
      sum_slice_mode_q != sum_launch_mode;
  always_ff @(posedge clk_i or negedge local_reset_n[0]) begin
    if (!local_reset_n[0]) begin sum_slice_active_q<=0;sum_slice_mode_q<=0;sum_slice_role_q<=0;end
    else begin
      if(sum_launch) begin
        sum_slice_mode_q<=sum_launch_mode;
        sum_slice_role_q<=task_router_rsp.launch_slice_role_q;
        if(sum_slice_reject) sum_slice_active_q<=0;
      end
      if(done_valid_o&&done_ready_i&&task_router_rsp.sum_selected_q)
        sum_slice_active_q<=done_status_o==NPU_STATUS_SUCCESS&&sum_slice_role_q==3'd1;
    end
  end

  npu_complex_fp32_sum_stream u_fp32_sum_stream (
    .clear_i(sum_slice_reject && sum_launch_mode != 0),
    .clk_i(clk_i),
    .reset_n(local_reset_n[13]),
    .task_valid_i(task_router_rsp.sum_task_valid),
    .task_ready_o(sum_task_ready),
    .desc_valid_i(task_router_rsp.launch_desc_valid_q && !sum_slice_reject),
    .src_base_i(task_router_rsp.launch_src0_base_q),
    .dst_base_i(task_router_rsp.launch_dst_base_q),
    .src_row_stride_i(task_router_rsp.launch_row_stride_q),
    .dst_row_stride_i(20'd8),
    .length_i(task_router_rsp.launch_length_q),
    .rows_i(task_router_rsp.launch_rows_q),
    .slice_role_i(task_router_rsp.launch_slice_role_q),
    .done_valid_o(sum_done_valid),
    .done_ready_i(task_router_rsp.task_active_q && task_router_rsp.sum_selected_q && !task_router_rsp.sum_fp16_q &&
                  done_ready_i),
    .done_status_o(sum_done_status),
    .done_fault_addr_o(sum_done_fault_addr),
    .done_progress_o(sum_done_progress),
    .write_intent_o(),
    .write_intent_addr_o(),
    .l1_req_valid_o(sum_l1_req_valid),
    .l1_req_ready_i(l1_fabric_rsp.sum_l1_req_ready),
    .l1_req_write_o(sum_l1_req_write),
    .l1_req_addr_o(sum_l1_req_addr),
    .l1_req_wdata_o(sum_l1_req_wdata),
    .l1_req_wstrb_o(sum_l1_req_wstrb),
    .l1_rsp_valid_i(l1_fabric_rsp.sum_l1_rsp_valid),
    .l1_rsp_ready_o(sum_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_fabric_rsp.sum_l1_rsp_rdata),
    .l1_rsp_status_i(l1_fabric_rsp.sum_l1_rsp_status),
    .pair_add_req_valid_o(sum_pair_req_valid),
    .pair_add_req_ready_i(arithmetic_fabric_rsp.sum_pair_req_ready),
    .pair_add_req_lhs_o(sum_pair_req_lhs),
    .pair_add_req_rhs_o(sum_pair_req_rhs),
    .pair_add_req_tag_o(sum_pair_req_tag),
    .pair_add_rsp_valid_i(arithmetic_fabric_rsp.sum_pair_rsp_valid),
    .pair_add_rsp_ready_o(sum_pair_rsp_ready),
    .pair_add_rsp_result_i(arithmetic_fabric_rsp.sum_pair_rsp_result),
    .pair_add_rsp_tag_i(arithmetic_fabric_rsp.sum_pair_rsp_tag),
    .accum_add_req_valid_o(sum_accum_req_valid),
    .accum_add_req_ready_i(arithmetic_fabric_rsp.sum_accum_req_ready),
    .accum_add_req_lhs_o(sum_accum_req_lhs),
    .accum_add_req_rhs_o(sum_accum_req_rhs),
    .accum_add_req_tag_o(sum_accum_req_tag),
    .accum_add_rsp_valid_i(arithmetic_fabric_rsp.sum_accum_rsp_valid),
    .accum_add_rsp_ready_o(sum_accum_rsp_ready),
    .accum_add_rsp_result_i(arithmetic_fabric_rsp.sum_accum_rsp_result),
    .accum_add_rsp_tag_i(arithmetic_fabric_rsp.sum_accum_rsp_tag)
  );

  npu_complex_fp16_sum_stream u_fp16_sum_stream (
    .clear_i(sum_slice_reject && sum_launch_mode == 0),
    .clk_i(clk_i), .reset_n(local_reset_n[14]),
    .wide_accum_i(task_router_rsp.launch_dst_dtype_q == NPU_DTYPE_INT32),
    .task_valid_i(task_router_rsp.hsum_task_valid), .task_ready_o(hsum_task_ready),
    .desc_valid_i(task_router_rsp.launch_desc_valid_q && !sum_slice_reject),
    .src_base_i(task_router_rsp.launch_src0_base_q), .dst_base_i(task_router_rsp.launch_dst_base_q),
    .src_row_stride_i(task_router_rsp.launch_row_stride_q), .dst_row_stride_i(20'd8),
    .length_i(task_router_rsp.launch_length_q), .rows_i(task_router_rsp.launch_rows_q),
    .slice_role_i(task_router_rsp.launch_slice_role_q), .done_valid_o(hsum_done_valid),
    .done_ready_i(task_router_rsp.task_active_q && task_router_rsp.sum_selected_q && task_router_rsp.sum_fp16_q &&
                  done_ready_i),
    .done_status_o(hsum_done_status),
    .done_fault_addr_o(hsum_done_fault_addr),
    .done_progress_o(hsum_done_progress),
    .write_intent_o(),
    .write_intent_addr_o(),
    .l1_req_valid_o(hsum_l1_req_valid), .l1_req_ready_i(l1_fabric_rsp.hsum_l1_req_ready),
    .l1_req_write_o(hsum_l1_req_write), .l1_req_addr_o(hsum_l1_req_addr),
    .l1_req_wdata_o(hsum_l1_req_wdata), .l1_req_wstrb_o(hsum_l1_req_wstrb),
    .l1_rsp_valid_i(l1_fabric_rsp.hsum_l1_rsp_valid), .l1_rsp_ready_o(hsum_l1_rsp_ready),
    .l1_rsp_rdata_i(l1_rsp_rdata_i), .l1_rsp_status_i(l1_rsp_status_i),
    .fma0_req_valid_o(hsum_fma0_req_valid),
    .fma0_req_ready_i(arithmetic_fabric_rsp.hsum_fma0_req_ready),
    .fma0_req_a_o(hsum_fma0_req_a), .fma0_req_b_o(hsum_fma0_req_b),
    .fma0_req_c_o(hsum_fma0_req_c), .fma0_req_tag_o(hsum_fma0_req_tag),
    .fma0_rsp_valid_i(arithmetic_fabric_rsp.hsum_fma0_rsp_valid),
    .fma0_rsp_ready_o(hsum_fma0_rsp_ready),
    .fma0_rsp_result_i(arithmetic_fabric_rsp.hsum_fma0_rsp_result),
    .fma0_rsp_tag_i(arithmetic_fabric_rsp.hsum_fma0_rsp_tag),
    .fma1_req_valid_o(hsum_fma1_req_valid),
    .fma1_req_ready_i(arithmetic_fabric_rsp.hsum_fma1_req_ready),
    .fma1_req_a_o(hsum_fma1_req_a), .fma1_req_b_o(hsum_fma1_req_b),
    .fma1_req_c_o(hsum_fma1_req_c), .fma1_req_tag_o(hsum_fma1_req_tag),
    .fma1_rsp_valid_i(arithmetic_fabric_rsp.hsum_fma1_rsp_valid),
    .fma1_rsp_ready_o(hsum_fma1_rsp_ready),
    .fma1_rsp_result_i(arithmetic_fabric_rsp.hsum_fma1_rsp_result),
    .fma1_rsp_tag_i(arithmetic_fabric_rsp.hsum_fma1_rsp_tag)
  );

endmodule
