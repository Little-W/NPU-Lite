// 任务快照、route/validate/launch 流水、执行所有权与完成选择。保留原请求优先级、流水级和回压传播。
module npu_complex_task_router #(
  parameter bit ENABLE_LEGACY_SLOW_CONTROLLER = 1'b1,
  parameter bit ENABLE_QWEN_NORM_ONLY_CONTROLLER = 1'b0,
  parameter bit ENABLE_FP32_REQUANT_STREAM=1'b1,
  parameter bit ENABLE_GENERIC_SUM_STREAMS = 1'b1,
  parameter bit ENABLE_MIXED_FMA_STREAM = 1'b1,
  parameter bit ENABLE_FP16_MIXED_PIPELINE = 1'b1
) (
  input  wire clk_i,   // 时钟
  input  wire reset_n, // 低有效异步复位
  input  wire npu_complex_engine_partition_pkg::complex_task_router_req_t req_i, // 任务路由请求聚合输入
  output wire npu_complex_engine_partition_pkg::complex_task_router_rsp_t rsp_o  // 任务路由响应聚合输出
);
  import npu_engine_pkg::*;
  import npu_complex_engine_partition_pkg::*;
  logic [47:0] argmax_stream_done_fault_addr ;
  logic [63:0] argmax_stream_done_progress ;
  logic [7:0] argmax_stream_done_status ;
  logic  argmax_stream_done_valid ;
  logic  argmax_stream_task_ready ;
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
  logic [2047:0] desc_i ;
  logic [1631:0] desc_route_q ;
  logic [47:0] done_fault_addr_o ;
  logic [63:0] done_progress_o ;
  logic  done_ready_i ;
  logic [7:0] done_status_o ;
  logic  done_valid_o ;
  logic [47:0] dynamic_done_fault_addr ;
  logic [63:0] dynamic_done_progress ;
  logic [7:0] dynamic_done_status ;
  logic  dynamic_done_valid ;
  logic  dynamic_rms_q ;
  logic  dynamic_selected_q ;
  logic  dynamic_task_ready ;
  logic [47:0] fp32_done_fault_addr ;
  logic [63:0] fp32_done_progress ;
  logic [7:0] fp32_done_status ;
  logic  fp32_done_valid ;
  logic  fp32_selected_q ;
  logic  fp32_task_ready ;
  logic [47:0] hsum_done_fault_addr ;
  logic [63:0] hsum_done_progress ;
  logic [7:0] hsum_done_status ;
  logic  hsum_done_valid ;
  logic  hsum_task_ready ;
  logic  launch_desc_valid_q ;
  logic [20:0] launch_dst_base_q ;
  logic [1:0] launch_dst_dtype_q ;
  logic [12:0] launch_dynamic_length_q ;
  logic  launch_dynamic_source_int8_q ;
  logic [8:0] launch_length_q ;
  logic  launch_mac_dst_zero_q ;
  logic  launch_mac_i32_q ;
  logic  launch_mac_row_scale_q ;
  logic  launch_online_int16_q ;
  logic [3:0] launch_online_score_exp_q ;
  logic [1:0] launch_online_stats_mode_q ;
  logic [7:0] launch_online_valid_length_q ;
  logic [5:0] launch_online_value_exp_q ;
  logic  launch_q ;
  logic [20:0] launch_qparams_base_q ;
  logic [7:0] launch_quant_opcode_q ;
  logic [20:0] launch_quant_qparams_base_q ;
  logic  launch_reduce_mac_q ;
  logic [20:0] launch_row_stride_q ;
  logic [5:0] launch_rows_q ;
  logic [2:0] launch_slice_role_q ;
  logic [20:0] launch_src0_base_q ;
  logic [1:0] launch_src0_dtype_q ;
  logic [20:0] launch_src1_base_q ;
  logic [1:0] launch_src1_dtype_q ;
  logic [20:0] launch_src1_stride_q ;
  logic [20:0] launch_src2_base_q ;
  logic [47:0] mac_done_fault_addr ;
  logic [63:0] mac_done_progress ;
  logic [7:0] mac_done_status ;
  logic  mac_done_valid ;
  logic  mac_selected_q ;
  logic  mac_task_ready ;
  logic  mixed_add_q ;
  logic  mixed_convert_only_q ;
  logic [47:0] mixed_done_fault_addr ;
  logic [63:0] mixed_done_progress ;
  logic [7:0] mixed_done_status ;
  logic  mixed_done_valid ;
  logic  mixed_f2i_only_q ;
  logic  mixed_fp16_q ;
  logic  mixed_input_fixed_q ;
  logic [4:0] mixed_input_fraction_bits_q ;
  logic  mixed_output_fixed_q ;
  logic [4:0] mixed_output_fraction_bits_q ;
  logic  mixed_selected_q ;
  logic  mixed_task_ready ;
  logic [47:0] online_done_fault_addr ;
  logic [63:0] online_done_progress ;
  logic [7:0] online_done_status ;
  logic  online_done_valid ;
  logic  online_selected_q ;
  logic  online_task_ready ;
  logic [7:0] opcode_i ;
  logic [7:0] opcode_route_q ;
  logic [20:0] qact_lut_cache_params_addr ;
  logic  qact_lut_cache_valid ;
  logic [47:0] qact_stream_done_fault_addr ;
  logic [63:0] qact_stream_done_progress ;
  logic [7:0] qact_stream_done_status ;
  logic  qact_stream_done_valid ;
  logic  qact_stream_task_ready ;
  logic [47:0] quant_stream_done_fault_addr ;
  logic [63:0] quant_stream_done_progress ;
  logic [7:0] quant_stream_done_status ;
  logic  quant_stream_done_valid ;
  logic  quant_stream_task_ready ;
  logic [47:0] rms_done_fault_addr ;
  logic [63:0] rms_done_progress ;
  logic [7:0] rms_done_status ;
  logic  rms_done_valid ;
  logic  rms_task_ready ;
  logic [47:0] rope_stream_done_fault_addr ;
  logic [63:0] rope_stream_done_progress ;
  logic [7:0] rope_stream_done_status ;
  logic  rope_stream_done_valid ;
  logic  rope_stream_task_ready ;
  logic  route_pending_q ;
  logic [47:0] slow_done_fault_addr ;
  logic [63:0] slow_done_progress ;
  logic [7:0] slow_done_status ;
  logic  slow_done_valid ;
  logic [20:0] slow_l1_req_addr ;
  logic  slow_l1_req_valid ;
  logic [63:0] slow_l1_req_wdata ;
  logic  slow_l1_req_write ;
  logic [7:0] slow_l1_req_wstrb ;
  logic  slow_l1_rsp_ready ;
  logic  slow_task_ready ;
  logic  stream_argmax_q ;
  logic  stream_qact_q ;
  logic  stream_quant_q ;
  logic  stream_selected_q ;
  logic [47:0] sum_done_fault_addr ;
  logic [63:0] sum_done_progress ;
  logic [7:0] sum_done_status ;
  logic  sum_done_valid ;
  logic  sum_fp16_q ;
  logic  sum_selected_q ;
  logic  sum_task_ready ;
  logic  task_active_q ;
  logic  task_ready_o ;
  logic  task_valid_i ;
  logic  validate_pending_q ;
  // 局部寄存 4-bit 当前活跃客户端编号，消除 done 状态/故障地址/进度与 launch_ready 的 13 路串行优先级链。
  logic [3:0] active_client_id_q ;
  localparam logic [3:0] TC_SLOW    = 4'd0;
  localparam logic [3:0] TC_ROPE    = 4'd1;
  localparam logic [3:0] TC_QUANT   = 4'd2;
  localparam logic [3:0] TC_QACT    = 4'd3;
  localparam logic [3:0] TC_ARGMAX  = 4'd4;
  localparam logic [3:0] TC_FP32    = 4'd5;
  localparam logic [3:0] TC_SUM32   = 4'd6;
  localparam logic [3:0] TC_HSUM16  = 4'd7;
  localparam logic [3:0] TC_MAC     = 4'd8;
  localparam logic [3:0] TC_MIXED   = 4'd9;
  localparam logic [3:0] TC_DYNAMIC = 4'd10;
  localparam logic [3:0] TC_RMS     = 4'd11;
  localparam logic [3:0] TC_ONLINE  = 4'd12;
  assign argmax_stream_done_fault_addr = req_i.argmax_stream_done_fault_addr;
  assign argmax_stream_done_progress = req_i.argmax_stream_done_progress;
  assign argmax_stream_done_status = req_i.argmax_stream_done_status;
  assign argmax_stream_done_valid = req_i.argmax_stream_done_valid;
  assign argmax_stream_task_ready = req_i.argmax_stream_task_ready;
  assign controller_done_fault_addr = req_i.controller_done_fault_addr;
  assign controller_done_progress = req_i.controller_done_progress;
  assign controller_done_status = req_i.controller_done_status;
  assign controller_done_valid = req_i.controller_done_valid;
  assign controller_l1_req_addr = req_i.controller_l1_req_addr;
  assign controller_l1_req_valid = req_i.controller_l1_req_valid;
  assign controller_l1_req_wdata = req_i.controller_l1_req_wdata;
  assign controller_l1_req_write = req_i.controller_l1_req_write;
  assign controller_l1_req_wstrb = req_i.controller_l1_req_wstrb;
  assign controller_l1_rsp_ready = req_i.controller_l1_rsp_ready;
  assign controller_task_ready = req_i.controller_task_ready;
  assign desc_i = req_i.desc_i;
  assign done_ready_i = req_i.done_ready_i;
  assign dynamic_done_fault_addr = req_i.dynamic_done_fault_addr;
  assign dynamic_done_progress = req_i.dynamic_done_progress;
  assign dynamic_done_status = req_i.dynamic_done_status;
  assign dynamic_done_valid = req_i.dynamic_done_valid;
  assign dynamic_task_ready = req_i.dynamic_task_ready;
  assign fp32_done_fault_addr = req_i.fp32_done_fault_addr;
  assign fp32_done_progress = req_i.fp32_done_progress;
  assign fp32_done_status = req_i.fp32_done_status;
  assign fp32_done_valid = req_i.fp32_done_valid;
  assign fp32_task_ready = req_i.fp32_task_ready;
  assign hsum_done_fault_addr = req_i.hsum_done_fault_addr;
  assign hsum_done_progress = req_i.hsum_done_progress;
  assign hsum_done_status = req_i.hsum_done_status;
  assign hsum_done_valid = req_i.hsum_done_valid;
  assign hsum_task_ready = req_i.hsum_task_ready;
  assign mac_done_fault_addr = req_i.mac_done_fault_addr;
  assign mac_done_progress = req_i.mac_done_progress;
  assign mac_done_status = req_i.mac_done_status;
  assign mac_done_valid = req_i.mac_done_valid;
  assign mac_task_ready = req_i.mac_task_ready;
  assign mixed_done_fault_addr = req_i.mixed_done_fault_addr;
  assign mixed_done_progress = req_i.mixed_done_progress;
  assign mixed_done_status = req_i.mixed_done_status;
  assign mixed_done_valid = req_i.mixed_done_valid;
  assign mixed_task_ready = req_i.mixed_task_ready;
  assign online_done_fault_addr = req_i.online_done_fault_addr;
  assign online_done_progress = req_i.online_done_progress;
  assign online_done_status = req_i.online_done_status;
  assign online_done_valid = req_i.online_done_valid;
  assign online_task_ready = req_i.online_task_ready;
  assign opcode_i = req_i.opcode_i;
  assign qact_lut_cache_params_addr = req_i.qact_lut_cache_params_addr;
  assign qact_lut_cache_valid = req_i.qact_lut_cache_valid;
  assign qact_stream_done_fault_addr = req_i.qact_stream_done_fault_addr;
  assign qact_stream_done_progress = req_i.qact_stream_done_progress;
  assign qact_stream_done_status = req_i.qact_stream_done_status;
  assign qact_stream_done_valid = req_i.qact_stream_done_valid;
  assign qact_stream_task_ready = req_i.qact_stream_task_ready;
  assign quant_stream_done_fault_addr = req_i.quant_stream_done_fault_addr;
  assign quant_stream_done_progress = req_i.quant_stream_done_progress;
  assign quant_stream_done_status = req_i.quant_stream_done_status;
  assign quant_stream_done_valid = req_i.quant_stream_done_valid;
  assign quant_stream_task_ready = req_i.quant_stream_task_ready;
  assign rms_done_fault_addr = req_i.rms_done_fault_addr;
  assign rms_done_progress = req_i.rms_done_progress;
  assign rms_done_status = req_i.rms_done_status;
  assign rms_done_valid = req_i.rms_done_valid;
  assign rms_task_ready = req_i.rms_task_ready;
  assign rope_stream_done_fault_addr = req_i.rope_stream_done_fault_addr;
  assign rope_stream_done_progress = req_i.rope_stream_done_progress;
  assign rope_stream_done_status = req_i.rope_stream_done_status;
  assign rope_stream_done_valid = req_i.rope_stream_done_valid;
  assign rope_stream_task_ready = req_i.rope_stream_task_ready;
  assign sum_done_fault_addr = req_i.sum_done_fault_addr;
  assign sum_done_progress = req_i.sum_done_progress;
  assign sum_done_status = req_i.sum_done_status;
  assign sum_done_valid = req_i.sum_done_valid;
  assign sum_task_ready = req_i.sum_task_ready;
  assign task_valid_i = req_i.task_valid_i;
  npu_complex_route_decode_pkg::npu_complex_route_decode_result_t route_decode;
  npu_complex_route_decode u_route_decode (
    .clk_i(clk_i), .reset_n(reset_n), .snapshot_capture_i(route_pending_q),
    .opcode_i(opcode_route_q), .desc_i(desc_route_q),
    .qact_lut_cache_valid_i(qact_lut_cache_valid),
    .qact_lut_cache_params_addr_i(qact_lut_cache_params_addr),
    .result_o(route_decode)
  );

  wire selected_done_valid;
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

  // 显式两级 4:1 -> 4:1 平衡树（单级 4 数据 + 2 选择 = 6 输入精确映射 1 级 LUT6），
  // 将 13 路 done 反馈与 launch_ready 从 4 级 LUT 压缩至 2 级 LUT。
  localparam int DONE_BUNDLE_W = 1 + 1 + 8 + 48 + 64; // launch_ready + done_valid + status + fault + progress
  wire [DONE_BUNDLE_W-1:0] tc_bus [0:15];
  assign tc_bus[0]  = {slow_task_ready,          slow_done_valid,          slow_done_status,          slow_done_fault_addr,          slow_done_progress};
  assign tc_bus[1]  = {rope_stream_task_ready,   rope_stream_done_valid,   rope_stream_done_status,   rope_stream_done_fault_addr,   rope_stream_done_progress};
  assign tc_bus[2]  = {quant_stream_task_ready,  quant_stream_done_valid,  quant_stream_done_status,  quant_stream_done_fault_addr,  quant_stream_done_progress};
  assign tc_bus[3]  = {qact_stream_task_ready,   qact_stream_done_valid,   qact_stream_done_status,   qact_stream_done_fault_addr,   qact_stream_done_progress};
  assign tc_bus[4]  = {argmax_stream_task_ready, argmax_stream_done_valid, argmax_stream_done_status, argmax_stream_done_fault_addr, argmax_stream_done_progress};
  assign tc_bus[5]  = {fp32_task_ready,          fp32_done_valid,          fp32_done_status,          fp32_done_fault_addr,          fp32_done_progress};
  assign tc_bus[6]  = {sum_task_ready,           sum_done_valid,           sum_done_status,           sum_done_fault_addr,           sum_done_progress};
  assign tc_bus[7]  = {hsum_task_ready,          hsum_done_valid,          hsum_done_status,          hsum_done_fault_addr,          hsum_done_progress};
  assign tc_bus[8]  = {mac_task_ready,           mac_done_valid,           mac_done_status,           mac_done_fault_addr,           mac_done_progress};
  assign tc_bus[9]  = {mixed_task_ready,         mixed_done_valid,         mixed_done_status,         mixed_done_fault_addr,         mixed_done_progress};
  assign tc_bus[10] = {dynamic_task_ready,       dynamic_done_valid,       dynamic_done_status,       dynamic_done_fault_addr,       dynamic_done_progress};
  assign tc_bus[11] = {rms_task_ready,           rms_done_valid,           rms_done_status,           rms_done_fault_addr,           rms_done_progress};
  assign tc_bus[12] = {online_task_ready,        online_done_valid,        online_done_status,        online_done_fault_addr,        online_done_progress};
  assign tc_bus[13] = tc_bus[0];
  assign tc_bus[14] = tc_bus[0];
  assign tc_bus[15] = tc_bus[0];

  wire [DONE_BUNDLE_W-1:0] tc_l1 [0:3];
  for (genvar g = 0; g < 4; g++) begin : g_done_mux_l1
    assign tc_l1[g] = active_client_id_q[1]
        ? (active_client_id_q[0] ? tc_bus[4*g+3] : tc_bus[4*g+2])
        : (active_client_id_q[0] ? tc_bus[4*g+1] : tc_bus[4*g+0]);
  end
  wire [DONE_BUNDLE_W-1:0] tc_sel = active_client_id_q[3]
      ? (active_client_id_q[2] ? tc_l1[3] : tc_l1[2])
      : (active_client_id_q[2] ? tc_l1[1] : tc_l1[0]);

  wire launch_ready = tc_sel[121];
  assign selected_done_valid = tc_sel[120];
  assign done_status_o       = tc_sel[119:112];
  assign done_fault_addr_o   = tc_sel[111:64];
  assign done_progress_o     = tc_sel[63:0];

  assign task_ready_o = !task_active_q;
  assign done_valid_o = task_active_q && selected_done_valid;

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      task_active_q <= 1'b0;
      active_client_id_q <= TC_SLOW;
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
      end else begin
      if (task_valid_i && task_ready_o) begin
        task_active_q <= 1'b1;
        route_pending_q <= 1'b1;
        opcode_route_q <= opcode_i;
        desc_route_q <= desc_i[1631:0];
      end else begin
        route_pending_q <= 1'b0;
      end

      if (route_pending_q) begin
        validate_pending_q <= 1'b1;
        end else begin
        validate_pending_q <= 1'b0;
      end

      if (validate_pending_q) begin
        launch_q <= 1'b1;
        // 与原优先级链严格一致地锁存 4-bit 客户端编号，不改变任何周期行为。
        if (route_decode.dynamic_opcode ||
            (ENABLE_FP32_REQUANT_STREAM && route_decode.routed_fp32_requant_desc_valid))
          active_client_id_q <= (route_decode.dynamic_opcode && route_decode.rms_a8_function)
              ? TC_RMS : TC_DYNAMIC;
        else if (route_decode.routed_online_desc_valid)
          active_client_id_q <= TC_ONLINE;
        else if (ENABLE_MIXED_FMA_STREAM && route_decode.mixed_opcode &&
                 (ENABLE_FP16_MIXED_PIPELINE || !route_decode.route_mixed_fp16))
          active_client_id_q <= TC_MIXED;
        else if (route_decode.mac_opcode && !route_decode.mac_fp16_mode)
          active_client_id_q <= TC_MAC;
        else if (ENABLE_GENERIC_SUM_STREAMS && route_decode.sum_opcode)
          active_client_id_q <= route_decode.route_mixed_fp16 ? TC_HSUM16 : TC_SUM32;
        else if (route_decode.routed_stream_eligible)
          active_client_id_q <= route_decode.routed_argmax_stream_eligible ? TC_ARGMAX :
                                route_decode.routed_qact_stream_eligible   ? TC_QACT   :
                                route_decode.routed_quant_stream_eligible  ? TC_QUANT  :
                                                                             TC_ROPE;
        else
          active_client_id_q <= TC_SLOW;
        stream_selected_q <= route_decode.routed_stream_eligible;
        stream_qact_q <= route_decode.routed_qact_stream_eligible;
        stream_argmax_q <= route_decode.routed_argmax_stream_eligible;
        stream_quant_q <= route_decode.routed_quant_stream_eligible;
        online_selected_q <= route_decode.routed_online_desc_valid;
        fp32_selected_q <= 1'b0;
        sum_selected_q <= ENABLE_GENERIC_SUM_STREAMS && route_decode.sum_opcode;
        sum_fp16_q <= ENABLE_GENERIC_SUM_STREAMS && route_decode.sum_opcode &&
                      route_decode.route_mixed_fp16;
        mac_selected_q <= route_decode.mac_opcode && !route_decode.mac_fp16_mode;
        mixed_selected_q <= ENABLE_MIXED_FMA_STREAM && route_decode.mixed_opcode &&
            (ENABLE_FP16_MIXED_PIPELINE || !route_decode.route_mixed_fp16);
        dynamic_selected_q <= route_decode.dynamic_opcode ||
          (ENABLE_FP32_REQUANT_STREAM && route_decode.routed_fp32_requant_desc_valid);
        dynamic_rms_q <= route_decode.dynamic_opcode && route_decode.rms_a8_function;
        mixed_fp16_q <= route_decode.route_mixed_fp16;
        mixed_add_q <= route_decode.fp32_opcode;
        mixed_convert_only_q <= route_decode.i2f_opcode && !route_decode.conversion_f2i;
        mixed_f2i_only_q <= route_decode.conversion_f2i;
        mixed_input_fixed_q <= route_decode.mixed_input_fixed;
        mixed_output_fixed_q <= route_decode.mixed_output_fixed;
        mixed_input_fraction_bits_q <= route_decode.i2f_opcode
            ? route_decode.route_complex_meta[4:0] : route_decode.route_complex_meta[6:2];
        mixed_output_fraction_bits_q <= route_decode.conversion_f2i
            ? route_decode.route_complex_meta[4:0] : route_decode.route_complex_meta[11:7];
        launch_desc_valid_q <=
            (route_decode.routed_fp32_requant_desc_valid ||
             route_decode.routed_qact_stream_eligible ||
             route_decode.routed_argmax_stream_eligible ||
             route_decode.routed_quant_stream_eligible ||
             route_decode.routed_online_desc_valid) ? 1'b1 :
            route_decode.dynamic_opcode ? route_decode.routed_dynamic_desc_valid :
            (route_decode.mixed_fma_opcode || route_decode.i2f_opcode)
            ? route_decode.routed_mixed_desc_valid :
            route_decode.fp32_opcode ? route_decode.routed_fp32_desc_valid :
            route_decode.mac_opcode ? route_decode.routed_mac_desc_valid :
            route_decode.sum_opcode ? route_decode.routed_sum_desc_valid : route_decode.routed_fp32_desc_valid;
        if (!ENABLE_FP16_MIXED_PIPELINE && route_decode.route_mixed_fp16 &&
            (route_decode.mixed_opcode || route_decode.mac_opcode ||
             (route_decode.sum_opcode && route_decode.route_dst_dtype != NPU_DTYPE_INT32)))
          launch_desc_valid_q <= 1'b0;
        launch_mac_i32_q <= route_decode.route_fp32_mac_i32;
        launch_mac_row_scale_q <= route_decode.route_fp32_mac_row_scale;
        launch_mac_dst_zero_q <= route_decode.mul_scale_opcode;
        launch_reduce_mac_q <= route_decode.reduce_mac_opcode;
        launch_slice_role_q <= route_decode.route_slice_role;
        launch_src0_base_q <= route_decode.route_src0_base[20:0];
        launch_src1_base_q <= route_decode.route_src1_base[20:0];
        launch_src2_base_q <= route_decode.route_src2_base[20:0];
        launch_dst_base_q <= route_decode.route_dst_base[20:0];
        launch_qparams_base_q <= route_decode.route_aux0_base[20:0];
        launch_quant_qparams_base_q <= route_decode.route_qparams_base[20:0];
        launch_quant_opcode_q <= opcode_route_q;
        launch_online_stats_mode_q <= route_decode.route_online_stats_mode;
        launch_online_int16_q <= route_decode.online_int16;
        launch_online_valid_length_q <= route_decode.route_online_valid_length;
        launch_online_score_exp_q <= route_decode.route_complex_meta[10:7];
        launch_online_value_exp_q <= route_decode.route_complex_meta[16:11];
        launch_src0_dtype_q <= route_decode.route_src0_dtype;
        launch_src1_dtype_q <= route_decode.route_src1_dtype;
        launch_dst_dtype_q <= route_decode.route_dst_dtype;
        launch_row_stride_q <= route_decode.mixed_opcode ? route_decode.route_mixed_stride :
            route_decode.mac_opcode ? route_decode.route_mac_stride :
            route_decode.sum_opcode ? route_decode.route_mixed_stride :
            route_decode.fp32_opcode ? route_decode.route_fp32_stride :
            route_decode.route_src0_stride[20:0];
        launch_src1_stride_q <= route_decode.route_src1_stride[20:0];
        launch_length_q <= route_decode.route_length[8:0];
        launch_dynamic_length_q <= route_decode.route_dynamic_length;
        launch_dynamic_source_int8_q <= route_decode.route_dynamic_source_int8;
        launch_rows_q <= route_decode.route_rows[5:0];
      end else if (launch_q && launch_ready) begin
        launch_q <= 1'b0;
      end else if (task_active_q && selected_done_ready) begin
        task_active_q <= 1'b0;
        active_client_id_q <= TC_SLOW;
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

  assign rsp_o.controller_task_valid = controller_task_valid;
  assign rsp_o.desc_route_q = desc_route_q;
  assign rsp_o.done_fault_addr_o = done_fault_addr_o;
  assign rsp_o.done_progress_o = done_progress_o;
  assign rsp_o.done_status_o = done_status_o;
  assign rsp_o.done_valid_o = done_valid_o;
  assign rsp_o.dynamic_rms_q = dynamic_rms_q;
  assign rsp_o.dynamic_selected_q = dynamic_selected_q;
  assign rsp_o.dynamic_task_valid = dynamic_task_valid;
  assign rsp_o.fp32_selected_q = fp32_selected_q;
  assign rsp_o.fp32_task_valid = fp32_task_valid;
  assign rsp_o.hsum_task_valid = hsum_task_valid;
  assign rsp_o.launch_desc_valid_q = launch_desc_valid_q;
  assign rsp_o.launch_dst_base_q = launch_dst_base_q;
  assign rsp_o.launch_dst_dtype_q = launch_dst_dtype_q;
  assign rsp_o.launch_dynamic_length_q = launch_dynamic_length_q;
  assign rsp_o.launch_dynamic_source_int8_q = launch_dynamic_source_int8_q;
  assign rsp_o.launch_length_q = launch_length_q;
  assign rsp_o.launch_mac_dst_zero_q = launch_mac_dst_zero_q;
  assign rsp_o.launch_mac_i32_q = launch_mac_i32_q;
  assign rsp_o.launch_mac_row_scale_q = launch_mac_row_scale_q;
  assign rsp_o.launch_online_int16_q = launch_online_int16_q;
  assign rsp_o.launch_online_score_exp_q = launch_online_score_exp_q;
  assign rsp_o.launch_online_stats_mode_q = launch_online_stats_mode_q;
  assign rsp_o.launch_online_valid_length_q = launch_online_valid_length_q;
  assign rsp_o.launch_online_value_exp_q = launch_online_value_exp_q;
  assign rsp_o.launch_qparams_base_q = launch_qparams_base_q;
  assign rsp_o.launch_quant_opcode_q = launch_quant_opcode_q;
  assign rsp_o.launch_quant_qparams_base_q = launch_quant_qparams_base_q;
  assign rsp_o.launch_reduce_mac_q = launch_reduce_mac_q;
  assign rsp_o.launch_row_stride_q = launch_row_stride_q;
  assign rsp_o.launch_rows_q = launch_rows_q;
  assign rsp_o.launch_slice_role_q = launch_slice_role_q;
  assign rsp_o.launch_src0_base_q = launch_src0_base_q;
  assign rsp_o.launch_src0_dtype_q = launch_src0_dtype_q;
  assign rsp_o.launch_src1_base_q = launch_src1_base_q;
  assign rsp_o.launch_src1_dtype_q = launch_src1_dtype_q;
  assign rsp_o.launch_src1_stride_q = launch_src1_stride_q;
  assign rsp_o.launch_src2_base_q = launch_src2_base_q;
  assign rsp_o.mac_selected_q = mac_selected_q;
  assign rsp_o.mac_task_valid = mac_task_valid;
  assign rsp_o.mixed_add_q = mixed_add_q;
  assign rsp_o.mixed_convert_only_q = mixed_convert_only_q;
  assign rsp_o.mixed_f2i_only_q = mixed_f2i_only_q;
  assign rsp_o.mixed_fp16_q = mixed_fp16_q;
  assign rsp_o.mixed_input_fixed_q = mixed_input_fixed_q;
  assign rsp_o.mixed_input_fraction_bits_q = mixed_input_fraction_bits_q;
  assign rsp_o.mixed_output_fixed_q = mixed_output_fixed_q;
  assign rsp_o.mixed_output_fraction_bits_q = mixed_output_fraction_bits_q;
  assign rsp_o.mixed_selected_q = mixed_selected_q;
  assign rsp_o.mixed_task_valid = mixed_task_valid;
  assign rsp_o.online_selected_q = online_selected_q;
  assign rsp_o.online_task_valid = online_task_valid;
  assign rsp_o.opcode_route_q = opcode_route_q;
  assign rsp_o.rms_task_valid = rms_task_valid;
  assign rsp_o.slow_l1_req_addr = slow_l1_req_addr;
  assign rsp_o.slow_l1_req_valid = slow_l1_req_valid;
  assign rsp_o.slow_l1_req_wdata = slow_l1_req_wdata;
  assign rsp_o.slow_l1_req_write = slow_l1_req_write;
  assign rsp_o.slow_l1_req_wstrb = slow_l1_req_wstrb;
  assign rsp_o.slow_l1_rsp_ready = slow_l1_rsp_ready;
  assign rsp_o.slow_task_start = slow_task_start;
  assign rsp_o.stream_argmax_q = stream_argmax_q;
  assign rsp_o.stream_qact_q = stream_qact_q;
  assign rsp_o.stream_quant_q = stream_quant_q;
  assign rsp_o.stream_selected_q = stream_selected_q;
  assign rsp_o.stream_task_valid = stream_task_valid;
  assign rsp_o.sum_fp16_q = sum_fp16_q;
  assign rsp_o.sum_selected_q = sum_selected_q;
  assign rsp_o.sum_task_valid = sum_task_valid;
  assign rsp_o.task_active_q = task_active_q;
  assign rsp_o.task_ready_o = task_ready_o;
endmodule
