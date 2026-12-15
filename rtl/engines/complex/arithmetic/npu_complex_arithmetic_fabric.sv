// 共享双 lane FMA、标量加法、数学请求路由及结果归属。保留原请求优先级、流水级和回压传播。
module npu_complex_arithmetic_fabric #(
  parameter bit ENABLE_SCALAR_ADD = 1'b1,
  parameter bit ENABLE_ONLINE_QUAD_FMA = 1'b1,
  parameter int ONLINE_LANES=4,
  parameter bit NATIVE_FMA_FAST_PATH=1'b0,
  parameter bit ENABLE_FP16_MIXED_PIPELINE = 1'b1
) (
  input  wire clk_i,   // 时钟
  input  wire reset_n, // 低有效异步复位
  input  wire npu_complex_engine_partition_pkg::complex_arithmetic_fabric_req_t req_i, // 算术交换织物请求聚合输入
  output wire npu_complex_engine_partition_pkg::complex_arithmetic_fabric_rsp_t rsp_o  // 算术交换织物响应聚合输出
);
  import npu_engine_pkg::*;
  import npu_complex_engine_partition_pkg::*;
  logic [31:0] datapath_math_operand0 ;
  logic [31:0] datapath_math_operand1 ;
  logic [3:0] datapath_math_operation ;
  logic  datapath_math_req_ready ;
  logic  datapath_math_req_valid ;
  logic  datapath_math_rsp_ready ;
  logic [31:0] datapath_math_rsp_result ;
  logic  datapath_math_rsp_valid ;
  logic [31:0] dynamic_fma0_req_a ;
  logic [31:0] dynamic_fma0_req_b ;
  logic [31:0] dynamic_fma0_req_c ;
  logic  dynamic_fma0_req_ready ;
  logic [22:0] dynamic_fma0_req_tag ;
  logic  dynamic_fma0_req_valid ;
  logic  dynamic_fma0_rsp_ready ;
  logic [31:0] dynamic_fma0_rsp_result ;
  logic [22:0] dynamic_fma0_rsp_tag ;
  logic  dynamic_fma0_rsp_valid ;
  logic [31:0] dynamic_fma1_req_a ;
  logic [31:0] dynamic_fma1_req_b ;
  logic [31:0] dynamic_fma1_req_c ;
  logic  dynamic_fma1_req_ready ;
  logic [22:0] dynamic_fma1_req_tag ;
  logic  dynamic_fma1_req_valid ;
  logic  dynamic_fma1_rsp_ready ;
  logic [31:0] dynamic_fma1_rsp_result ;
  logic [22:0] dynamic_fma1_rsp_tag ;
  logic  dynamic_fma1_rsp_valid ;
  logic [31:0] dynamic_math_operand0 ;
  logic [31:0] dynamic_math_operand1 ;
  logic [3:0] dynamic_math_operation ;
  logic  dynamic_math_req_ready ;
  logic  dynamic_math_req_valid ;
  logic [31:0] dynamic_math_result ;
  logic  dynamic_math_rsp_ready ;
  logic  dynamic_math_rsp_valid ;
  logic  dynamic_rms_q ;
  logic  dynamic_selected_q ;
  logic  fma0_m_ready ;
  logic [63:0] fma0_m_result ;
  logic [22:0] fma0_m_tag ;
  logic  fma0_m_valid ;
  logic [63:0] fma0_s_a ;
  logic [4:0] fma0_s_a_fraction_bits ;
  logic  fma0_s_a_i32 ;
  logic [63:0] fma0_s_b ;
  logic [63:0] fma0_s_c ;
  logic  fma0_s_ready ;
  logic [22:0] fma0_s_tag ;
  logic  fma0_s_valid ;
  logic [5:0] fma0_vector_outstanding_q ;
  // 局部寄存向量在途为零标志，消除 6-bit 零检测串入标量 ALU 仲裁与 FMA0 就绪路径。
  logic fma0_vector_empty_q ;
  logic  fma1_m_ready ;
  logic [63:0] fma1_m_result ;
  logic [22:0] fma1_m_tag ;
  logic  fma1_m_valid ;
  logic [63:0] fma1_s_a ;
  logic [4:0] fma1_s_a_fraction_bits ;
  logic  fma1_s_a_i32 ;
  logic [63:0] fma1_s_b ;
  logic [63:0] fma1_s_c ;
  logic  fma1_s_ready ;
  logic [22:0] fma1_s_tag ;
  logic  fma1_s_valid ;
  npu_complex_fma_lane_pkg::npu_complex_fma_lane_req_t  fma_lane_req [2];
  npu_complex_fma_lane_pkg::npu_complex_fma_lane_rsp_t  fma_lane_rsp [2];
  logic [31:0] fp32_add0_req_lhs ;
  logic  fp32_add0_req_ready ;
  logic [31:0] fp32_add0_req_rhs ;
  logic [21:0] fp32_add0_req_tag ;
  logic  fp32_add0_req_valid ;
  logic  fp32_add0_rsp_ready ;
  logic [31:0] fp32_add0_rsp_result ;
  logic [21:0] fp32_add0_rsp_tag ;
  logic  fp32_add0_rsp_valid ;
  logic [31:0] fp32_add1_req_lhs ;
  logic  fp32_add1_req_ready ;
  logic [31:0] fp32_add1_req_rhs ;
  logic [21:0] fp32_add1_req_tag ;
  logic  fp32_add1_req_valid ;
  logic  fp32_add1_rsp_ready ;
  logic [31:0] fp32_add1_rsp_result ;
  logic [21:0] fp32_add1_rsp_tag ;
  logic  fp32_add1_rsp_valid ;
  logic  fp32_selected_q ;
  logic [31:0] fp_alu_operand0 ;
  logic [31:0] fp_alu_operand1 ;
  logic [1:0] fp_alu_operation ;
  logic  fp_alu_req_ready ;
  logic  fp_alu_req_valid ;
  logic  fp_alu_rsp_ready ;
  logic [31:0] fp_alu_rsp_result ;
  logic  fp_alu_rsp_valid ;
  logic [63:0] hsum_fma0_req_a ;
  logic [63:0] hsum_fma0_req_b ;
  logic [63:0] hsum_fma0_req_c ;
  logic  hsum_fma0_req_ready ;
  logic [22:0] hsum_fma0_req_tag ;
  logic  hsum_fma0_req_valid ;
  logic  hsum_fma0_rsp_ready ;
  logic [63:0] hsum_fma0_rsp_result ;
  logic [22:0] hsum_fma0_rsp_tag ;
  logic  hsum_fma0_rsp_valid ;
  logic [63:0] hsum_fma1_req_a ;
  logic [63:0] hsum_fma1_req_b ;
  logic [63:0] hsum_fma1_req_c ;
  logic  hsum_fma1_req_ready ;
  logic [22:0] hsum_fma1_req_tag ;
  logic  hsum_fma1_req_valid ;
  logic  hsum_fma1_rsp_ready ;
  logic [63:0] hsum_fma1_rsp_result ;
  logic [22:0] hsum_fma1_rsp_tag ;
  logic  hsum_fma1_rsp_valid ;
  logic [31:0] mac_fma0_req_a ;
  logic  mac_fma0_req_a_i32 ;
  logic [31:0] mac_fma0_req_b ;
  logic [31:0] mac_fma0_req_c ;
  logic  mac_fma0_req_ready ;
  logic [22:0] mac_fma0_req_tag ;
  logic  mac_fma0_req_valid ;
  logic  mac_fma0_rsp_ready ;
  logic [31:0] mac_fma0_rsp_result ;
  logic [22:0] mac_fma0_rsp_tag ;
  logic  mac_fma0_rsp_valid ;
  logic [31:0] mac_fma1_req_a ;
  logic  mac_fma1_req_a_i32 ;
  logic [31:0] mac_fma1_req_b ;
  logic [31:0] mac_fma1_req_c ;
  logic  mac_fma1_req_ready ;
  logic [22:0] mac_fma1_req_tag ;
  logic  mac_fma1_req_valid ;
  logic  mac_fma1_rsp_ready ;
  logic [31:0] mac_fma1_rsp_result ;
  logic [22:0] mac_fma1_rsp_tag ;
  logic  mac_fma1_rsp_valid ;
  logic  mac_selected_q ;
  logic [31:0] math_operand0 ;
  logic [31:0] math_operand1 ;
  logic [3:0] math_operation ;
  logic  math_req_ready ;
  logic  math_req_valid ;
  logic  math_rsp_ready ;
  logic [31:0] math_rsp_result ;
  logic  math_rsp_valid ;
  logic [63:0] mixed_fma0_req_a ;
  logic  mixed_fma0_req_a_i32 ;
  logic [63:0] mixed_fma0_req_b ;
  logic [63:0] mixed_fma0_req_c ;
  logic [4:0] mixed_fma0_req_fraction_bits ;
  logic  mixed_fma0_req_ready ;
  logic [22:0] mixed_fma0_req_tag ;
  logic  mixed_fma0_req_valid ;
  logic  mixed_fma0_rsp_ready ;
  logic [63:0] mixed_fma0_rsp_result ;
  logic [22:0] mixed_fma0_rsp_tag ;
  logic  mixed_fma0_rsp_valid ;
  logic [63:0] mixed_fma1_req_a ;
  logic  mixed_fma1_req_a_i32 ;
  logic [63:0] mixed_fma1_req_b ;
  logic [63:0] mixed_fma1_req_c ;
  logic [4:0] mixed_fma1_req_fraction_bits ;
  logic  mixed_fma1_req_ready ;
  logic [22:0] mixed_fma1_req_tag ;
  logic  mixed_fma1_req_valid ;
  logic  mixed_fma1_rsp_ready ;
  logic [63:0] mixed_fma1_rsp_result ;
  logic [22:0] mixed_fma1_rsp_tag ;
  logic  mixed_fma1_rsp_valid ;
  logic  mixed_fp16_q ;
  logic  mixed_selected_q ;
  logic [511:0] online_fma_req_a ;
  logic [511:0] online_fma_req_b ;
  logic [511:0] online_fma_req_c ;
  logic [7:0] online_fma_req_ready ;
  logic [47:0] online_fma_req_tag ;
  logic [7:0] online_fma_req_valid ;
  logic [7:0] online_fma_rsp_ready ;
  logic [511:0] online_fma_rsp_result ;
  logic [47:0] online_fma_rsp_tag ;
  logic [7:0] online_fma_rsp_valid ;
  logic [31:0] online_math_operand0 ;
  logic [31:0] online_math_operand1 ;
  logic [3:0] online_math_operation ;
  logic  online_math_req_ready ;
  logic  online_math_req_valid ;
  logic [31:0] online_math_result ;
  logic  online_math_rsp_ready ;
  logic  online_math_rsp_valid ;
  logic [127:0] online_pair_req_a ;
  logic [127:0] online_pair_req_b ;
  logic [127:0] online_pair_req_c ;
  logic [1:0] online_pair_req_ready ;
  logic [45:0] online_pair_req_tag ;
  logic [1:0] online_pair_req_valid ;
  logic [1:0] online_pair_rsp_ready ;
  logic [127:0] online_pair_rsp_result ;
  logic [45:0] online_pair_rsp_tag ;
  logic [1:0] online_pair_rsp_valid ;
  logic  online_selected_q ;
  logic [31:0] rms_math_operand0 ;
  logic [31:0] rms_math_operand1 ;
  logic [3:0] rms_math_operation ;
  logic  rms_math_req_ready ;
  logic  rms_math_req_valid ;
  logic [31:0] rms_math_result ;
  logic  rms_math_rsp_ready ;
  logic  rms_math_rsp_valid ;
  logic  shared_alu_flight_q ;
  logic  stream_selected_q ;
  logic [31:0] sum_accum_req_lhs ;
  logic  sum_accum_req_ready ;
  logic [31:0] sum_accum_req_rhs ;
  logic [2:0] sum_accum_req_tag ;
  logic  sum_accum_req_valid ;
  logic  sum_accum_rsp_ready ;
  logic [31:0] sum_accum_rsp_result ;
  logic [2:0] sum_accum_rsp_tag ;
  logic  sum_accum_rsp_valid ;
  logic  sum_fp16_q ;
  logic [31:0] sum_pair_req_lhs ;
  logic  sum_pair_req_ready ;
  logic [31:0] sum_pair_req_rhs ;
  logic [4:0] sum_pair_req_tag ;
  logic  sum_pair_req_valid ;
  logic  sum_pair_rsp_ready ;
  logic [31:0] sum_pair_rsp_result ;
  logic [4:0] sum_pair_rsp_tag ;
  logic  sum_pair_rsp_valid ;
  logic  sum_selected_q ;
  logic  task_active_q ;
  assign datapath_math_req_ready = req_i.datapath_math_req_ready;
  assign datapath_math_rsp_result = req_i.datapath_math_rsp_result;
  assign datapath_math_rsp_valid = req_i.datapath_math_rsp_valid;
  assign dynamic_fma0_req_a = req_i.dynamic_fma0_req_a;
  assign dynamic_fma0_req_b = req_i.dynamic_fma0_req_b;
  assign dynamic_fma0_req_c = req_i.dynamic_fma0_req_c;
  assign dynamic_fma0_req_tag = req_i.dynamic_fma0_req_tag;
  assign dynamic_fma0_req_valid = req_i.dynamic_fma0_req_valid;
  assign dynamic_fma0_rsp_ready = req_i.dynamic_fma0_rsp_ready;
  assign dynamic_fma1_req_a = req_i.dynamic_fma1_req_a;
  assign dynamic_fma1_req_b = req_i.dynamic_fma1_req_b;
  assign dynamic_fma1_req_c = req_i.dynamic_fma1_req_c;
  assign dynamic_fma1_req_tag = req_i.dynamic_fma1_req_tag;
  assign dynamic_fma1_req_valid = req_i.dynamic_fma1_req_valid;
  assign dynamic_fma1_rsp_ready = req_i.dynamic_fma1_rsp_ready;
  assign dynamic_math_operand0 = req_i.dynamic_math_operand0;
  assign dynamic_math_operand1 = req_i.dynamic_math_operand1;
  assign dynamic_math_operation = req_i.dynamic_math_operation;
  assign dynamic_math_req_valid = req_i.dynamic_math_req_valid;
  assign dynamic_math_rsp_ready = req_i.dynamic_math_rsp_ready;
  assign dynamic_rms_q = req_i.dynamic_rms_q;
  assign dynamic_selected_q = req_i.dynamic_selected_q;
  assign fp32_add0_req_lhs = req_i.fp32_add0_req_lhs;
  assign fp32_add0_req_rhs = req_i.fp32_add0_req_rhs;
  assign fp32_add0_req_tag = req_i.fp32_add0_req_tag;
  assign fp32_add0_req_valid = req_i.fp32_add0_req_valid;
  assign fp32_add0_rsp_ready = req_i.fp32_add0_rsp_ready;
  assign fp32_add1_req_lhs = req_i.fp32_add1_req_lhs;
  assign fp32_add1_req_rhs = req_i.fp32_add1_req_rhs;
  assign fp32_add1_req_tag = req_i.fp32_add1_req_tag;
  assign fp32_add1_req_valid = req_i.fp32_add1_req_valid;
  assign fp32_add1_rsp_ready = req_i.fp32_add1_rsp_ready;
  assign fp32_selected_q = req_i.fp32_selected_q;
  assign fp_alu_operand0 = req_i.fp_alu_operand0;
  assign fp_alu_operand1 = req_i.fp_alu_operand1;
  assign fp_alu_operation = req_i.fp_alu_operation;
  assign fp_alu_req_valid = req_i.fp_alu_req_valid;
  assign fp_alu_rsp_ready = req_i.fp_alu_rsp_ready;
  assign hsum_fma0_req_a = req_i.hsum_fma0_req_a;
  assign hsum_fma0_req_b = req_i.hsum_fma0_req_b;
  assign hsum_fma0_req_c = req_i.hsum_fma0_req_c;
  assign hsum_fma0_req_tag = req_i.hsum_fma0_req_tag;
  assign hsum_fma0_req_valid = req_i.hsum_fma0_req_valid;
  assign hsum_fma0_rsp_ready = req_i.hsum_fma0_rsp_ready;
  assign hsum_fma1_req_a = req_i.hsum_fma1_req_a;
  assign hsum_fma1_req_b = req_i.hsum_fma1_req_b;
  assign hsum_fma1_req_c = req_i.hsum_fma1_req_c;
  assign hsum_fma1_req_tag = req_i.hsum_fma1_req_tag;
  assign hsum_fma1_req_valid = req_i.hsum_fma1_req_valid;
  assign hsum_fma1_rsp_ready = req_i.hsum_fma1_rsp_ready;
  assign mac_fma0_req_a = req_i.mac_fma0_req_a;
  assign mac_fma0_req_a_i32 = req_i.mac_fma0_req_a_i32;
  assign mac_fma0_req_b = req_i.mac_fma0_req_b;
  assign mac_fma0_req_c = req_i.mac_fma0_req_c;
  assign mac_fma0_req_tag = req_i.mac_fma0_req_tag;
  assign mac_fma0_req_valid = req_i.mac_fma0_req_valid;
  assign mac_fma0_rsp_ready = req_i.mac_fma0_rsp_ready;
  assign mac_fma1_req_a = req_i.mac_fma1_req_a;
  assign mac_fma1_req_a_i32 = req_i.mac_fma1_req_a_i32;
  assign mac_fma1_req_b = req_i.mac_fma1_req_b;
  assign mac_fma1_req_c = req_i.mac_fma1_req_c;
  assign mac_fma1_req_tag = req_i.mac_fma1_req_tag;
  assign mac_fma1_req_valid = req_i.mac_fma1_req_valid;
  assign mac_fma1_rsp_ready = req_i.mac_fma1_rsp_ready;
  assign mac_selected_q = req_i.mac_selected_q;
  assign math_operand0 = req_i.math_operand0;
  assign math_operand1 = req_i.math_operand1;
  assign math_operation = req_i.math_operation;
  assign math_req_valid = req_i.math_req_valid;
  assign math_rsp_ready = req_i.math_rsp_ready;
  assign mixed_fma0_req_a = req_i.mixed_fma0_req_a;
  assign mixed_fma0_req_a_i32 = req_i.mixed_fma0_req_a_i32;
  assign mixed_fma0_req_b = req_i.mixed_fma0_req_b;
  assign mixed_fma0_req_c = req_i.mixed_fma0_req_c;
  assign mixed_fma0_req_fraction_bits = req_i.mixed_fma0_req_fraction_bits;
  assign mixed_fma0_req_tag = req_i.mixed_fma0_req_tag;
  assign mixed_fma0_req_valid = req_i.mixed_fma0_req_valid;
  assign mixed_fma0_rsp_ready = req_i.mixed_fma0_rsp_ready;
  assign mixed_fma1_req_a = req_i.mixed_fma1_req_a;
  assign mixed_fma1_req_a_i32 = req_i.mixed_fma1_req_a_i32;
  assign mixed_fma1_req_b = req_i.mixed_fma1_req_b;
  assign mixed_fma1_req_c = req_i.mixed_fma1_req_c;
  assign mixed_fma1_req_fraction_bits = req_i.mixed_fma1_req_fraction_bits;
  assign mixed_fma1_req_tag = req_i.mixed_fma1_req_tag;
  assign mixed_fma1_req_valid = req_i.mixed_fma1_req_valid;
  assign mixed_fma1_rsp_ready = req_i.mixed_fma1_rsp_ready;
  assign mixed_fp16_q = req_i.mixed_fp16_q;
  assign mixed_selected_q = req_i.mixed_selected_q;
  assign online_fma_req_a = req_i.online_fma_req_a;
  assign online_fma_req_b = req_i.online_fma_req_b;
  assign online_fma_req_c = req_i.online_fma_req_c;
  assign online_fma_req_tag = req_i.online_fma_req_tag;
  assign online_fma_req_valid = req_i.online_fma_req_valid;
  assign online_fma_rsp_ready = req_i.online_fma_rsp_ready;
  assign online_math_operand0 = req_i.online_math_operand0;
  assign online_math_operand1 = req_i.online_math_operand1;
  assign online_math_operation = req_i.online_math_operation;
  assign online_math_req_valid = req_i.online_math_req_valid;
  assign online_math_rsp_ready = req_i.online_math_rsp_ready;
  assign online_selected_q = req_i.online_selected_q;
  assign rms_math_operand0 = req_i.rms_math_operand0;
  assign rms_math_operand1 = req_i.rms_math_operand1;
  assign rms_math_operation = req_i.rms_math_operation;
  assign rms_math_req_valid = req_i.rms_math_req_valid;
  assign rms_math_rsp_ready = req_i.rms_math_rsp_ready;
  assign stream_selected_q = req_i.stream_selected_q;
  assign sum_accum_req_lhs = req_i.sum_accum_req_lhs;
  assign sum_accum_req_rhs = req_i.sum_accum_req_rhs;
  assign sum_accum_req_tag = req_i.sum_accum_req_tag;
  assign sum_accum_req_valid = req_i.sum_accum_req_valid;
  assign sum_accum_rsp_ready = req_i.sum_accum_rsp_ready;
  assign sum_fp16_q = req_i.sum_fp16_q;
  assign sum_pair_req_lhs = req_i.sum_pair_req_lhs;
  assign sum_pair_req_rhs = req_i.sum_pair_req_rhs;
  assign sum_pair_req_tag = req_i.sum_pair_req_tag;
  assign sum_pair_req_valid = req_i.sum_pair_req_valid;
  assign sum_pair_rsp_ready = req_i.sum_pair_rsp_ready;
  assign sum_selected_q = req_i.sum_selected_q;
  assign task_active_q = req_i.task_active_q;
  // 两条物理FMA处理向量，所有标量recipe共用一条ADD/SUB流水。
  // 独立ADD允许sum与PV并行；关闭参数保留全部标量运算共用FMA的面积对照。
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
  wire scalar_add_request = ENABLE_SCALAR_ADD && math_alu_selected && fp_alu_req_valid &&
      fp_alu_operation != FP_ALU_MUL && !scalar_add_flight_q && !shared_alu_flight_q;
  wire math_alu_request = math_alu_selected && fp_alu_req_valid &&
      (fp_alu_operation == FP_ALU_MUL || !ENABLE_SCALAR_ADD) && !scalar_add_flight_q &&
      !shared_alu_flight_q && fma0_vector_empty_q;
  wire [31:0] scalar_add_rhs_raw = fp_alu_operation == FP_ALU_SUB ?
      {~fp_alu_operand1[31],fp_alu_operand1[30:0]} : fp_alu_operand1;
  // Match the shared FMA's RNE signed-zero result for (+0)+(-0).
  wire [31:0] scalar_add_rhs = fp_alu_operand0[30:0] == 0 &&
      scalar_add_rhs_raw[30:0] == 0 ?
      {fp_alu_operand0[31] && scalar_add_rhs_raw[31],31'd0} : scalar_add_rhs_raw;
  if(ENABLE_SCALAR_ADD)begin:g_scalar_add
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
  end else begin:g_scalar_add_shared_fma
    assign scalar_add_flight_q=1'b0;
    assign scalar_add_ready=1'b0;assign scalar_add_valid=1'b0;
    assign scalar_add_result=32'd0;
  end
  wire slow_add_request = math_alu_request &&
      fp_alu_operation != FP_ALU_MUL;
  wire slow_mul_request = math_alu_request &&
      fp_alu_operation == FP_ALU_MUL;

  wire [31:0] slow_c = fp_alu_operation == FP_ALU_MUL ? 32'd0 : scalar_add_rhs;
  wire [31:0] slow_b = fp_alu_operation == FP_ALU_MUL
      ? fp_alu_operand1 : 32'h3f80_0000;

  // 将 7 级串联优先条件编码为 3-bit 客户端选择码，并拆分仅 3 路使用的高 32 位操作数通道，
  // 压缩 6-LUT 多路选择面积与扇出。
  localparam logic [2:0] FMA_CLIENT_ONLINE  = 3'd0;
  localparam logic [2:0] FMA_CLIENT_DYNAMIC = 3'd1;
  localparam logic [2:0] FMA_CLIENT_MIXED   = 3'd2;
  localparam logic [2:0] FMA_CLIENT_MAC     = 3'd3;
  localparam logic [2:0] FMA_CLIENT_HSUM    = 3'd4;
  localparam logic [2:0] FMA_CLIENT_SUM32   = 3'd5;
  localparam logic [2:0] FMA_CLIENT_FP32    = 3'd6;
  localparam logic [2:0] FMA_CLIENT_SLOW    = 3'd7;

  logic [2:0] fma_vec_client_sel;
  always_comb begin
    if (online_selected_q)                fma_vec_client_sel = FMA_CLIENT_ONLINE;
    else if (dynamic_selected_q)          fma_vec_client_sel = FMA_CLIENT_DYNAMIC;
    else if (mixed_selected_q)            fma_vec_client_sel = FMA_CLIENT_MIXED;
    else if (mac_selected_q)              fma_vec_client_sel = FMA_CLIENT_MAC;
    else if (sum_selected_q && sum_fp16_q) fma_vec_client_sel = FMA_CLIENT_HSUM;
    else if (sum_selected_q)              fma_vec_client_sel = FMA_CLIENT_SUM32;
    else if (fp32_selected_q)             fma_vec_client_sel = FMA_CLIENT_FP32;
    else                                  fma_vec_client_sel = FMA_CLIENT_SLOW;
  end

  logic fma0_vec_valid_sel;
  logic [31:0] fma0_vec_a_lo, fma0_vec_b_lo, fma0_vec_c_lo;
  logic [31:0] fma0_vec_a_hi, fma0_vec_b_hi, fma0_vec_c_hi;
  logic [22:0] fma0_vec_tag_sel;
  logic fma0_m_ready_vec;
  always_comb begin
    case (fma_vec_client_sel)
      FMA_CLIENT_ONLINE:  begin fma0_vec_valid_sel = online_pair_req_valid[0]; fma0_vec_a_lo = online_pair_req_a[31:0];  fma0_vec_b_lo = online_pair_req_b[31:0];  fma0_vec_c_lo = online_pair_req_c[31:0];  fma0_vec_tag_sel = online_pair_req_tag[22:0]; fma0_m_ready_vec = online_pair_rsp_ready[0]; end
      FMA_CLIENT_DYNAMIC: begin fma0_vec_valid_sel = dynamic_fma0_req_valid;   fma0_vec_a_lo = dynamic_fma0_req_a;       fma0_vec_b_lo = dynamic_fma0_req_b;       fma0_vec_c_lo = dynamic_fma0_req_c;       fma0_vec_tag_sel = dynamic_fma0_req_tag;      fma0_m_ready_vec = dynamic_fma0_rsp_ready; end
      FMA_CLIENT_MIXED:   begin fma0_vec_valid_sel = mixed_fma0_req_valid;     fma0_vec_a_lo = mixed_fma0_req_a[31:0];   fma0_vec_b_lo = mixed_fma0_req_b[31:0];   fma0_vec_c_lo = mixed_fma0_req_c[31:0];   fma0_vec_tag_sel = mixed_fma0_req_tag;        fma0_m_ready_vec = mixed_fma0_rsp_ready; end
      FMA_CLIENT_MAC:     begin fma0_vec_valid_sel = mac_fma0_req_valid;       fma0_vec_a_lo = mac_fma0_req_a;           fma0_vec_b_lo = mac_fma0_req_b;           fma0_vec_c_lo = mac_fma0_req_c;           fma0_vec_tag_sel = mac_fma0_req_tag;          fma0_m_ready_vec = mac_fma0_rsp_ready; end
      FMA_CLIENT_HSUM:    begin fma0_vec_valid_sel = hsum_fma0_req_valid;      fma0_vec_a_lo = hsum_fma0_req_a[31:0];    fma0_vec_b_lo = hsum_fma0_req_b[31:0];    fma0_vec_c_lo = hsum_fma0_req_c[31:0];    fma0_vec_tag_sel = hsum_fma0_req_tag;         fma0_m_ready_vec = hsum_fma0_rsp_ready; end
      FMA_CLIENT_SUM32:   begin fma0_vec_valid_sel = sum_pair_req_valid;       fma0_vec_a_lo = sum_pair_req_lhs;         fma0_vec_b_lo = 32'h3f80_0000;            fma0_vec_c_lo = sum_pair_req_rhs;         fma0_vec_tag_sel = {18'd0, sum_pair_req_tag}; fma0_m_ready_vec = sum_pair_rsp_ready; end
      FMA_CLIENT_FP32:    begin fma0_vec_valid_sel = fp32_add0_req_valid;      fma0_vec_a_lo = fp32_add0_req_lhs;        fma0_vec_b_lo = 32'h3f80_0000;            fma0_vec_c_lo = fp32_add0_req_rhs;        fma0_vec_tag_sel = {1'b0, fp32_add0_req_tag}; fma0_m_ready_vec = fp32_add0_rsp_ready; end
      default:            begin fma0_vec_valid_sel = slow_add_request || slow_mul_request; fma0_vec_a_lo = fp_alu_operand0; fma0_vec_b_lo = slow_b; fma0_vec_c_lo = slow_c; fma0_vec_tag_sel = 23'd0; fma0_m_ready_vec = 1'b1; end
    endcase

    if (online_selected_q) begin
      fma0_vec_a_hi = online_pair_req_a[63:32]; fma0_vec_b_hi = online_pair_req_b[63:32]; fma0_vec_c_hi = online_pair_req_c[63:32];
    end else if (mixed_selected_q) begin
      fma0_vec_a_hi = mixed_fma0_req_a[63:32];  fma0_vec_b_hi = mixed_fma0_req_b[63:32];  fma0_vec_c_hi = mixed_fma0_req_c[63:32];
    end else if (sum_selected_q && sum_fp16_q) begin
      fma0_vec_a_hi = hsum_fma0_req_a[63:32];   fma0_vec_b_hi = hsum_fma0_req_b[63:32];   fma0_vec_c_hi = hsum_fma0_req_c[63:32];
    end else begin
      fma0_vec_a_hi = 32'd0; fma0_vec_b_hi = 32'd0; fma0_vec_c_hi = 32'd0;
    end
  end

  assign fma0_s_valid = math_alu_request ? 1'b1 : (shared_alu_flight_q ? 1'b0 : fma0_vec_valid_sel);
  assign fma0_s_a = math_alu_request ? {32'd0, fp_alu_operand0} : {fma0_vec_a_hi, fma0_vec_a_lo};
  assign fma0_s_b = math_alu_request ? {32'd0, slow_b} : {fma0_vec_b_hi, fma0_vec_b_lo};
  assign fma0_s_c = math_alu_request ? {32'd0, slow_c} : {fma0_vec_c_hi, fma0_vec_c_lo};
  assign fma0_s_a_i32 = (math_alu_request || online_selected_q || dynamic_selected_q) ? 1'b0 :
      mixed_selected_q ? mixed_fma0_req_a_i32 : (mac_selected_q && mac_fma0_req_a_i32);
  assign fma0_s_a_fraction_bits = (math_alu_request || online_selected_q || dynamic_selected_q) ? 5'd0 :
      mixed_selected_q ? mixed_fma0_req_fraction_bits : 5'd0;
  assign fma0_s_tag = math_alu_request ? 23'd0 : fma0_vec_tag_sel;
  assign fma0_m_ready = shared_alu_flight_q ? fp_alu_rsp_ready : fma0_m_ready_vec;

  logic fma1_valid_sel;
  logic [31:0] fma1_a_lo, fma1_b_lo, fma1_c_lo;
  logic [31:0] fma1_a_hi, fma1_b_hi, fma1_c_hi;
  logic [22:0] fma1_tag_sel;
  logic fma1_m_ready_sel;
  always_comb begin
    case (fma_vec_client_sel)
      FMA_CLIENT_ONLINE:  begin fma1_valid_sel = online_pair_req_valid[1]; fma1_a_lo = online_pair_req_a[95:64]; fma1_b_lo = online_pair_req_b[95:64]; fma1_c_lo = online_pair_req_c[95:64]; fma1_tag_sel = online_pair_req_tag[45:23]; fma1_m_ready_sel = online_pair_rsp_ready[1]; end
      FMA_CLIENT_DYNAMIC: begin fma1_valid_sel = dynamic_fma1_req_valid;   fma1_a_lo = dynamic_fma1_req_a;       fma1_b_lo = dynamic_fma1_req_b;       fma1_c_lo = dynamic_fma1_req_c;       fma1_tag_sel = dynamic_fma1_req_tag;      fma1_m_ready_sel = dynamic_fma1_rsp_ready; end
      FMA_CLIENT_MIXED:   begin fma1_valid_sel = mixed_fma1_req_valid;     fma1_a_lo = mixed_fma1_req_a[31:0];   fma1_b_lo = mixed_fma1_req_b[31:0];   fma1_c_lo = mixed_fma1_req_c[31:0];   fma1_tag_sel = mixed_fma1_req_tag;        fma1_m_ready_sel = mixed_fma1_rsp_ready; end
      FMA_CLIENT_MAC:     begin fma1_valid_sel = mac_fma1_req_valid;       fma1_a_lo = mac_fma1_req_a;           fma1_b_lo = mac_fma1_req_b;           fma1_c_lo = mac_fma1_req_c;           fma1_tag_sel = mac_fma1_req_tag;          fma1_m_ready_sel = mac_fma1_rsp_ready; end
      FMA_CLIENT_HSUM:    begin fma1_valid_sel = hsum_fma1_req_valid;      fma1_a_lo = hsum_fma1_req_a[31:0];    fma1_b_lo = hsum_fma1_req_b[31:0];    fma1_c_lo = hsum_fma1_req_c[31:0];    fma1_tag_sel = hsum_fma1_req_tag;         fma1_m_ready_sel = hsum_fma1_rsp_ready; end
      FMA_CLIENT_SUM32:   begin fma1_valid_sel = sum_accum_req_valid;      fma1_a_lo = sum_accum_req_lhs;        fma1_b_lo = 32'h3f80_0000;            fma1_c_lo = sum_accum_req_rhs;        fma1_tag_sel = {20'd0, sum_accum_req_tag}; fma1_m_ready_sel = sum_accum_rsp_ready; end
      FMA_CLIENT_FP32:    begin fma1_valid_sel = fp32_add1_req_valid;      fma1_a_lo = fp32_add1_req_lhs;        fma1_b_lo = 32'h3f80_0000;            fma1_c_lo = fp32_add1_req_rhs;        fma1_tag_sel = {1'b0, fp32_add1_req_tag}; fma1_m_ready_sel = fp32_add1_rsp_ready; end
      default:            begin fma1_valid_sel = 1'b0;                     fma1_a_lo = fp32_add1_req_lhs;        fma1_b_lo = 32'h3f80_0000;            fma1_c_lo = fp32_add1_req_rhs;        fma1_tag_sel = {1'b0, fp32_add1_req_tag}; fma1_m_ready_sel = 1'b1; end
    endcase

    if (online_selected_q) begin
      fma1_a_hi = online_pair_req_a[127:96]; fma1_b_hi = online_pair_req_b[127:96]; fma1_c_hi = online_pair_req_c[127:96];
    end else if (mixed_selected_q) begin
      fma1_a_hi = mixed_fma1_req_a[63:32];   fma1_b_hi = mixed_fma1_req_b[63:32];   fma1_c_hi = mixed_fma1_req_c[63:32];
    end else if (sum_selected_q && sum_fp16_q) begin
      fma1_a_hi = hsum_fma1_req_a[63:32];    fma1_b_hi = hsum_fma1_req_b[63:32];    fma1_c_hi = hsum_fma1_req_c[63:32];
    end else begin
      fma1_a_hi = 32'd0; fma1_b_hi = 32'd0; fma1_c_hi = 32'd0;
    end
  end

  assign fma1_s_valid = fma1_valid_sel;
  assign fma1_s_a = {fma1_a_hi, fma1_a_lo};
  assign fma1_s_b = {fma1_b_hi, fma1_b_lo};
  assign fma1_s_c = {fma1_c_hi, fma1_c_lo};
  assign fma1_s_a_i32 = (online_selected_q || dynamic_selected_q) ? 1'b0 :
      mixed_selected_q ? mixed_fma1_req_a_i32 : (mac_selected_q && mac_fma1_req_a_i32);
  assign fma1_s_a_fraction_bits = (online_selected_q || dynamic_selected_q) ? 5'd0 :
      mixed_selected_q ? mixed_fma1_req_fraction_bits : 5'd0;
  assign fma1_s_tag = fma1_tag_sel;
  assign fma1_m_ready = fma1_m_ready_sel;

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

  npu_complex_fma_pair_share #(
    .LOGICAL_LANES(ONLINE_LANES),
    .NATIVE_INPUT_FAST_PATH(NATIVE_FMA_FAST_PATH),
    .PHYSICAL_PIPELINES(ONLINE_LANES==8 ? 8 : (ENABLE_ONLINE_QUAD_FMA ? 4 : 2))
  ) u_online_fma_share (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(fp_arith_clear),
    .s_valid_i(online_fma_req_valid[ONLINE_LANES-1:0]), .s_ready_o(online_fma_req_ready[ONLINE_LANES-1:0]),
    .s_a_i(online_fma_req_a[ONLINE_LANES*64-1:0]), .s_b_i(online_fma_req_b[ONLINE_LANES*64-1:0]),
    .s_c_i(online_fma_req_c[ONLINE_LANES*64-1:0]), .s_tag_i(online_fma_req_tag[ONLINE_LANES*6-1:0]),
    .m_valid_o(online_fma_rsp_valid[ONLINE_LANES-1:0]), .m_ready_i(online_fma_rsp_ready[ONLINE_LANES-1:0]),
    .m_result_o(online_fma_rsp_result[ONLINE_LANES*64-1:0]), .m_tag_o(online_fma_rsp_tag[ONLINE_LANES*6-1:0]),
    .p_valid_o(online_pair_req_valid), .p_ready_i(online_pair_req_ready),
    .p_a_o(online_pair_req_a), .p_b_o(online_pair_req_b),
    .p_c_o(online_pair_req_c), .p_tag_o(online_pair_req_tag),
    .r_valid_i(online_pair_rsp_valid), .r_ready_o(online_pair_rsp_ready),
    .r_result_i(online_pair_rsp_result), .r_tag_i(online_pair_rsp_tag)
  );

  if(ONLINE_LANES<8)begin:g_unused_online_lanes
    assign online_fma_req_ready[7:ONLINE_LANES]='0;
    assign online_fma_rsp_valid[7:ONLINE_LANES]='0;
    assign online_fma_rsp_result[511:ONLINE_LANES*64]='0;
    assign online_fma_rsp_tag[47:ONLINE_LANES*6]='0;
  end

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

  assign fp_alu_req_ready = ENABLE_SCALAR_ADD && fp_alu_operation != FP_ALU_MUL ?
      math_alu_selected && !scalar_add_flight_q && !shared_alu_flight_q && scalar_add_ready :
      math_alu_selected && !scalar_add_flight_q && !shared_alu_flight_q &&
      fma0_vector_empty_q && fma0_s_ready;
  assign fp_alu_rsp_valid = scalar_add_flight_q ? scalar_add_valid :
      shared_alu_flight_q && fma0_m_valid;
  assign fp_alu_rsp_result = scalar_add_flight_q ? scalar_add_result : fma0_m_result[31:0];

  wire fma0_vec_push = fma0_vec_valid_sel && fma0_s_ready && !math_alu_request && !shared_alu_flight_q;
  wire fma0_vec_pop  = fma0_m_valid && fma0_m_ready_vec && !shared_alu_flight_q;
  wire fma0_vec_is_one = (fma0_vector_outstanding_q == 6'd1);

  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin
      shared_alu_flight_q <= 1'b0;
      fma0_vector_outstanding_q <= 6'd0;
      fma0_vector_empty_q <= 1'b1;
    end else if (!task_active_q) begin
      shared_alu_flight_q <= 1'b0;
      fma0_vector_outstanding_q <= 6'd0;
      fma0_vector_empty_q <= 1'b1;
    end else begin
      if (math_alu_request && fma0_s_ready)
        shared_alu_flight_q <= 1'b1;
      else if (fp_alu_rsp_valid && fp_alu_rsp_ready)
        shared_alu_flight_q <= 1'b0;
      case ({fma0_vec_push, fma0_vec_pop})
        2'b10: begin
          fma0_vector_outstanding_q <= fma0_vector_outstanding_q + 6'd1;
          fma0_vector_empty_q <= 1'b0;
        end
        2'b01: begin
          fma0_vector_outstanding_q <= fma0_vector_outstanding_q - 6'd1;
          fma0_vector_empty_q <= fma0_vec_is_one;
        end
        default: begin end
      endcase
    end
  end

  // 将 lane 的请求字段按 package 记录打包，流水和返回 FIFO 由专用模块统一管理。
  assign fma_lane_req[0] = '{valid:fma0_s_valid, a:fma0_s_a, b:fma0_s_b,
      c:fma0_s_c, a_i32:fma0_s_a_i32,
      fraction_bits:fma0_s_a_fraction_bits, tag:fma0_s_tag};
  assign fma_lane_req[1] = '{valid:fma1_s_valid, a:fma1_s_a, b:fma1_s_b,
      c:fma1_s_c, a_i32:fma1_s_a_i32,
      fraction_bits:fma1_s_a_fraction_bits, tag:fma1_s_tag};
  npu_complex_fma_pair_pipeline #(
    .NATIVE_INPUT_FAST_PATH(NATIVE_FMA_FAST_PATH),
    .ENABLE_FP16(ENABLE_FP16_MIXED_PIPELINE)
  ) u_fma_pair_pipeline (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(fp_arith_clear),
    .fp16_i((mixed_selected_q && mixed_fp16_q) ||
            (sum_selected_q && sum_fp16_q)),
    .req_i(fma_lane_req), .req_ready_o({fma1_s_ready,fma0_s_ready}),
    .rsp_o(fma_lane_rsp), .rsp_ready_i({fma1_m_ready,fma0_m_ready})
  );
  assign fma0_m_valid = fma_lane_rsp[0].valid;
  assign fma0_m_result = fma_lane_rsp[0].result;
  assign fma0_m_tag = fma_lane_rsp[0].tag;
  assign fma1_m_valid = fma_lane_rsp[1].valid;
  assign fma1_m_result = fma_lane_rsp[1].result;
  assign fma1_m_tag = fma_lane_rsp[1].tag;

  assign rsp_o.datapath_math_operand0 = datapath_math_operand0;
  assign rsp_o.datapath_math_operand1 = datapath_math_operand1;
  assign rsp_o.datapath_math_operation = datapath_math_operation;
  assign rsp_o.datapath_math_req_valid = datapath_math_req_valid;
  assign rsp_o.datapath_math_rsp_ready = datapath_math_rsp_ready;
  assign rsp_o.dynamic_fma0_req_ready = dynamic_fma0_req_ready;
  assign rsp_o.dynamic_fma0_rsp_result = dynamic_fma0_rsp_result;
  assign rsp_o.dynamic_fma0_rsp_tag = dynamic_fma0_rsp_tag;
  assign rsp_o.dynamic_fma0_rsp_valid = dynamic_fma0_rsp_valid;
  assign rsp_o.dynamic_fma1_req_ready = dynamic_fma1_req_ready;
  assign rsp_o.dynamic_fma1_rsp_result = dynamic_fma1_rsp_result;
  assign rsp_o.dynamic_fma1_rsp_tag = dynamic_fma1_rsp_tag;
  assign rsp_o.dynamic_fma1_rsp_valid = dynamic_fma1_rsp_valid;
  assign rsp_o.dynamic_math_req_ready = dynamic_math_req_ready;
  assign rsp_o.dynamic_math_result = dynamic_math_result;
  assign rsp_o.dynamic_math_rsp_valid = dynamic_math_rsp_valid;
  assign rsp_o.fp32_add0_req_ready = fp32_add0_req_ready;
  assign rsp_o.fp32_add0_rsp_result = fp32_add0_rsp_result;
  assign rsp_o.fp32_add0_rsp_tag = fp32_add0_rsp_tag;
  assign rsp_o.fp32_add0_rsp_valid = fp32_add0_rsp_valid;
  assign rsp_o.fp32_add1_req_ready = fp32_add1_req_ready;
  assign rsp_o.fp32_add1_rsp_result = fp32_add1_rsp_result;
  assign rsp_o.fp32_add1_rsp_tag = fp32_add1_rsp_tag;
  assign rsp_o.fp32_add1_rsp_valid = fp32_add1_rsp_valid;
  assign rsp_o.fp_alu_req_ready = fp_alu_req_ready;
  assign rsp_o.fp_alu_rsp_result = fp_alu_rsp_result;
  assign rsp_o.fp_alu_rsp_valid = fp_alu_rsp_valid;
  assign rsp_o.hsum_fma0_req_ready = hsum_fma0_req_ready;
  assign rsp_o.hsum_fma0_rsp_result = hsum_fma0_rsp_result;
  assign rsp_o.hsum_fma0_rsp_tag = hsum_fma0_rsp_tag;
  assign rsp_o.hsum_fma0_rsp_valid = hsum_fma0_rsp_valid;
  assign rsp_o.hsum_fma1_req_ready = hsum_fma1_req_ready;
  assign rsp_o.hsum_fma1_rsp_result = hsum_fma1_rsp_result;
  assign rsp_o.hsum_fma1_rsp_tag = hsum_fma1_rsp_tag;
  assign rsp_o.hsum_fma1_rsp_valid = hsum_fma1_rsp_valid;
  assign rsp_o.mac_fma0_req_ready = mac_fma0_req_ready;
  assign rsp_o.mac_fma0_rsp_result = mac_fma0_rsp_result;
  assign rsp_o.mac_fma0_rsp_tag = mac_fma0_rsp_tag;
  assign rsp_o.mac_fma0_rsp_valid = mac_fma0_rsp_valid;
  assign rsp_o.mac_fma1_req_ready = mac_fma1_req_ready;
  assign rsp_o.mac_fma1_rsp_result = mac_fma1_rsp_result;
  assign rsp_o.mac_fma1_rsp_tag = mac_fma1_rsp_tag;
  assign rsp_o.mac_fma1_rsp_valid = mac_fma1_rsp_valid;
  assign rsp_o.math_req_ready = math_req_ready;
  assign rsp_o.math_rsp_result = math_rsp_result;
  assign rsp_o.math_rsp_valid = math_rsp_valid;
  assign rsp_o.mixed_fma0_req_ready = mixed_fma0_req_ready;
  assign rsp_o.mixed_fma0_rsp_result = mixed_fma0_rsp_result;
  assign rsp_o.mixed_fma0_rsp_tag = mixed_fma0_rsp_tag;
  assign rsp_o.mixed_fma0_rsp_valid = mixed_fma0_rsp_valid;
  assign rsp_o.mixed_fma1_req_ready = mixed_fma1_req_ready;
  assign rsp_o.mixed_fma1_rsp_result = mixed_fma1_rsp_result;
  assign rsp_o.mixed_fma1_rsp_tag = mixed_fma1_rsp_tag;
  assign rsp_o.mixed_fma1_rsp_valid = mixed_fma1_rsp_valid;
  assign rsp_o.online_fma_req_ready = online_fma_req_ready;
  assign rsp_o.online_fma_rsp_result = online_fma_rsp_result;
  assign rsp_o.online_fma_rsp_tag = online_fma_rsp_tag;
  assign rsp_o.online_fma_rsp_valid = online_fma_rsp_valid;
  assign rsp_o.online_math_req_ready = online_math_req_ready;
  assign rsp_o.online_math_result = online_math_result;
  assign rsp_o.online_math_rsp_valid = online_math_rsp_valid;
  assign rsp_o.rms_math_req_ready = rms_math_req_ready;
  assign rsp_o.rms_math_result = rms_math_result;
  assign rsp_o.rms_math_rsp_valid = rms_math_rsp_valid;
  assign rsp_o.sum_accum_req_ready = sum_accum_req_ready;
  assign rsp_o.sum_accum_rsp_result = sum_accum_rsp_result;
  assign rsp_o.sum_accum_rsp_tag = sum_accum_rsp_tag;
  assign rsp_o.sum_accum_rsp_valid = sum_accum_rsp_valid;
  assign rsp_o.sum_pair_req_ready = sum_pair_req_ready;
  assign rsp_o.sum_pair_rsp_result = sum_pair_rsp_result;
  assign rsp_o.sum_pair_rsp_tag = sum_pair_rsp_tag;
  assign rsp_o.sum_pair_rsp_valid = sum_pair_rsp_valid;
endmodule
