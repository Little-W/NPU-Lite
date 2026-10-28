// 仅用于OOC物理核验：用真实同域FF提供父模块时钟/数据上下文。
// 不是协议仿真器，不进入SoC生产文件表；不允许凭此替代完整SoC时序验收。
module npu_complex_timing_context #(
  parameter int ONLINE_LANES=4,
  parameter bit USE_MMCM=0,
  parameter bit NATIVE_FMA_FAST_PATH=1'b1,
  parameter bit ENABLE_GENERIC_SUM_STREAMS=1,
  parameter bit ENABLE_GENERIC_SOFTMAX_STAT=1,
  parameter bit ENABLE_LEGACY_SLOW_CONTROLLER=1,
  parameter bit ENABLE_QWEN_NORM_ONLY_CONTROLLER=0,
  parameter bit ENABLE_FP16_MIXED_PIPELINE=1,
  parameter bit ENABLE_MIXED_FMA_STREAM=1,
  parameter int unsigned RMS_A8_CACHE_DEPTH=2048
)(input logic clk_i,reset_n,output logic [63:0] activity_o);
  wire core_clk,clock_locked;
  if(USE_MMCM)begin:g_mmcm
    npu_ooc_clock_context u_clock(.clk_i,.reset_n,.clk_o(core_clk),.locked_o(clock_locked));
  end else begin:g_direct_clock
    assign core_clk=clk_i;assign clock_locked=1'b1;
  end
  typedef struct packed {
    logic pv_read_ready,pv_read_rsp_valid;
    logic [127:0] pv_read_rsp_data;logic [2:0] pv_read_rsp_status;
    logic external_write_hazard,task_valid;
    logic [7:0] opcode;
    logic [11:0] command_id;
    logic [2047:0] desc;
    logic done_ready,l1_req_ready,l1_rsp_valid;
    logic [63:0] l1_rsp_rdata;
    logic [2:0] l1_rsp_status;
    logic l1_write_req_ready,l1_write_rsp_valid;
    logic [2:0] l1_write_rsp_status;
  } stimulus_t;
  typedef struct packed {
    logic pv_read_valid,pv_read_rsp_ready;logic [20:0] pv_read_addr;
    logic write_intent;
    logic [20:0] write_intent_addr;
    logic task_ready,done_valid;
    logic [7:0] done_status;
    logic [47:0] done_fault_addr;
    logic [63:0] done_progress;
    npu_rtl_pkg::npu_numeric_event_t numeric_event;
    logic l1_req_valid,l1_req_write;
    logic [20:0] l1_req_addr;
    logic [63:0] l1_req_wdata;
    logic [7:0] l1_req_wstrb;
    logic l1_rsp_ready,l1_write_req_valid;
    logic [20:0] l1_write_req_addr;
    logic [63:0] l1_write_req_wdata;
    logic [7:0] l1_write_req_wstrb;
    logic l1_write_rsp_ready;
  } response_t;
  localparam int INPUT_BITS=$bits(stimulus_t);
  localparam int OUTPUT_BITS=$bits(response_t);
  // 每个输入位有独立FF；禁止合并为少量广播源而改变边界扇出/时钟关系。
  (* dont_touch="true" *) logic [INPUT_BITS-1:0] input_q;
  logic [63:0] seed_q;
  // 仅核验壳：根reset作为同步数据采样，核复位由同域FF发出。
  // 核内异步复位的recovery/removal仍受约束，不把reset伪装成BUFG时钟。
  (* ASYNC_REG="TRUE" *) logic [1:0] reset_release_q=0;
  always_ff @(posedge core_clk)
    reset_release_q<=(!reset_n || !clock_locked) ? 2'b00 : {reset_release_q[0],1'b1};
  stimulus_t i;
  response_t o;
  logic [63:0] digest,activity_q;
  // 输出签名单独打一拍进IO寄存器；反馈留在核内，保持原1ns外部预算而不拖长跨芯片走线。
  // 此壳不参与生产接口，新增一拍仅改变核验签名的观察延迟，不掩蔽核内路径。
  (* IOB="TRUE" *) logic [63:0] output_q;
  assign activity_o=output_q;
  always_ff @(posedge core_clk)output_q<=activity_q;
  wire [OUTPUT_BITS-1:0] result_bits=o;
  assign i=stimulus_t'(input_q);
  always_ff @(posedge core_clk) begin
    if(!reset_release_q[1])begin input_q<='0;seed_q<=64'h13579bdf2468ace1;activity_q<=0;end
    else begin
      seed_q<={seed_q[62:0],seed_q[63]^seed_q[62]^seed_q[60]^seed_q[59]};
      for(integer b=0;b<INPUT_BITS;b=b+1)
        input_q[b]<=input_q[(b+1)%INPUT_BITS]^seed_q[b%64];
      activity_q<={activity_q[62:0],activity_q[63]}^digest;
    end
  end
  always_comb begin
    digest=0;
    for(integer b=0;b<OUTPUT_BITS;b=b+1)digest[b%64]^=result_bits[b];
  end
  // 保留完整通用核，不能用测试激励的相关性跨层折叠未触发的算子。
  (* dont_touch="true" *) npu_complex_engine #(
    .ONLINE_LANES(ONLINE_LANES),
    .NATIVE_FMA_FAST_PATH(NATIVE_FMA_FAST_PATH),
    .ENABLE_GENERIC_SUM_STREAMS(ENABLE_GENERIC_SUM_STREAMS),
    .ENABLE_GENERIC_SOFTMAX_STAT(ENABLE_GENERIC_SOFTMAX_STAT),
    .ENABLE_LEGACY_SLOW_CONTROLLER(ENABLE_LEGACY_SLOW_CONTROLLER),
    .ENABLE_QWEN_NORM_ONLY_CONTROLLER(ENABLE_QWEN_NORM_ONLY_CONTROLLER),
    .ENABLE_FP16_MIXED_PIPELINE(ENABLE_FP16_MIXED_PIPELINE),
    .ENABLE_MIXED_FMA_STREAM(ENABLE_MIXED_FMA_STREAM),
    .RMS_A8_CACHE_DEPTH(RMS_A8_CACHE_DEPTH)
  ) u_complex (
    .pv_read_valid_o(o.pv_read_valid),.pv_read_ready_i(i.pv_read_ready),.pv_read_addr_o(o.pv_read_addr),
    .pv_read_rsp_valid_i(i.pv_read_rsp_valid),.pv_read_rsp_ready_o(o.pv_read_rsp_ready),
    .pv_read_rsp_data_i(i.pv_read_rsp_data),.pv_read_rsp_status_i(i.pv_read_rsp_status),
    .clk_i(core_clk),.reset_n(reset_release_q[1]),.external_write_hazard_i(i.external_write_hazard),
    .write_intent_o(o.write_intent),.write_intent_addr_o(o.write_intent_addr),
    .task_valid_i(i.task_valid),.task_ready_o(o.task_ready),.opcode_i(i.opcode),
    .command_id_i(i.command_id),.desc_i(i.desc),.done_valid_o(o.done_valid),
    .done_ready_i(i.done_ready),.done_status_o(o.done_status),
    .done_fault_addr_o(o.done_fault_addr),.done_progress_o(o.done_progress),
    .numeric_event_o(o.numeric_event),.l1_req_valid_o(o.l1_req_valid),
    .l1_req_ready_i(i.l1_req_ready),.l1_req_write_o(o.l1_req_write),
    .l1_req_addr_o(o.l1_req_addr),.l1_req_wdata_o(o.l1_req_wdata),
    .l1_req_wstrb_o(o.l1_req_wstrb),.l1_rsp_valid_i(i.l1_rsp_valid),
    .l1_rsp_ready_o(o.l1_rsp_ready),.l1_rsp_rdata_i(i.l1_rsp_rdata),
    .l1_rsp_status_i(i.l1_rsp_status),.l1_write_req_valid_o(o.l1_write_req_valid),
    .l1_write_req_ready_i(i.l1_write_req_ready),.l1_write_req_addr_o(o.l1_write_req_addr),
    .l1_write_req_wdata_o(o.l1_write_req_wdata),.l1_write_req_wstrb_o(o.l1_write_req_wstrb),
    .l1_write_rsp_valid_i(i.l1_write_rsp_valid),.l1_write_rsp_ready_o(o.l1_write_rsp_ready),
    .l1_write_rsp_status_i(i.l1_write_rsp_status)
  );
endmodule
