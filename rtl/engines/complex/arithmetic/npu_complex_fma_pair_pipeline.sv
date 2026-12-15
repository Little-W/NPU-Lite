// Complex 共享双通道物理 FMA 流水线封装：两条物理 FMA 并行执行，各自配备两项响应 FIFO。
module npu_complex_fma_pair_pipeline #(
  parameter bit ENABLE_FP16 = 1'b1,
  parameter int unsigned PHYSICAL_PIPELINES = 2,
  parameter int unsigned FP16_ELEMENTS = 4,
  parameter bit NATIVE_INPUT_FAST_PATH = 1'b0
) (
  input  wire                                                clk_i,       // 时钟
  input  wire                                                reset_n,     // 低有效异步复位
  input  wire                                                clear_i,     // 任务边界同步清除
  input  wire                                                fp16_i,      // FP16 打包模式标志
  input  wire npu_complex_fma_lane_pkg::npu_complex_fma_lane_req_t req_i [2],  // 双通道请求输入
  output wire [1:0]                                          req_ready_o, // 双通道请求就绪
  output wire npu_complex_fma_lane_pkg::npu_complex_fma_lane_rsp_t rsp_o [2],  // 双通道响应输出
  input  wire [1:0]                                          rsp_ready_i  // 双通道响应就绪
);
  import npu_complex_fma_lane_pkg::*;
  logic [1:0] pipe_valid, pipe_ready;
  logic [1:0][63:0] pipe_result;
  logic [1:0][22:0] pipe_tag;
  logic [1:0] fifo_valid;
  logic [1:0][86:0] fifo_data;

  // 请求按 lane 独立握手；返回 FIFO 吸收客户端短暂回压，tag 保持与结果对应。
  npu_complex_shared_fma_pipeline #(
    .PHYSICAL_PIPELINES(PHYSICAL_PIPELINES), .FP16_ELEMENTS(FP16_ELEMENTS),
    .NATIVE_INPUT_FAST_PATH(NATIVE_INPUT_FAST_PATH)
  ) u_shared_fma (
    .clk_i(clk_i), .reset_n(reset_n), .clear_i(clear_i), .fp16_i(ENABLE_FP16 && fp16_i),
    .s_valid_i({req_i[1].valid,req_i[0].valid}),
    .s_ready_o(req_ready_o),
    .s_a_i({req_i[1].a,req_i[0].a}),
    .s_b_i({req_i[1].b,req_i[0].b}),
    .s_c_i({req_i[1].c,req_i[0].c}),
    .s_a_i32_i({req_i[1].a_i32,req_i[0].a_i32}),
    .s_fraction_i({req_i[1].fraction_bits,req_i[0].fraction_bits}),
    .s_tag_i({req_i[1].tag,req_i[0].tag}),
    .m_valid_o(pipe_valid), .m_ready_i(pipe_ready),
    .m_result_o(pipe_result), .m_tag_o(pipe_tag)
  );

  for (genvar lane=0; lane<2; lane++) begin : g_response_cut
    // 返回头数据固定在寄存器中，避免循环头选择位跨共享数学fabric驱动PV RAM数据口。
    // 深度、CUT_READY和每拍退休能力保持不变；代价仅为87-bit尾到头的本地复制。
    npu_sync_fifo #(.WIDTH(87), .DEPTH(2), .CUT_READY(1'b1),
                    .CIRCULAR_DEPTH2(1'b0)) u_result_fifo (
      .clk_i(clk_i), .reset_n(reset_n), .clear_i(clear_i),
      .s_valid_i(pipe_valid[lane]), .s_ready_o(pipe_ready[lane]),
      .s_data_i({pipe_tag[lane],pipe_result[lane]}),
      .m_valid_o(fifo_valid[lane]), .m_ready_i(rsp_ready_i[lane]),
      .m_data_o(fifo_data[lane]), .empty_after_o()
    );
    assign {rsp_o[lane].tag,rsp_o[lane].result} = fifo_data[lane];
    assign rsp_o[lane].valid = fifo_valid[lane];
  end
endmodule
