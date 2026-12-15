// Complex 共享 FMA 通道扩展与配对模块：
// - PHYSICAL_PIPELINES == LOGICAL_LANES（如 8-lane/4-lane 全物理配置）：复用外部两条物理 FMA，
//   补齐其余物理 lane，保持原子发射与退休，同时将锁步附加通道的响应缓冲合并为单控制 FIFO 以压缩面积。
// - PHYSICAL_PIPELINES == 2 && LOGICAL_LANES == 4：两拍时分复用外部双 FMA，按相位标记拼回四通道。
module npu_complex_fma_pair_share #(
  parameter int unsigned PHYSICAL_PIPELINES = 2,
  parameter int unsigned LOGICAL_LANES = 4,
  parameter bit REGISTER_QUAD_REQUEST = 1'b0,
  parameter bit NATIVE_INPUT_FAST_PATH = 1'b0
) (
  input  wire                        clk_i,      // 时钟
  input  wire                        reset_n,    // 低有效异步复位
  input  wire                        clear_i,    // 任务边界同步清除
  input  wire [LOGICAL_LANES-1:0]    s_valid_i,  // 上游多通道请求有效
  output wire [LOGICAL_LANES-1:0]    s_ready_o,  // 上游多通道请求就绪
  input  wire [LOGICAL_LANES*64-1:0] s_a_i,      // 上游操作数 A
  input  wire [LOGICAL_LANES*64-1:0] s_b_i,      // 上游操作数 B
  input  wire [LOGICAL_LANES*64-1:0] s_c_i,      // 上游操作数 C
  input  wire [LOGICAL_LANES*6-1:0]  s_tag_i,    // 上游返回标记
  output wire [LOGICAL_LANES-1:0]    m_valid_o,  // 下游多通道响应有效
  input  wire [LOGICAL_LANES-1:0]    m_ready_i,  // 下游多通道响应就绪
  output wire [LOGICAL_LANES*64-1:0] m_result_o, // 下游多通道结果
  output wire [LOGICAL_LANES*6-1:0]  m_tag_o,    // 下游多通道返回标记
  output wire [1:0]                  p_valid_o,  // 外部物理 FMA 双通道请求有效
  input  wire [1:0]                  p_ready_i,  // 外部物理 FMA 双通道请求就绪
  output wire [127:0]                p_a_o,      // 外部物理 FMA 操作数 A
  output wire [127:0]                p_b_o,      // 外部物理 FMA 操作数 B
  output wire [127:0]                p_c_o,      // 外部物理 FMA 操作数 C
  output wire [45:0]                 p_tag_o,    // 外部物理 FMA 返回标记
  input  wire [1:0]                  r_valid_i,  // 外部物理 FMA 双通道响应有效
  output wire [1:0]                  r_ready_o,  // 外部物理 FMA 双通道响应就绪
  input  wire [127:0]                r_result_i, // 外部物理 FMA 结果
  input  wire [45:0]                 r_tag_i     // 外部物理 FMA 返回标记
);
  initial if ((LOGICAL_LANES!=4 && LOGICAL_LANES!=8) ||
      (PHYSICAL_PIPELINES!=LOGICAL_LANES && !(PHYSICAL_PIPELINES==2 && LOGICAL_LANES==4)))
    $fatal(1,"invalid online logical/physical FMA geometry");
  generate if (PHYSICAL_PIPELINES == LOGICAL_LANES) begin : g_quad
    // 复用外部两条 FMA，补齐 4/8 个物理 lane；整组原子发射和退休，
    // 不改变每个分子的逐 score 累加顺序，也不增加 L1 数据端口。
    localparam int unsigned EXTRA_LANES = LOGICAL_LANES - 2;
    logic request_valid_q;
    logic [LOGICAL_LANES*64-1:0] a_q, b_q, c_q;
    logic [LOGICAL_LANES*6-1:0] tag_q;
    wire [EXTRA_LANES-1:0] extra_ready;
    wire [EXTRA_LANES-1:0] extra_raw_valid;
    wire [EXTRA_LANES*64-1:0] extra_raw_result;
    wire [EXTRA_LANES*6-1:0] extra_raw_tag;
    wire extra_fifo_ready;
    wire extra_fifo_valid;
    wire unused_extra_fifo_empty;
    wire [EXTRA_LANES*64-1:0] extra_result;
    wire [EXTRA_LANES*6-1:0] extra_tag;
    // 所有附加物理 lane (g_extra[0..EXTRA_LANES-1]) 共享同一 clear/issue/retire 且固定 FP32 模式，
    // 严格锁步运行；合并为单个宽位锁步响应 FIFO，消除重复的 FIFO 控制寄存器与指针逻辑。
    wire all_lanes_ready = (&p_ready_i) && extra_ready[0] && !clear_i;
    wire issue = request_valid_q && all_lanes_ready;
    wire valid = (&r_valid_i) && extra_fifo_valid && !clear_i;
    wire all_m_ready = &m_ready_i;
    wire retire = valid && all_m_ready;
`ifndef SYNTHESIS
    always_ff @(posedge clk_i or negedge reset_n) if (reset_n && !clear_i) begin
      assert (extra_ready == {EXTRA_LANES{extra_ready[0]}})
        else $fatal(1, "extra FMA lanes ready lockstep mismatch");
      assert (extra_raw_valid == {EXTRA_LANES{extra_raw_valid[0]}})
        else $fatal(1, "extra FMA lanes valid lockstep mismatch");
    end
`endif
    assign p_valid_o = {2{issue}};
    assign p_a_o = a_q[127:0];
    assign p_b_o = b_q[127:0];
    assign p_c_o = c_q[127:0];
    assign m_valid_o = {LOGICAL_LANES{valid}};
    assign m_result_o = {extra_result, r_result_i};
    assign m_tag_o = {extra_tag, r_tag_i[23+:6], r_tag_i[0+:6]};
    assign r_ready_o = {2{retire}};
    for (genvar p = 0; p < 2; p++)
      assign p_tag_o[23*p+:23] = {17'd0, tag_q[6*p+:6]};
    for (genvar lane = 0; lane < EXTRA_LANES; lane++) begin : g_extra
      npu_mixed_fma_pipeline #(.TAG_WIDTH(6), .FP16_LANES(1),
        .NATIVE_INPUT_FAST_PATH(NATIVE_INPUT_FAST_PATH)) u_fma(
        .clk_i(clk_i), .reset_n(reset_n), .clear_i(clear_i),
        .s_valid_i(issue), .s_ready_o(extra_ready[lane]), .s_fp16_i(1'b0),
        .s_a_i(a_q[128+64*lane+:64]), .s_b_i(b_q[128+64*lane+:64]),
        .s_c_i(c_q[128+64*lane+:64]), .s_a_i32_i(1'b0), .s_a_fraction_bits_i(5'd0),
        .s_tag_i(tag_q[12+6*lane+:6]),
        .m_valid_o(extra_raw_valid[lane]), .m_ready_i(extra_fifo_ready),
        .m_result_o(extra_raw_result[64*lane+:64]), .m_tag_o(extra_raw_tag[6*lane+:6]));
    end
    // 单控制宽位响应 FIFO：与外部 pair 的响应 FIFO 对齐，避免较早返回的两条流水每隔一段便整体冻结。
    npu_sync_fifo #(
      .WIDTH(EXTRA_LANES * 70),
      .DEPTH(2),
      .CUT_READY(1'b1),
      .CIRCULAR_DEPTH2(1'b1)
    ) u_extra_result_fifo (
      .clk_i(clk_i),
      .reset_n(reset_n),
      .clear_i(clear_i),
      .s_valid_i(extra_raw_valid[0]),
      .s_ready_o(extra_fifo_ready),
      .s_data_i({extra_raw_tag, extra_raw_result}),
      .m_valid_o(extra_fifo_valid),
      .m_ready_i(retire),
      .m_data_o({extra_tag, extra_result}),
      .empty_after_o(unused_extra_fifo_empty)
    );
    if (REGISTER_QUAD_REQUEST) begin : g_request_cut
      wire accept = (&s_valid_i) && s_ready_o[0];
      // 缓冲模式下，空槽或当拍可发射即接受新请求。
      assign s_ready_o = {LOGICAL_LANES{(!request_valid_q || all_lanes_ready) && !clear_i}};
      always_ff @(posedge clk_i or negedge reset_n) begin
        if (!reset_n) request_valid_q <= 1'b0;
        else if (clear_i) request_valid_q <= 1'b0;
        else if (accept) request_valid_q <= 1'b1;
        else if (issue) request_valid_q <= 1'b0;
      end
      always_ff @(posedge clk_i) if (accept) begin
        a_q <= s_a_i; b_q <= s_b_i; c_q <= s_c_i; tag_q <= s_tag_i;
      end
    end else begin : g_direct_request
      // PV 端已有同步 RAM 操作数保持；直连模式下 s_ready_o 仅取决于下游物理就绪，
      // 切断 s_valid_i -> s_ready_o 组合耦合，不增加反馈环延迟。
      assign s_ready_o = {LOGICAL_LANES{all_lanes_ready}};
      assign request_valid_q = (&s_valid_i);
      assign a_q = s_a_i; assign b_q = s_b_i; assign c_q = s_c_i; assign tag_q = s_tag_i;
    end
  end else begin : g_pair
    logic request_valid_q, request_second_q;
    logic [255:0] a_q, b_q, c_q;
    logic [23:0] tag_q;
    logic first_valid_q;
    logic [127:0] first_result_q;
    logic [11:0] first_tag_q;
    wire pair_issue = request_valid_q && (&p_ready_i) && !clear_i;
    wire quad_ready = !request_valid_q || (pair_issue && request_second_q);
    wire quad_accept = (&s_valid_i) && quad_ready && !clear_i;
    wire response_pair = (&r_valid_i) && !clear_i;
    wire response_second = r_tag_i[6];
    wire quad_response = response_pair && response_second && first_valid_q;
    wire response_ready = response_second ? (first_valid_q && (&m_ready_i))
                                          : !first_valid_q;
    wire response_accept = response_pair && response_ready;

    assign s_ready_o = {4{quad_ready && !clear_i}};
    assign p_valid_o = {2{pair_issue}};
    assign p_a_o = request_second_q ? a_q[255:128] : a_q[127:0];
    assign p_b_o = request_second_q ? b_q[255:128] : b_q[127:0];
    assign p_c_o = request_second_q ? c_q[255:128] : c_q[127:0];
    for (genvar port_index = 0; port_index < 2; port_index++) begin : g_tags
      assign p_tag_o[23*port_index +: 23] = {16'd0, request_second_q,
          request_second_q ? tag_q[12+6*port_index +: 6]
                           : tag_q[6*port_index +: 6]};
      assign m_tag_o[12+6*port_index +: 6] = r_tag_i[23*port_index +: 6];
    end
    assign r_ready_o = {2{response_ready && response_pair}};
    assign m_valid_o = {4{quad_response}};
    assign m_result_o = {r_result_i, first_result_q};
    assign m_tag_o[11:0] = first_tag_q;

    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin
        request_valid_q <= 1'b0;
        request_second_q <= 1'b0;
        first_valid_q <= 1'b0;
      end else if (clear_i) begin
        request_valid_q <= 1'b0;
        request_second_q <= 1'b0;
        first_valid_q <= 1'b0;
      end else begin
        if (pair_issue) begin
          request_second_q <= !request_second_q;
          if (request_second_q) request_valid_q <= 1'b0;
        end
        if (quad_accept) begin
          request_valid_q <= 1'b1;
          request_second_q <= 1'b0;
        end
        if (response_accept && !response_second) first_valid_q <= 1'b1;
        if (response_accept && response_second) first_valid_q <= 1'b0;
      end
    end
    always_ff @(posedge clk_i) begin
      if (quad_accept) begin
        a_q <= s_a_i; b_q <= s_b_i; c_q <= s_c_i; tag_q <= s_tag_i;
      end
      if (response_accept && !response_second) begin
        first_result_q <= r_result_i;
        first_tag_q <= {r_tag_i[23 +: 6], r_tag_i[0 +: 6]};
      end
    end
`ifndef SYNTHESIS
    always_ff @(posedge clk_i) if (reset_n && !clear_i && response_pair) begin
      assert (r_tag_i[6] == r_tag_i[29])
        else $fatal(1, "shared FMA response pair phase mismatch");
      if (response_accept)
        assert (response_second == first_valid_q)
          else $fatal(1, "shared FMA response order mismatch");
    end
`endif
  end endgenerate
endmodule
