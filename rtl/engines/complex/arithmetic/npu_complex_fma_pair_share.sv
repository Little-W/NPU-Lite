/* Four atomic logical FP32 requests use two existing physical FMA pipelines.
 * One registered quad is issued as two pairs. Ordered physical responses are
 * joined back into an atomic quad, preserving each client's tag and lane.
 * No arithmetic, opcode knowledge, RAM or task-specific constants live here.
 */
module npu_complex_fma_pair_share #(
  parameter int unsigned PHYSICAL_PIPELINES = 2,
  parameter int unsigned LOGICAL_LANES = 4,
  parameter bit REGISTER_QUAD_REQUEST = 1'b0,
  parameter bit NATIVE_INPUT_FAST_PATH = 1'b0
) (
  input logic clk_i, reset_n, clear_i,
  input logic [LOGICAL_LANES-1:0] s_valid_i,
  output logic [LOGICAL_LANES-1:0] s_ready_o,
  input logic [LOGICAL_LANES*64-1:0] s_a_i, s_b_i, s_c_i,
  input logic [LOGICAL_LANES*6-1:0] s_tag_i,
  output logic [LOGICAL_LANES-1:0] m_valid_o,
  input logic [LOGICAL_LANES-1:0] m_ready_i,
  output logic [LOGICAL_LANES*64-1:0] m_result_o,
  output logic [LOGICAL_LANES*6-1:0] m_tag_o,
  output logic [1:0] p_valid_o,
  input logic [1:0] p_ready_i,
  output logic [127:0] p_a_o, p_b_o, p_c_o,
  output logic [45:0] p_tag_o,
  input logic [1:0] r_valid_i,
  output logic [1:0] r_ready_o,
  input logic [127:0] r_result_i,
  input logic [45:0] r_tag_i
);
  initial if ((LOGICAL_LANES!=4 && LOGICAL_LANES!=8) ||
      (PHYSICAL_PIPELINES!=LOGICAL_LANES && !(PHYSICAL_PIPELINES==2 && LOGICAL_LANES==4)))
    $fatal(1,"invalid online logical/physical FMA geometry");
  generate if (PHYSICAL_PIPELINES == LOGICAL_LANES) begin : g_quad
    // 复用外部两条FMA，补齐4/8个物理lane；整组原子发射和退休，
    // 不改变每个分子的逐 score 累加顺序，也不增加 L1 数据端口。
    logic request_valid_q;
    logic [LOGICAL_LANES*64-1:0] a_q,b_q,c_q;
    logic [LOGICAL_LANES*6-1:0] tag_q;
    wire [LOGICAL_LANES-3:0] extra_ready,extra_valid;
    wire [(LOGICAL_LANES-2)*64-1:0] extra_result;
    wire [(LOGICAL_LANES-2)*6-1:0] extra_tag;
    wire issue=request_valid_q && (&p_ready_i) && (&extra_ready) && !clear_i;
    wire accept=(&s_valid_i) && s_ready_o[0];
    wire valid=(&r_valid_i) && (&extra_valid) && !clear_i;
    wire retire=valid && (&m_ready_i);
    assign s_ready_o={LOGICAL_LANES{(!request_valid_q || issue) && !clear_i}};
    assign p_valid_o={2{issue}};
    assign p_a_o=a_q[127:0];assign p_b_o=b_q[127:0];assign p_c_o=c_q[127:0];
    assign m_valid_o={LOGICAL_LANES{valid}};
    assign m_result_o={extra_result,r_result_i};
    assign m_tag_o={extra_tag,r_tag_i[23+:6],r_tag_i[0+:6]};
    assign r_ready_o={2{retire}};
    for(genvar p=0;p<2;p++)assign p_tag_o[23*p+:23]={17'd0,tag_q[6*p+:6]};
    for(genvar lane=0;lane<LOGICAL_LANES-2;lane++)begin:g_extra
      wire raw_valid,raw_ready;
      wire [63:0] raw_result;
      wire [5:0] raw_tag;
      npu_mixed_fma_pipeline #(.TAG_WIDTH(6),.FP16_LANES(1),
        .NATIVE_INPUT_FAST_PATH(NATIVE_INPUT_FAST_PATH)) u_fma(
        .clk_i,.reset_n,.clear_i,
        .s_valid_i(issue),.s_ready_o(extra_ready[lane]),.s_fp16_i(1'b0),
        .s_a_i(a_q[128+64*lane+:64]),.s_b_i(b_q[128+64*lane+:64]),
        .s_c_i(c_q[128+64*lane+:64]),.s_a_i32_i(1'b0),.s_a_fraction_bits_i(5'd0),
        .s_tag_i(tag_q[12+6*lane+:6]),
        .m_valid_o(raw_valid),.m_ready_i(raw_ready),
        .m_result_o(raw_result),.m_tag_o(raw_tag));
      // 与外部pair的响应FIFO对齐，避免较早返回的两条流水每隔一段便整体冻结。
      npu_sync_fifo #(.WIDTH(70),.DEPTH(2),.CUT_READY(1'b1),.CIRCULAR_DEPTH2(1'b1)) u_result_fifo(
        .clk_i,.reset_n,.clear_i,.s_valid_i(raw_valid),.s_ready_o(raw_ready),
        .s_data_i({raw_tag,raw_result}),.m_valid_o(extra_valid[lane]),.m_ready_i(retire),
        .m_data_o({extra_tag[6*lane+:6],extra_result[64*lane+:64]}),.empty_after_o());
    end
    if(REGISTER_QUAD_REQUEST)begin:g_request_cut
    always_ff @(posedge clk_i or negedge reset_n)begin
      if(!reset_n)request_valid_q<=1'b0;
      else if(clear_i)request_valid_q<=1'b0;
      else if(accept)request_valid_q<=1'b1;
      else if(issue)request_valid_q<=1'b0;
    end
    always_ff @(posedge clk_i)if(accept)begin
      a_q<=s_a_i;b_q<=s_b_i;c_q<=s_c_i;tag_q<=s_tag_i;
    end
    end else begin:g_direct_request
      // PV端已有同步RAM操作数保持；直连FMA输入寄存器，减少反馈环一拍。
      assign request_valid_q=(&s_valid_i);
      assign a_q=s_a_i;assign b_q=s_b_i;assign c_q=s_c_i;assign tag_q=s_tag_i;
    end
  end else begin:g_pair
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
  for (genvar port_index=0; port_index<2; port_index++) begin : g_tags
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
