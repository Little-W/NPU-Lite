/* Four atomic logical FP32 requests use two existing physical FMA pipelines.
 * One registered quad is issued as two pairs. Ordered physical responses are
 * joined back into an atomic quad, preserving each client's tag and lane.
 * No arithmetic, opcode knowledge, RAM or task-specific constants live here.
 */
module npu_complex_fma_pair_share #(
  parameter int unsigned PHYSICAL_PIPELINES = 2
) (
  input logic clk_i, reset_n, clear_i,
  input logic [3:0] s_valid_i,
  output logic [3:0] s_ready_o,
  input logic [255:0] s_a_i, s_b_i, s_c_i,
  input logic [23:0] s_tag_i,
  output logic [3:0] m_valid_o,
  input logic [3:0] m_ready_i,
  output logic [255:0] m_result_o,
  output logic [23:0] m_tag_o,
  output logic [1:0] p_valid_o,
  input logic [1:0] p_ready_i,
  output logic [127:0] p_a_o, p_b_o, p_c_o,
  output logic [45:0] p_tag_o,
  input logic [1:0] r_valid_i,
  output logic [1:0] r_ready_o,
  input logic [127:0] r_result_i,
  input logic [45:0] r_tag_i
);
  initial if (PHYSICAL_PIPELINES != 2 && PHYSICAL_PIPELINES != 4)
    $fatal(1,"online FMA group requires two or four physical pipelines");
  generate if (PHYSICAL_PIPELINES == 4) begin : g_quad
    // 复用外部两条 FMA，再补两条 FP32 流水。四 lane 原子发射/退休，
    // 不改变每个分子的逐 score 累加顺序，也不增加 L1 数据端口。
    logic request_valid_q;
    logic [255:0] a_q,b_q,c_q;
    logic [23:0] tag_q;
    wire [1:0] extra_ready,extra_valid;
    wire [127:0] extra_result;
    wire [11:0] extra_tag;
    wire issue=request_valid_q && (&p_ready_i) && (&extra_ready) && !clear_i;
    wire accept=(&s_valid_i) && s_ready_o[0];
    wire valid=(&r_valid_i) && (&extra_valid) && !clear_i;
    wire retire=valid && (&m_ready_i);
    assign s_ready_o={4{(!request_valid_q || issue) && !clear_i}};
    assign p_valid_o={2{issue}};
    assign p_a_o=a_q[127:0];assign p_b_o=b_q[127:0];assign p_c_o=c_q[127:0];
    assign m_valid_o={4{valid}};
    assign m_result_o={extra_result,r_result_i};
    assign m_tag_o={extra_tag,r_tag_i[23+:6],r_tag_i[0+:6]};
    assign r_ready_o={2{retire}};
    for(genvar lane=0;lane<2;lane++)begin:g_extra
      assign p_tag_o[23*lane+:23]={17'd0,tag_q[6*lane+:6]};
      npu_mixed_fma_pipeline #(.TAG_WIDTH(6),.FP16_LANES(1)) u_fma(
        .clk_i,.reset_n,.clear_i,
        .s_valid_i(issue),.s_ready_o(extra_ready[lane]),.s_fp16_i(1'b0),
        .s_a_i(a_q[128+64*lane+:64]),.s_b_i(b_q[128+64*lane+:64]),
        .s_c_i(c_q[128+64*lane+:64]),.s_a_i32_i(1'b0),.s_a_fraction_bits_i(5'd0),
        .s_tag_i(tag_q[12+6*lane+:6]),
        .m_valid_o(extra_valid[lane]),.m_ready_i(retire),
        .m_result_o(extra_result[64*lane+:64]),.m_tag_o(extra_tag[6*lane+:6]));
    end
    always_ff @(posedge clk_i or negedge reset_n)begin
      if(!reset_n)request_valid_q<=1'b0;
      else if(clear_i)request_valid_q<=1'b0;
      else if(accept)request_valid_q<=1'b1;
      else if(issue)request_valid_q<=1'b0;
    end
    always_ff @(posedge clk_i)if(accept)begin
      a_q<=s_a_i;b_q<=s_b_i;c_q<=s_c_i;tag_q<=s_tag_i;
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
