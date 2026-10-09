// Two logical arithmetic request streams share one physical mixed FMA.
// Each input has a bounded stationary two-entry queue. Existing engine output
// FIFOs retain paired results; responses carry an owner bit through the pipe.
module npu_complex_shared_fma_pipeline (
  input logic clk_i,reset_n,clear_i,fp16_i,
  input logic [1:0] s_valid_i,
  output logic [1:0] s_ready_o,
  input logic [1:0][63:0] s_a_i,s_b_i,s_c_i,
  input logic [1:0] s_a_i32_i,
  input logic [1:0][4:0] s_fraction_i,
  input logic [1:0][22:0] s_tag_i,
  output logic [1:0] m_valid_o,
  input logic [1:0] m_ready_i,
  output logic [1:0][63:0] m_result_o,
  output logic [1:0][22:0] m_tag_o
);
  typedef struct packed {
    logic fp16;
    logic a_i32;
    logic [4:0] fraction_bits;
    logic [22:0] tag;
    logic [63:0] a,b,c;
  } request_t;
  logic [1:0] queue_valid,queue_ready;
  request_t head [0:1];
  logic round_robin_q, choice_valid_q, choice_q;
  wire selected = choice_valid_q ? choice_q :
      queue_valid[round_robin_q] ? round_robin_q : !round_robin_q;
  wire request_valid = |queue_valid;
  logic request_ready;
  request_t selected_head;
  assign selected_head=head[selected];
  assign queue_ready[0]=request_ready && request_valid && !selected;
  assign queue_ready[1]=request_ready && request_valid && selected;
  for(genvar owner=0;owner<2;owner++) begin : g_request_queue
    npu_sync_fifo #(.WIDTH($bits(request_t)),.DEPTH(2),
      .CIRCULAR_DEPTH2(1'b1),.CUT_READY(1'b1)) u_fifo (
      .clk_i(clk_i),.reset_n(reset_n),.clear_i(clear_i),
      .s_valid_i(s_valid_i[owner]),.s_ready_o(s_ready_o[owner]),
      .s_data_i({fp16_i,s_a_i32_i[owner],s_fraction_i[owner],s_tag_i[owner],
                 s_a_i[owner],s_b_i[owner],s_c_i[owner]}),
      .m_valid_o(queue_valid[owner]),.m_ready_i(queue_ready[owner]),
      .m_data_o(head[owner]),.empty_after_o()
    );
  end
  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n) begin
      round_robin_q<=1'b0; choice_valid_q<=1'b0; choice_q<=1'b0;
    end else if(clear_i) begin
      round_robin_q<=1'b0; choice_valid_q<=1'b0;
    end else if(request_valid) begin
      if(request_ready) begin
        round_robin_q<=!selected; choice_valid_q<=1'b0;
      end else begin choice_valid_q<=1'b1; choice_q<=selected; end
    end
  end
  logic response_valid;
  logic [63:0] result;
  logic [23:0] response_tag;
  wire response_ready=m_ready_i[response_tag[23]];
  assign m_valid_o[0]=response_valid && !response_tag[23];
  assign m_valid_o[1]=response_valid && response_tag[23];
  assign m_result_o={result,result};
  assign m_tag_o={response_tag[22:0],response_tag[22:0]};
  npu_mixed_fma_word_pipeline #(.TAG_WIDTH(24)) u_fma (
    .clk_i(clk_i),.reset_n(reset_n),.clear_i(clear_i),
    .s_valid_i(request_valid),.s_ready_o(request_ready),
    .s_fp16_i(selected_head.fp16),
    .s_a_i(selected_head.a),.s_b_i(selected_head.b),.s_c_i(selected_head.c),
    .s_a_i32_i(selected_head.a_i32),.s_a_fraction_bits_i(selected_head.fraction_bits),
    .s_tag_i({selected,selected_head.tag}),
    .m_valid_o(response_valid),.m_ready_i(response_ready),
    .m_result_o(result),.m_tag_o(response_tag)
  );
endmodule

// A logical four-element FP16 word uses two ordered two-element operations.
// FP32 remains one operation per cycle. Only the lower 32 bits of the
// arithmetic pipeline are consumed, so inactive FP16 lanes are removed by
// synthesis; NaN/subnormal/RNE and integer-conversion logic is unchanged.
module npu_mixed_fma_word_pipeline #(parameter int unsigned TAG_WIDTH=24)(
  input logic clk_i,reset_n,clear_i,
  input logic s_valid_i, output logic s_ready_o,
  input logic s_fp16_i,
  input logic [63:0] s_a_i,s_b_i,s_c_i,
  input logic s_a_i32_i,
  input logic [4:0] s_a_fraction_bits_i,
  input logic [TAG_WIDTH-1:0] s_tag_i,
  output logic m_valid_o,input logic m_ready_i,
  output logic [63:0] m_result_o,
  output logic [TAG_WIDTH-1:0] m_tag_o
);
  localparam logic [1:0] KIND_FP32=2'd0,KIND_FIRST=2'd1,KIND_LAST=2'd2;
  logic pending_q;
  logic [31:0] upper_a_q,upper_b_q,upper_c_q,lower_result_q;
  logic pending_i32_q;
  logic [4:0] pending_fraction_q;
  logic [TAG_WIDTH-1:0] pending_tag_q;
  wire core_ready,core_valid;
  wire [63:0] core_result;
  wire [TAG_WIDTH+1:0] core_tag;
  wire [1:0] core_kind=core_tag[TAG_WIDTH+1:TAG_WIDTH];
  wire core_response_ready=core_kind==KIND_FIRST || m_ready_i;
  wire input_fire=s_valid_i && s_ready_o;
  wire pending_fire=pending_q && core_ready && !clear_i;
  assign s_ready_o=!pending_q && core_ready && !clear_i;
  assign m_valid_o=core_valid && core_kind!=KIND_FIRST && !clear_i;
  assign m_tag_o=core_tag[TAG_WIDTH-1:0];
  assign m_result_o=core_kind==KIND_LAST
    ? {core_result[31:0],lower_result_q} : {32'd0,core_result[31:0]};

  always_ff @(posedge clk_i or negedge reset_n) begin
    if(!reset_n) pending_q<=1'b0;
    else if(clear_i) pending_q<=1'b0;
    else if(pending_fire) pending_q<=1'b0;
    else if(input_fire && s_fp16_i) pending_q<=1'b1;
  end
  always_ff @(posedge clk_i) begin
    if(input_fire && s_fp16_i) begin
      upper_a_q<=s_a_i[63:32];upper_b_q<=s_b_i[63:32];upper_c_q<=s_c_i[63:32];
      pending_i32_q<=s_a_i32_i;pending_fraction_q<=s_a_fraction_bits_i;
      pending_tag_q<=s_tag_i;
    end
    if(core_valid && core_response_ready && !clear_i && core_kind==KIND_FIRST)
      lower_result_q<=core_result[31:0];
  end
  npu_mixed_fma_pipeline #(.TAG_WIDTH(TAG_WIDTH+2)) u_arithmetic (
    .clk_i(clk_i),.reset_n(reset_n),.clear_i(clear_i),
    .s_valid_i((pending_q || s_valid_i) && !clear_i),.s_ready_o(core_ready),
    .s_fp16_i(pending_q || s_fp16_i),
    .s_a_i(pending_q ? {32'd0,upper_a_q} : {32'd0,s_a_i[31:0]}),
    .s_b_i(pending_q ? {32'd0,upper_b_q} : {32'd0,s_b_i[31:0]}),
    .s_c_i(pending_q ? {32'd0,upper_c_q} : {32'd0,s_c_i[31:0]}),
    .s_a_i32_i(pending_q ? pending_i32_q : s_a_i32_i),
    .s_a_fraction_bits_i(pending_q ? pending_fraction_q : s_a_fraction_bits_i),
    .s_tag_i(pending_q ? {KIND_LAST,pending_tag_q}
      : {s_fp16_i ? KIND_FIRST : KIND_FP32,s_tag_i}),
    .m_valid_o(core_valid),.m_ready_i(core_response_ready),
    .m_result_o(core_result),.m_tag_o(core_tag)
  );
endmodule
