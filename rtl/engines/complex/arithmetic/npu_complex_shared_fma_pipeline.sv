// 两个逻辑算术入口可选择共享一条流水，或各自使用一条物理流水。
// Each input has a bounded stationary two-entry queue. Existing engine output
// FIFOs retain paired results; responses carry an owner bit through the pipe.
// The arithmetic lane width is preserved end to end: one beat is either one
// FP32 result or four packed FP16 results.
module npu_complex_shared_fma_pipeline #(
  parameter int unsigned PHYSICAL_PIPELINES = 1,
  parameter int unsigned FP16_ELEMENTS = 1,
  parameter bit NATIVE_INPUT_FAST_PATH = 1'b0
) (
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
  initial begin
    if (PHYSICAL_PIPELINES != 1 && PHYSICAL_PIPELINES != 2)
      $fatal(1,"PHYSICAL_PIPELINES must be 1 or 2");
  end
  generate if (PHYSICAL_PIPELINES == 2) begin : g_parallel
    // 两个请求口各自持有完整算术流水，标签和回压独立，任何一口均不阻塞另一口。
    for (genvar owner=0; owner<2; owner++) begin : g_owner
      npu_mixed_fma_word_pipeline #(.TAG_WIDTH(23),
        .FP16_ELEMENTS(FP16_ELEMENTS),
        .NATIVE_INPUT_FAST_PATH(NATIVE_INPUT_FAST_PATH)) u_fma (
        .clk_i, .reset_n, .clear_i,
        .s_valid_i(s_valid_i[owner]), .s_ready_o(s_ready_o[owner]),
        .s_fp16_i(fp16_i), .s_a_i(s_a_i[owner]), .s_b_i(s_b_i[owner]),
        .s_c_i(s_c_i[owner]), .s_a_i32_i(s_a_i32_i[owner]),
        .s_a_fraction_bits_i(s_fraction_i[owner]), .s_tag_i(s_tag_i[owner]),
        .m_valid_o(m_valid_o[owner]), .m_ready_i(m_ready_i[owner]),
        .m_result_o(m_result_o[owner]), .m_tag_o(m_tag_o[owner])
      );
    end
  end else begin : g_shared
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
  npu_mixed_fma_word_pipeline #(.TAG_WIDTH(24), .FP16_ELEMENTS(FP16_ELEMENTS),
        .NATIVE_INPUT_FAST_PATH(NATIVE_INPUT_FAST_PATH)) u_fma (
    .clk_i(clk_i),.reset_n(reset_n),.clear_i(clear_i),
    .s_valid_i(request_valid),.s_ready_o(request_ready),
    .s_fp16_i(selected_head.fp16),
    .s_a_i(selected_head.a),.s_b_i(selected_head.b),.s_c_i(selected_head.c),
    .s_a_i32_i(selected_head.a_i32),.s_a_fraction_bits_i(selected_head.fraction_bits),
    .s_tag_i({selected,selected_head.tag}),
    .m_valid_o(response_valid),.m_ready_i(response_ready),
    .m_result_o(result),.m_tag_o(response_tag)
  );
  end endgenerate
endmodule
