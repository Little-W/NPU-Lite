// 物理核验壳：用真实同域FF驱动/接收FMA，避免虚拟端口partial-route天线。
// 不进入生产源表，不承担协议仿真，也不能代替完整Complex/SoC时序检查。
module npu_mixed_fma_timing_context #(
  parameter int FP16_ELEMENTS=1,TAG_WIDTH=24,
  parameter bit USE_MMCM=0,
  parameter bit NATIVE_INPUT_FAST_PATH=0
)(input logic clk_i,reset_n,output logic [63:0] activity_o);
  wire core_clk,clock_locked;
  if(USE_MMCM)begin:g_mmcm
    npu_ooc_clock_context u_clock(.clk_i,.reset_n,.clk_o(core_clk),.locked_o(clock_locked));
  end else begin:g_direct_clock
    assign core_clk=clk_i;assign clock_locked=1'b1;
  end
  typedef struct packed {
    logic valid,fp16,i32,ready,clear;
    logic [4:0] fraction;
    logic [63:0] a,b,c;
    logic [TAG_WIDTH-1:0] tag;
  } input_t;
  localparam int BITS=$bits(input_t);
  (* dont_touch="true" *) logic [BITS-1:0] input_q;
  input_t i;
  assign i=input_t'(input_q);
  (* ASYNC_REG="TRUE" *) logic [1:0] reset_release_q=0;
  logic [63:0] seed_q,activity_q;
  (* IOB="TRUE" *) logic [63:0] output_q;
  wire ready,valid;
  wire [63:0] result;
  wire [TAG_WIDTH-1:0] tag;
  wire [TAG_WIDTH+65:0] response={ready,valid,result,tag};
  logic [63:0] digest;
  always_comb begin
    digest=0;
    for(integer b=0;b<TAG_WIDTH+66;b++)digest[b%64]^=response[b];
  end
  always_ff @(posedge core_clk)begin
    reset_release_q<=(!reset_n || !clock_locked) ? 2'b00 : {reset_release_q[0],1'b1};
    if(!reset_release_q[1])begin
      input_q<=0;seed_q<=64'h13579bdf2468ace1;activity_q<=0;
    end else begin
      seed_q<={seed_q[62:0],seed_q[63]^seed_q[62]^seed_q[60]^seed_q[59]};
      for(integer b=0;b<BITS;b++)input_q[b]<=input_q[(b+1)%BITS]^seed_q[b%64];
      activity_q<={activity_q[62:0],activity_q[63]}^digest;
    end
    output_q<=activity_q;
  end
  assign activity_o=output_q;
  (* dont_touch="true" *) npu_mixed_fma_word_pipeline #(
    .TAG_WIDTH(TAG_WIDTH),.FP16_ELEMENTS(FP16_ELEMENTS),
    .NATIVE_INPUT_FAST_PATH(NATIVE_INPUT_FAST_PATH)) u_fma (
    .clk_i(core_clk),.reset_n(reset_release_q[1]),.clear_i(i.clear),
    .s_valid_i(i.valid),.s_ready_o(ready),.s_fp16_i(i.fp16),
    .s_a_i(i.a),.s_b_i(i.b),.s_c_i(i.c),.s_a_i32_i(i.i32),
    .s_a_fraction_bits_i(i.fraction),.s_tag_i(i.tag),
    .m_valid_o(valid),.m_ready_i(i.ready),.m_result_o(result),.m_tag_o(tag));
endmodule
