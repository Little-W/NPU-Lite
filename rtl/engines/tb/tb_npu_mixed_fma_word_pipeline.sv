`timescale 1ns/1ps
// 对照完整四 lane 算术流水，检查复用后的数值、标签、回压和实际物理 II。
module tb_npu_mixed_fma_word_pipeline #(
  parameter int unsigned FP16_ELEMENTS=1,
  parameter bit NATIVE_INPUT_FAST_PATH=1'b0
);
  localparam int TAG_WIDTH=16, COUNT=2048;
  logic clk=0,reset_n=0,clear=0;
  always #5 clk=~clk;
  logic valid,ready,fp16,i32,output_ready;
  logic [63:0] a,b,c,result,gold_result;
  logic [4:0] fraction;
  logic [15:0] tag,result_tag,gold_tag;
  logic result_valid,gold_valid,gold_ready;
  logic [63:0] expected [COUNT];
  logic expected_valid [COUNT];
  logic [63:0] observed [COUNT];
  logic observed_valid [COUNT];
  logic [63:0] held_result;
  logic [15:0] held_tag;
  logic blocked;
  integer accepted,returned,cycles,first_issue,last_issue,physical_issues,expected_physical_issues;
  integer total_checks=0;
  npu_mixed_fma_word_pipeline #(.TAG_WIDTH(TAG_WIDTH),.FP16_ELEMENTS(FP16_ELEMENTS),
      .NATIVE_INPUT_FAST_PATH(NATIVE_INPUT_FAST_PATH)) dut (
    .clk_i(clk),.reset_n(reset_n),.clear_i(clear),.s_valid_i(valid),.s_ready_o(ready),
    .s_fp16_i(fp16),.s_a_i(a),.s_b_i(b),.s_c_i(c),.s_a_i32_i(i32),
    .s_a_fraction_bits_i(fraction),.s_tag_i(tag),.m_valid_o(result_valid),
    .m_ready_i(output_ready),.m_result_o(result),.m_tag_o(result_tag));
  npu_mixed_fma_pipeline #(.TAG_WIDTH(TAG_WIDTH)) golden (
    .clk_i(clk),.reset_n(reset_n),.clear_i(clear),.s_valid_i(valid && ready),
    .s_ready_o(gold_ready),.s_fp16_i(fp16),.s_a_i(a),.s_b_i(b),.s_c_i(c),
    .s_a_i32_i(i32),.s_a_fraction_bits_i(fraction),.s_tag_i(tag),
    .m_valid_o(gold_valid),.m_ready_i(1'b1),.m_result_o(gold_result),.m_tag_o(gold_tag));
  task automatic prepare(input integer index,input integer mode);
    tag=16'(index);fp16=mode==0?0:mode==1?1:index[0];
    i32=mode==3 && index[1];fraction=5'(index%32);
    a={$urandom,$urandom};b={$urandom,$urandom};c={$urandom,$urandom};
    // 随机原始位之外显式覆盖 NaN、Inf、次正规数和最大值。
    case(index%17)
      0: begin a=64'h800100017bff7c00;b=64'h3c003c003c003c00;c=0;end
      1: begin a=64'hfc007e017c013c00;b=64'h00003c00bc003c00;c=0;end
      2: begin a=64'h800000007fffffff;b=64'h000000003f800000;c=0;end
    endcase
  endtask
  task automatic run(input integer mode,input bit stalls);
    integer dut_returned;
    @(negedge clk);clear=1;valid=0;output_ready=1;
    @(negedge clk);clear=0;accepted=0;returned=0;cycles=0;
    dut_returned=0;
    first_issue=-1;last_issue=-1;physical_issues=0;expected_physical_issues=0;blocked=0;
    for(integer n=0;n<COUNT;n++) begin expected_valid[n]=0;observed_valid[n]=0;end
    prepare(0,mode);valid=1;
    while(returned<COUNT && cycles<50000) begin
      @(posedge clk);cycles++;
      if(blocked && (!result_valid || {result_tag,result}!={held_tag,held_result}))
        $fatal(1,"blocked result changed");
      blocked=result_valid && !output_ready;
      if(blocked) begin held_result=result;held_tag=result_tag;end
      if(gold_valid) begin expected[gold_tag]=gold_result;expected_valid[gold_tag]=1;end
      if(result_valid && output_ready) begin
        if(result_tag!=16'(dut_returned) || dut_returned>=accepted)
          $fatal(1,"word response order mode=%0d tag=%0d",mode,result_tag);
        observed[result_tag]=result;observed_valid[result_tag]=1;dut_returned++;
      end
      // 快速DUT可能早于参考返回；独立退休后按tag比较，不人为反压较快的一端。
      while(returned<COUNT && expected_valid[returned] && observed_valid[returned]) begin
        if(observed[returned]!==expected[returned])
          $fatal(1,"mode=%0d tag=%0d actual=%h expected=%h",mode,returned,observed[returned],expected[returned]);
        returned++;total_checks++;
      end
      if(dut.u_arithmetic.s_valid_i && dut.u_arithmetic.s_ready_o) begin
        if(first_issue<0)first_issue=cycles;
        last_issue=cycles;physical_issues++;
      end
      if(valid && ready) begin
        if(!gold_ready)$fatal(1,"golden backpressure");
        accepted++;
        expected_physical_issues+=fp16 ? 4/FP16_ELEMENTS : 1;
      end
      @(negedge clk);
      output_ready=!stalls || cycles%13>=4;
      if(accepted<COUNT) begin if(tag!=16'(accepted))prepare(accepted,mode);valid=1;end
      else valid=0;
    end
    if(returned!=COUNT)$fatal(1,"timeout returned=%0d",returned);
    if(physical_issues!=expected_physical_issues)
      $fatal(1,"physical issue count=%0d expected=%0d",physical_issues,expected_physical_issues);
    if(!stalls && mode==1 && last_issue-first_issue+1!=COUNT*(4/FP16_ELEMENTS))
      $fatal(1,"FP16 word issue rate does not match physical lanes");
    if(!stalls && mode==1 && physical_issues*100 < (last_issue-first_issue+1)*95)
      $fatal(1,"physical pipeline utilization below 95%%");
    $display("WORD_PIPELINE fp16_lanes=%0d mode=%0d stall=%0d logical=%0d physical=%0d issue_span=%0d cycles=%0d utilization_pct=%0d",
      FP16_ELEMENTS,mode,stalls,returned,physical_issues,last_issue-first_issue+1,cycles,
      physical_issues*100/(last_issue-first_issue+1));
  endtask
  initial begin
    valid=0;fp16=0;i32=0;a=0;b=0;c=0;tag=0;fraction=0;output_ready=1;
    #2;reset_n=1;
    for(integer mode=0;mode<4;mode++)begin run(mode,0);run(mode,1);end
    // clear 同时丢弃已捕获上半字与算术流水，不允许旧 tag 出现在下一会话。
    @(negedge clk);prepare(0,1);valid=1;
    @(posedge clk);@(negedge clk);clear=1;valid=0;
    @(negedge clk);clear=0;
    repeat(20)begin @(posedge clk);if(result_valid)$fatal(1,"clear leaked response");end
    run(1,0);
    $display("WORD_PIPELINE_PASS checks=%0d",total_checks);$finish;
  end
endmodule
