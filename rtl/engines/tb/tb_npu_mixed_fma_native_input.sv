`timescale 1ns/1ps
// 与原固定延迟流水独立退休、按tag汇合；覆盖混合输入排空、反压和在途clear。
module tb_npu_mixed_fma_native_input #(parameter int FP16_LANES=4);
  localparam int COUNT=512;
  logic clk,reset_n,clear,valid,fp16,i32,output_ready;
  initial begin clk=0;forever #5 clk=~clk;end
  logic [63:0] a,b,c,fast_result,reference_result;
  logic [4:0] fraction;
  logic [15:0] tag,fast_tag,reference_tag;
  wire fast_ready,reference_ready,fast_valid,reference_valid;
  logic [63:0] observed_fast[COUNT],observed_reference[COUNT];
  bit fast_seen[COUNT],reference_seen[COUNT];
  logic [63:0] held_result;
  logic [15:0] held_tag;
  integer checked=0;
  npu_mixed_fma_pipeline #(.TAG_WIDTH(16),.FP16_LANES(FP16_LANES),
      .NATIVE_INPUT_FAST_PATH(1)) dut (
    .clk_i(clk),.reset_n,.clear_i(clear),.s_valid_i(valid && reference_ready),
    .s_ready_o(fast_ready),.s_fp16_i(fp16),.s_a_i(a),.s_b_i(b),.s_c_i(c),
    .s_a_i32_i(i32),.s_a_fraction_bits_i(fraction),.s_tag_i(tag),
    .m_valid_o(fast_valid),.m_ready_i(output_ready),.m_result_o(fast_result),.m_tag_o(fast_tag));
  npu_mixed_fma_pipeline #(.TAG_WIDTH(16),.FP16_LANES(FP16_LANES),
      .NATIVE_INPUT_FAST_PATH(0)) reference_pipeline (
    .clk_i(clk),.reset_n,.clear_i(clear),.s_valid_i(valid && fast_ready),
    .s_ready_o(reference_ready),.s_fp16_i(fp16),.s_a_i(a),.s_b_i(b),.s_c_i(c),
    .s_a_i32_i(i32),.s_a_fraction_bits_i(fraction),.s_tag_i(tag),
    .m_valid_o(reference_valid),.m_ready_i(1'b1),.m_result_o(reference_result),.m_tag_o(reference_tag));

  task automatic prepare(input integer n,mode);
    tag=16'(n);fraction=5'(n%32);
    fp16=mode==1 || mode==3 || (mode==4 && n[0]);
    i32=mode==2 || mode==3 || (mode==4 && n[1]);
    a={$urandom,$urandom};b={$urandom,$urandom};c={$urandom,$urandom};
    case(n%17)
      0: begin a=64'h800100017bff7c00;b=64'h3c003c003c003c00;c=0;end
      1: begin a=64'hfc007e017c013c00;b=64'h00003c00bc003c00;c=0;end
      2: begin a=64'h800000007fffffff;b=64'h000000003f800000;c=0;end
      3: begin a=64'h000000003f800001;b=64'h000000003f7fffff;c=64'h00000000bf800000;end
      4: begin a=64'h0000000000000001;b=64'h000000003f800000;c=0;end
    endcase
  endtask

  task automatic run(input integer mode,input bit stalls);
    integer accepted,fast_count,reference_count,compared,cycles,first_fast,first_reference;
    bit blocked;
    @(negedge clk);clear=1;valid=0;output_ready=1;
    @(negedge clk);clear=0;
    accepted=0;fast_count=0;reference_count=0;compared=0;cycles=0;
    first_fast=-1;first_reference=-1;blocked=0;
    for(integer n=0;n<COUNT;n++)begin fast_seen[n]=0;reference_seen[n]=0;end
    prepare(0,mode);valid=1;
    while(compared<COUNT && cycles<100000)begin
      @(posedge clk);cycles++;
      if(blocked && (!fast_valid || {fast_tag,fast_result}!={held_tag,held_result}))
        $fatal(1,"native FMA output changed during backpressure");
      blocked=fast_valid && !output_ready;
      if(blocked)begin held_tag=fast_tag;held_result=fast_result;end
      if(fast_valid && first_fast<0)first_fast=cycles;
      if(reference_valid && first_reference<0)first_reference=cycles;
      if(fast_valid && output_ready)begin
        assert(fast_tag==16'(fast_count) && fast_count<accepted)
          else $fatal(1,"native FMA response order");
        observed_fast[fast_tag]=fast_result;fast_seen[fast_tag]=1;fast_count++;
      end
      if(reference_valid)begin
        assert(reference_tag==16'(reference_count) && reference_count<accepted)
          else $fatal(1,"reference FMA response order");
        observed_reference[reference_tag]=reference_result;reference_seen[reference_tag]=1;
        reference_count++;
      end
      while(compared<COUNT && fast_seen[compared] && reference_seen[compared])begin
        assert(observed_fast[compared]===observed_reference[compared])
          else $fatal(1,"native FMA bits mode=%0d tag=%0d fast=%h reference=%h",
            mode,compared,observed_fast[compared],observed_reference[compared]);
        // 独立已知值：包含消去后的单次FMA舍入与最小FP32次正规数。
        if(mode==0 && compared%17==3)assert(observed_fast[compared]==64'h337ffffe)
          else $fatal(1,"fused rounding contract changed");
        if(mode==0 && compared%17==4)assert(observed_fast[compared]==64'h1)
          else $fatal(1,"subnormal contract changed");
        compared++;checked++;
      end
      if(valid && fast_ready && reference_ready)accepted++;
      @(negedge clk);
      output_ready=!stalls || cycles%13>=4;
      if(accepted<COUNT)begin
        if(tag!=16'(accepted))prepare(accepted,mode);
        valid=!stalls || cycles%7!=2;
      end else valid=0;
    end
    assert(compared==COUNT && accepted==COUNT && fast_count==COUNT && reference_count==COUNT)
      else $fatal(1,"native FMA timeout/lost response");
    if(!stalls && mode<2)assert(first_reference-first_fast==3)
      else $fatal(1,"native input did not remove exactly three stages");
    $display("FMA_NATIVE_INPUT mode=%0d lanes=%0d stall=%0d checks=%0d cycles=%0d first_fast=%0d first_reference=%0d",
      mode,FP16_LANES,stalls,compared,cycles,first_fast,first_reference);
  endtask

  initial begin
    integer injected;
    reset_n=0;clear=0;valid=0;fp16=0;i32=0;output_ready=1;
    a=0;b=0;c=0;tag=0;fraction=0;
    repeat(3)@(negedge clk);reset_n=1;
    for(integer mode=0;mode<5;mode++)begin run(mode,0);run(mode,1);end
    // 新旧路径均有在途数据时清除；随后不能出现旧tag，再启动完整新流。
    @(negedge clk);prepare(0,4);valid=1;
    injected=0;
    while(injected<8)begin
      @(posedge clk);if(fast_ready && reference_ready)injected++;
      @(negedge clk);prepare(injected,4);
    end
    clear=1;valid=0;
    @(negedge clk);clear=0;
    repeat(24)begin
      @(posedge clk);
      assert(!fast_valid && !reference_valid) else $fatal(1,"clear leaked FMA response");
    end
    run(0,0);
    $display("FMA_NATIVE_INPUT_PASS lanes=%0d checks=%0d",FP16_LANES,checked);$finish;
  end
endmodule
