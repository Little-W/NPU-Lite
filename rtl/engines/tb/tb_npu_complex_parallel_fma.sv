`timescale 1ns/1ps
// 独立饱和供数与不对称回压；检查两条真实流水，不能用请求口数量代替吞吐。
module tb_npu_complex_parallel_fma;
  localparam int ITEMS=512;
  logic clk=0,reset_n=0,clear=0,fp16;
  always #2.5 clk=~clk;
  logic [1:0] valid,ready,result_valid,result_ready;
  logic [1:0][63:0] a,b,c,result;
  logic [1:0][22:0] tag,result_tag;
  int sent[2],received[2];
  logic blocked[2];
  logic [86:0] held[2];
  int total_checks=0;
  npu_complex_shared_fma_pipeline #(.PHYSICAL_PIPELINES(2),.FP16_ELEMENTS(4)) dut(
    .clk_i(clk),.reset_n(reset_n),.clear_i(clear),.fp16_i(fp16),
    .s_valid_i(valid),.s_ready_o(ready),.s_a_i(a),.s_b_i(b),.s_c_i(c),
    .s_a_i32_i(2'b00),.s_fraction_i(10'd0),.s_tag_i(tag),
    .m_valid_o(result_valid),.m_ready_i(result_ready),.m_result_o(result),.m_tag_o(result_tag));
  function automatic logic [63:0] operand(input int index,input int owner,input bit half_mode);
    logic [63:0] value;
    value=0;
    if(half_mode)for(int lane=0;lane<4;lane++)begin
      case((index+owner+lane)%3)
        0:value[lane*16+:16]=16'h3c00;
        1:value[lane*16+:16]=16'h4000;
        2:value[lane*16+:16]=16'hbc00;
      endcase
    end else case((index+owner)%3)
      0:value=64'h3f800000;
      1:value=64'h40000000;
      2:value=64'hbf800000;
    endcase
    return value;
  endfunction
  function automatic logic [63:0] expected(input int index,input int owner,input bit half_mode);
    logic [63:0] value;
    value=0;
    if(half_mode)for(int lane=0;lane<4;lane++)begin
      case((index+owner+lane)%3)
        0:value[lane*16+:16]=16'h4400;
        1:value[lane*16+:16]=16'h4700;
        2:value[lane*16+:16]=16'hc000;
      endcase
    end else case((index+owner)%3)
      0:value=64'h40800000;
      1:value=64'h40e00000;
      2:value=64'hc0000000;
    endcase
    return value;
  endfunction
  task automatic run(input bit half_mode,input bit stall);
    int cycles,issues,first_issue,last_issue,unblocked_progress;
    @(negedge clk);clear=1;valid=0;fp16=half_mode;result_ready=0;
    for(int owner=0;owner<2;owner++)begin sent[owner]=0;received[owner]=0;blocked[owner]=0;end
    @(negedge clk);clear=0;
    cycles=0;issues=0;first_issue=-1;last_issue=-1;unblocked_progress=0;
    while((received[0]<ITEMS || received[1]<ITEMS) && cycles<20000)begin
      for(int owner=0;owner<2;owner++)begin
        valid[owner]=sent[owner]<ITEMS;
        tag[owner]=23'(owner*ITEMS+sent[owner]);
        a[owner]=operand(sent[owner],owner,half_mode);
        b[owner]=half_mode ? 64'h4200420042004200 : 64'h40400000;
        c[owner]=half_mode ? 64'h3c003c003c003c00 : 64'h3f800000;
        result_ready[owner]=!stall || (owner==0 ? cycles%97>=61 : cycles%5!=0);
      end
      @(posedge clk);
      for(int owner=0;owner<2;owner++)begin
        if(blocked[owner] && (!result_valid[owner] || {result_tag[owner],result[owner]}!==held[owner]))
          $fatal(1,"parallel FMA stalled response changed");
        blocked[owner]=result_valid[owner] && !result_ready[owner];
        held[owner]={result_tag[owner],result[owner]};
        if(valid[owner] && ready[owner])begin
          sent[owner]++;issues++;
          if(first_issue<0)first_issue=cycles;
          last_issue=cycles;
        end
        if(result_valid[owner] && result_ready[owner])begin
          if(result_tag[owner]!=23'(owner*ITEMS+received[owner]) ||
              result[owner]!==expected(received[owner],owner,half_mode))
            $fatal(1,"parallel FMA result/tag mismatch owner=%0d index=%0d",owner,received[owner]);
          received[owner]++;total_checks++;
          if(owner==1 && stall && !result_ready[0])unblocked_progress++;
        end
      end
      cycles++;
      @(negedge clk);
    end
    if(received[0]!=ITEMS || received[1]!=ITEMS)$fatal(1,"parallel FMA timeout");
    if(!stall && issues!=2*(last_issue-first_issue+1))$fatal(1,"parallel FMA is not II=1 per port");
    if(stall && unblocked_progress==0)$fatal(1,"independent progress coverage missing");
    $display("PARALLEL_FMA_PASS fp16=%0d stalled=%0d issued=%0d issue_span=%0d cycles=%0d elements_per_cycle=%0d independent_progress=%0d",
      half_mode,stall,issues,last_issue-first_issue+1,cycles,half_mode ? 8 : 2,unblocked_progress);
    valid=0;result_ready=0;
  endtask
  initial begin
    valid=0;result_ready=0;a=0;b=0;c=0;tag=0;fp16=0;
    repeat(4)@(negedge clk);reset_n=1;
    run(0,0);run(0,1);run(1,0);run(1,1);
    $display("PARALLEL_FMA_ALL_PASS checks=%0d",total_checks);$finish;
  end
endmodule
