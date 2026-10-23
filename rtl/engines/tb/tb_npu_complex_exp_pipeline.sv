module tb_npu_complex_exp_pipeline;
  import npu_engine_pkg::*;
  localparam int COUNT=65569;
  logic clk_i=0,reset_n=0,clear_i=0;
  always #5 clk_i=~clk_i;
  logic s_valid_i,s_ready_o,m_valid_o,m_ready_i;
  logic [31:0] s_value_i,m_result_o;
  logic [15:0] s_tag_i,m_tag_o;
  logic [63:0] vectors [0:COUNT-1];
  string filename;
  integer sent,received,cycles,first_cycle,last_cycle,first_output;
  logic main_run=0,stall_mode;
  logic held_valid=0;
  logic [47:0] held_data;
  npu_complex_exp_pipeline dut(.*);
  always @(posedge clk_i) begin
    if(!reset_n || clear_i)held_valid=0;
    else begin
      if(held_valid && (!m_valid_o || {m_result_o,m_tag_o}!==held_data))
        $fatal(1,"EXP output changed while blocked");
      held_valid=m_valid_o && !m_ready_i;
      if(held_valid)held_data={m_result_o,m_tag_o};
    end
    if(main_run && reset_n && !clear_i)begin
      cycles++;
      if(s_valid_i && s_ready_o)begin
        if(sent==0)first_cycle=cycles;
        last_cycle=cycles;
        sent++;
      end
      if(m_valid_o && m_ready_i)begin
        if(received>=sent || m_tag_o!==16'(received))
          $fatal(1,"EXP invalid/stale tag=%0d expected=%0d",m_tag_o,received);
        if(m_result_o!==vectors[received][63:32] ||
           m_result_o!==fp32_exp_approx(vectors[received][31:0]))
          $fatal(1,"EXP mismatch i=%0d input=%08x result=%08x CModel=%08x SV=%08x",
            received,vectors[received][31:0],m_result_o,vectors[received][63:32],
            fp32_exp_approx(vectors[received][31:0]));
        if(received==0)first_output=cycles;
        received++;
      end
    end
  end
  initial begin
    if(!$value$plusargs("vectors=%s",filename))$fatal(1,"missing CModel golden vectors");
    $readmemh(filename,vectors);
    stall_mode=$test$plusargs("stall");
    s_valid_i=0;s_value_i=0;s_tag_i=0;m_ready_i=0;
    repeat(4)@(negedge clk_i);reset_n=1;
    // 先填入与正式tag域不相同的请求，再clear，证明在途结果不会泄漏。
    for(integer warm=0;warm<64;warm++)begin
      s_valid_i=1;s_value_i=32'h3f800000;s_tag_i=16'hf000+16'(warm);
      do @(negedge clk_i);while(!s_ready_o);
    end
    clear_i=1;s_valid_i=0;@(negedge clk_i);clear_i=0;
    sent=0;received=0;cycles=0;first_cycle=0;last_cycle=0;first_output=0;main_run=1;
    while(received<COUNT)begin
      s_valid_i=sent<COUNT;
      s_value_i=sent<COUNT ? vectors[sent][31:0] : 0;
      s_tag_i=16'(sent);
      m_ready_i=!stall_mode || cycles%257>=100;
      @(negedge clk_i);
    end
    s_valid_i=0;m_ready_i=1;
    if(!stall_mode && last_cycle-first_cycle+1!=COUNT)
      $fatal(1,"EXP did not accept one value per cycle span=%0d",last_cycle-first_cycle+1);
    $display("EXP_PIPELINE_ALL_PASS vectors=%0d stall=%0d issue_span=%0d total_cycles=%0d first_latency=%0d",
      COUNT,stall_mode,last_cycle-first_cycle+1,cycles,first_output-first_cycle);
    $finish;
  end
  initial begin #100000000;$fatal(1,"EXP timeout sent=%0d received=%0d",sent,received);end
endmodule
