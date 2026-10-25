`timescale 1ns/1ps
module tb_npu_matrix_parallel_pe_bank;
  localparam int P=8,C=16,G=48;
  logic clk=0,reset_n=0,clear=0,parallel_mode=0;
  always #2.5 clk=~clk;
  logic [1:0] dtype=1;
  logic w4=1,w6=0;
  logic lv=0,lr,sv=0,sr,first=0,last=0,mv,mr,pending,physical;
  logic seed=0;
  logic [3:0] lctx=0,rctx=0,seedctx=0;
  logic [15:0] mask='1,seedmask='1,columns='1;
  logic [7:0] planes='1,active;
  logic [C*64-1:0] la='0;
  logic [C*32-1:0] lb='0;
  logic [C*48-1:0] seeddata='0,legacy_result,reduced;
  logic [P*64-1:0] a='0;
  logic [P*C*32-1:0] b='0;
  logic [P*C*48-1:0] result;
  logic [11:0] tag=0,outtag,rtag;
  logic rv,rr;
  logic [63:0] ticks=0;
  longint signed expected[G][C],raw_expected[G][P][C];
  int received=0,raw_received=0,peak_run=0,run_count=0,full_steps=0;
  bit checking=0;
  npu_matrix_parallel_pe_bank dut(
    .clk_i(clk),.reset_n,.clear_i(clear),.operand_clear_i(1'b0),.parallel_mode_i(parallel_mode),
    .dtype_i(dtype),.w4a8_i(w4),.w6a8_i(w6),
    .legacy_valid_i(lv),.legacy_ready_o(lr),.legacy_context_i(lctx),.legacy_read_context_i(rctx),
    .legacy_mask_i(mask),.legacy_a_i(la),.legacy_b_i(lb),
    .seed_valid_i(seed),.seed_context_i(seedctx),.seed_mask_i(seedmask),.seed_data_i(seeddata),
    .legacy_result_o(legacy_result),
    .s_valid_i(sv),.s_ready_o(sr),.s_first_i(first),.s_last_i(last),.s_tag_i(tag),
    .s_plane_mask_i(planes),.s_column_mask_i(columns),.s_a_i(a),.s_b_i(b),
    .m_valid_o(mv),.m_ready_i(mr),.m_partial_o(result),.m_tag_o(outtag),
    .pipeline_pending_o(pending),.physical_step_o(physical),.active_pe_count_o(active));
  npu_matrix_plane_reduce_pipeline reducer(
    .clk_i(clk),.reset_n,.clear_i(clear),.s_valid_i(mv),.s_ready_o(mr),
    .s_data_i(result),.s_tag_i(outtag),.m_valid_o(rv),.m_ready_i(rr),.m_data_o(reduced),.m_tag_o(rtag));
  assign rr=full_steps<24 || (ticks%53>=19 && ticks%7!=0);
  always @(posedge clk)begin
    ticks<=ticks+1;
    if(reset_n && checking && !clear)begin
      if(physical && active==128)begin
        run_count=run_count+1;full_steps=full_steps+1;
        if(run_count>peak_run)peak_run=run_count;
      end else run_count=0;
      if(mv && mr)begin
        if(outtag>=G)$fatal(1,"raw tag");
        for(int p=0;p<P;p++)for(int c=0;c<C;c++)
          if(result[(p*C+c)*48+:48]!==48'(raw_expected[outtag][p][c]))
            $fatal(1,"raw plane mismatch group=%0d plane=%0d col=%0d got=%h expected=%h",outtag,p,c,result[(p*C+c)*48+:48],48'(raw_expected[outtag][p][c]));
        raw_received++;
      end
      if(rv && rr)begin
        if(rtag!=received)$fatal(1,"result reordered %0d != %0d",rtag,received);
        for(int c=0;c<C;c++)
          if(reduced[c*48+:48]!==48'(expected[received][c]))
            $fatal(1,"split-K mismatch group=%0d col=%0d",received,c);
        received++;
      end
    end
    if(ticks>12000)$fatal(1,"parallel bank timeout");
  end
  task automatic pulse_clear;
    @(negedge clk);clear=1;
    repeat(3)@(posedge clk);
    @(negedge clk);clear=0;
    repeat(3)@(posedge clk);
  endtask
  initial begin
    repeat(5)@(posedge clk);
    @(negedge clk);reset_n=1;
    repeat(5)@(posedge clk);
    // seed可以连续每拍接收，接收同沿后的读回不因新增控制寄存而延迟。
    for(int ctx=0;ctx<16;ctx++)begin
      @(negedge clk);seedctx=4'(ctx);rctx=4'(ctx);seed=1;seedmask=16'h5555;
      for(int c=0;c<C;c++)seeddata[c*48+:48]=48'(ctx*101+c+9001);
      @(posedge clk);#1;
      for(int c=0;c<C;c++)begin
        if(legacy_result[c*48+:48] !== (seedmask[c] ? seeddata[c*48+:48] : 48'd0))
          $fatal(1,"back-to-back masked seed visibility ctx=%0d col=%0d",ctx,c);
      end
    end
    @(negedge clk);seed=0;seedmask='1;
    repeat(3)@(posedge clk);
    for(int ctx=0;ctx<16;ctx++)begin
      @(negedge clk);rctx=4'(ctx);#1;
      for(int c=0;c<C;c++)
        if(legacy_result[c*48+:48] !== (c%2==0 ? 48'(ctx*101+c+9001) : 48'd0))
          $fatal(1,"retired masked seed visibility ctx=%0d col=%0d",ctx,c);
    end
    // clear取消尚在seed寄存级的事务，不能由旁路泄露旧代际数据。
    @(negedge clk);seed=1;seedctx=15;rctx=15;seeddata='1;
    @(posedge clk);@(negedge clk);seed=0;clear=1;
    @(posedge clk);#1;
    if(legacy_result!=='0)$fatal(1,"clear failed to invalidate pending seed");
    @(negedge clk);clear=0;
    repeat(3)@(posedge clk);
    // 传统16列路径先在全部16个context写入接近48-bit边界的种子。
    for(int ctx=0;ctx<16;ctx++)begin
      @(negedge clk);seedctx=4'(ctx);rctx=4'(ctx);seed=1;
      for(int c=0;c<C;c++)seeddata[c*48+:48]=48'h7fffffffff00+48'(ctx*17+c);
      @(posedge clk);@(negedge clk);seed=0;
      repeat(2)@(posedge clk);
      for(int c=0;c<C;c++)if(legacy_result[c*48+:48]!==seeddata[c*48+:48])$fatal(1,"legacy seed mismatch");
      @(negedge clk);lctx=4'(ctx);lv=1;
      for(int c=0;c<C;c++)for(int k=0;k<8;k++)begin la[c*64+k*8+:8]=8'h80;lb[c*32+k*4+:4]=4'h8;end
      @(posedge clk);if(!lr)$fatal(1,"legacy unexpectedly blocked");
      @(negedge clk);lv=0;
      repeat(5)@(posedge clk);
      for(int c=0;c<C;c++)if(legacy_result[c*48+:48]!==48'(seeddata[c*48+:48]+48'd8192))$fatal(1,"legacy modulo-48 mismatch");
    end
    pulse_clear();
    @(negedge clk);parallel_mode=1;checking=1;
    for(int g=0;g<G;g++)begin
      for(int c=0;c<C;c++)begin
        expected[g][c]=0;
        for(int p=0;p<P;p++)raw_expected[g][p][c]=0;
      end
      for(int step=0;step<2;step++)begin
        @(negedge clk);
        first=step==0;last=step==1;tag=12'(g);sv=1;
        // 前12组全宽、无源停顿，后续覆盖非整plane/列尾部及输出长反压。
        planes=g<12 ? 8'hff : (8'hff>>(g%5));
        columns=g<12 ? 16'hffff : (16'hffff>>(g%13));
        for(int p=0;p<P;p++)for(int k=0;k<8;k++)begin
          int av;
          av=(g*17+p*11+step*7+k*13)%256-128;
          a[p*64+k*8+:8]=8'(av);
          for(int c=0;c<C;c++)begin
            int bv;
            bv=(g*3+p*5+c*7+step+k)%16-8;
            b[(p*C+c)*32+k*4+:4]=4'(bv);
            if(planes[p] && columns[c])begin
              expected[g][c]+=longint'(av)*longint'(bv);
              raw_expected[g][p][c]+=longint'(av)*longint'(bv);
            end
          end
        end
        do @(posedge clk);while(!sr);
      end
    end
    @(negedge clk);sv=0;
    wait(received==G);@(negedge clk);
    if(raw_received!=G || peak_run<16 || full_steps<24)
      $fatal(1,"throughput/coverage gate raw=%0d peak_run=%0d full_steps=%0d",raw_received,peak_run,full_steps);
    $display("MATRIX_PARALLEL_BANK_PASS groups=%0d raw=%0d reduced_columns=%0d peak_mac_per_cycle=1024 max_full_width_run=%0d",received,raw_received,G*C,peak_run);
    pulse_clear();
    @(negedge clk);parallel_mode=0;rctx=0;
    repeat(3)@(posedge clk);
    if(!lr || pending)$fatal(1,"shared bank did not return to legacy mode");
    $finish;
  end
endmodule
