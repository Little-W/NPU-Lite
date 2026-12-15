`timescale 1ns/1ps
module tb_npu_matrix_stream_tile #(
  parameter int ROWS=8,COLUMNS=16
);
  import npu_engine_pkg::*;
  localparam int GROUPS=12,STEPS=16;
  logic clk=0,reset_n=0,clear=0;
  always #2.5 clk=~clk;
  logic [1:0] dtype;
  logic w4;
  logic valid,ready,first,last,output_valid,output_ready,output_last,physical;
  logic [15:0] tag,output_tag;
  logic [ROWS*64-1:0] a;
  logic [COLUMNS*32-1:0] b;
  logic [COLUMNS*48-1:0] result;
  logic [$clog2(ROWS+1)-1:0] output_row;
  longint signed expected [GROUPS][ROWS][COLUMNS];
  logic [COLUMNS*48-1:0] held_result;
  logic [15:0] held_tag;
  integer held_row;
  bit blocked;
  integer total_checks=0;
  string cmodel_reference_path;
  logic [47:0] cmodel_reference [0:3*GROUPS*16*32-1];
  npu_matrix_stream_tile #(.ROWS(ROWS),.COLUMNS(COLUMNS)) dut(
    .clk_i(clk),.reset_n(reset_n),.clear_i(clear),.dtype_i(dtype),.w4a8_i(w4),
    .s_valid_i(valid),.s_ready_o(ready),.s_first_i(first),.s_last_i(last),.s_tag_i(tag),
    .s_a_i(a),.s_b_i(b),.m_valid_o(output_valid),.m_ready_i(output_ready),
    .m_partial_o(result),.m_tag_o(output_tag),.m_row_o(output_row),.m_last_o(output_last),.physical_step_o(physical));
  task automatic prepare(input integer index,input integer mode);
    integer av,bv;
    first=index%STEPS==0;last=index%STEPS==STEPS-1;tag=16'(index/STEPS);
    for(integer row=0;row<ROWS;row++)begin
      a[row*64+:64]='0;
      for(integer k=0;k<(mode==2 ? 1 : mode==1 ? 4 : 8);k++)begin
        av=((index*17+row*13+k*7)%251)-125;
        if(mode==2)a[row*64+:16]=16'(av*131);
        else a[row*64+k*8+:8]=8'(av);
      end
    end
    for(integer column=0;column<COLUMNS;column++)begin
      b[column*32+:32]='0;
      for(integer k=0;k<(mode==2 ? 1 : mode==1 ? 4 : 8);k++)begin
        bv=((index*19+column*11+k*5)%15)-7;
        if(mode==2)b[column*32+:16]=16'(bv*257);
        else if(mode==1)b[column*32+k*8+:8]=8'(bv*13);
        else b[column*32+k*4+:4]=4'(bv);
      end
    end
  endtask
  task automatic run(input integer mode,input bit stalls);
    integer accepted,returned,cycles,group_index,av,bv,issues,first_issue,last_issue,stalled_outputs;
    @(negedge clk);clear=1;valid=0;output_ready=1;
    dtype=mode==2 ? NPU_DTYPE_INT16 : NPU_DTYPE_INT8;w4=mode==0;
    @(negedge clk);clear=0;
    for(integer g=0;g<GROUPS;g++)for(integer row=0;row<ROWS;row++)for(integer column=0;column<COLUMNS;column++)expected[g][row][column]=0;
    accepted=0;returned=0;cycles=0;issues=0;first_issue=-1;last_issue=-1;blocked=0;stalled_outputs=0;
    prepare(0,mode);valid=1;
    while(returned<GROUPS*ROWS && cycles<10000)begin
      @(posedge clk);
      if(blocked && (!output_valid || result!==held_result || output_tag!=held_tag || output_row!=held_row))$fatal(1,"stalled output changed");
      blocked=output_valid && !output_ready;
      if(blocked)stalled_outputs++;
      held_result=result;held_tag=output_tag;held_row=output_row;
      if(physical)begin
        issues++;
        if(first_issue<0)first_issue=cycles;
        last_issue=cycles;
      end
      if(valid && ready)begin
        group_index=accepted/STEPS;
        for(integer row=0;row<ROWS;row++)for(integer column=0;column<COLUMNS;column++)begin
          for(integer k=0;k<(mode==2 ? 1 : mode==1 ? 4 : 8);k++)begin
            av=mode==2 ? integer'($signed(a[row*64+:16])) : integer'($signed(a[row*64+k*8+:8]));
            bv=mode==2 ? integer'($signed(b[column*32+:16])) : mode==1 ? integer'($signed(b[column*32+k*8+:8])) : integer'($signed(b[column*32+k*4+:4]));
            expected[group_index][row][column]+=longint'(av)*longint'(bv);
          end
        end
        accepted++;
      end
      if(output_valid && output_ready)begin
        if(output_tag!=returned/ROWS || output_row!=returned%ROWS || output_last!=(returned%ROWS==ROWS-1))$fatal(1,"row or group ordering failed");
        for(integer column=0;column<COLUMNS;column++)begin
          if($signed(result[column*48+:48])!=48'(expected[output_tag][output_row][column]))
            $fatal(1,"arithmetic mode=%0d group=%0d row=%0d col=%0d got=%0d expected=%0d",mode,output_tag,output_row,column,$signed(result[column*48+:48]),expected[output_tag][output_row][column]);
          if(result[column*48+:48]!==cmodel_reference[((mode*GROUPS+integer'(output_tag))*16+integer'(output_row))*32+column])
            $fatal(1,"RTL/CPU/CModel reference mismatch");
          total_checks++;
        end
        returned++;
      end
      @(negedge clk);
      output_ready=!stalls || cycles%97>=61;
      if(accepted<GROUPS*STEPS)begin prepare(accepted,mode);valid=1;end else valid=0;
      cycles++;
    end
    if(returned!=GROUPS*ROWS || issues!=GROUPS*STEPS)$fatal(1,"timeout or missing steps");
    if(stalls && stalled_outputs==0)$fatal(1,"output stall coverage missing");
    if(!stalls && issues*100<(last_issue-first_issue+1)*95)$fatal(1,"tile utilization below 95%%");
    $display("STREAM_TILE_PASS rows=%0d columns=%0d mode=%0d stalled=%0d steps=%0d issue_span=%0d cycles=%0d mac_per_cycle=%0d checks=%0d",ROWS,COLUMNS,mode,stalls,issues,last_issue-first_issue+1,cycles,ROWS*COLUMNS*(mode==0 ? 8 : mode==1 ? 4 : 1),GROUPS*ROWS*COLUMNS);
  endtask
  task automatic abort_partial_group;
    integer count;
    @(negedge clk);clear=1;valid=0;output_ready=0;dtype=NPU_DTYPE_INT8;w4=1;
    @(negedge clk);clear=0;count=0;
    while(count<5)begin
      prepare(count,0);valid=1;
      @(posedge clk);if(ready)count++;
      @(negedge clk);
    end
    clear=1;valid=0;
    @(negedge clk);clear=0;
    repeat(4)begin
      @(posedge clk);if(output_valid)$fatal(1,"aborted group returned stale data");
      @(negedge clk);
    end
  endtask
  initial begin
    if(!$value$plusargs("cmodel_reference=%s",cmodel_reference_path))
      $fatal(1,"missing mandatory CPU/CModel reference");
    $readmemh(cmodel_reference_path,cmodel_reference);
    valid=0;first=0;last=0;tag=0;a=0;b=0;dtype=0;w4=0;output_ready=1;
    repeat(4)@(negedge clk);reset_n=1;
    for(integer mode=0;mode<3;mode++)begin abort_partial_group();run(mode,0);run(mode,1);end
    $display("STREAM_TILE_ALL_PASS numerical_checks=%0d",total_checks);
    $finish;
  end
endmodule
