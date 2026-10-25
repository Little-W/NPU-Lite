`timescale 1ns/1ps
// 独立构造 M8/K128 的操作数，检查真实RAM/FIFO输出；不以内部计数替代II验证。
module tb_npu_matrix_operand_credit_stream #(parameter bit EXPECT_II_ONE=1, GROUP_BUFFER=0);
  import npu_engine_pkg::*;
  import npu_matrix_parallel_pkg::*;
  logic clk=0;
  always #2.5 clk=~clk;
  logic reset_n=0,clear=0,load=0,weights=0,request=0,ready,array_ready=1;
  logic [3:0] load_group,step;
  logic [1:0] load_beat;
  logic [255:0] data;
  logic [11:0] tag;
  parallel_step_t packet;
  integer cycle=0;
  always @(posedge clk)cycle<=cycle+1;
  if(GROUP_BUFFER)begin:g_group
    npu_matrix_parallel_group_buffer dut(
      .clk_i(clk),.reset_n,.clear_i(clear),.load_valid_i(load),.load_weights_i(weights),
      .load_context_i(1'b0),.load_index_i(weights ? {load_group,load_beat[0]} : {3'd0,load_beat}),
      .load_data_i(data),.loaded_o(),.packet_valid_i(request),.packet_ready_o(ready),
      .packet_context_i(1'b0),.packet_half_i(step[0]),.packet_tag_i(tag),
      .packet_columns_i(16'hffff),.packet_o(packet),.packet_ready_i(array_ready));
  end else begin:g_tile
  npu_matrix_parallel_tile_buffer dut(
    .clk_i(clk),.reset_n,.clear_i(clear),.rows_i(5'd8),.columns_i(5'd16),
    .row_log2_i(2'd3),.dtype_i(NPU_DTYPE_INT8),.w4a8_i(1'b1),.compact_a_i(1'b0),
    .load_valid_i(load),.load_weights_i(weights),.load_group_i(load_group),.load_beat_i(load_beat),.load_data_i(data),
    .packet_valid_i(request),.packet_ready_o(ready),.row_block_i(1'b0),.step_i(step),
    .chunk_groups_i(5'd16),.chunk_base_i(13'd0),.k_i(13'd128),.tag_i(tag),
    .packet_o(packet),.packet_ready_i(array_ready));
  end
  function automatic logic [7:0] activation(input integer g,row,e);
    return 8'(g*5+row*7+e-40);
  endfunction
  function automatic logic [3:0] weight_code(input integer g,k,col);
    return 4'((g*3+k+col)%16-8);
  endfunction
  task automatic load_operands;
    if(GROUP_BUFFER)begin
      for(integer beat=0;beat<4;beat++)begin
        @(negedge clk);load=1;weights=0;load_group=0;load_beat=2'(beat);data=0;
        for(integer g=0;g<4;g++)for(integer e=0;e<8;e++)
          data[g*64+e*8+:8]=activation(beat*4+g,0,e);
      end
    end else begin
      for(integer g=0;g<16;g++)for(integer beat=0;beat<2;beat++)begin
        @(negedge clk);load=1;weights=0;load_group=4'(g);load_beat=2'(beat);data=0;
        for(integer row=0;row<4;row++)for(integer e=0;e<8;e++)
          data[row*64+e*8+:8]=activation(g,beat*4+row,e);
      end
    end
    for(integer g=0;g<16;g++)for(integer beat=0;beat<2;beat++)begin
      @(negedge clk);load=1;weights=1;load_group=4'(g);load_beat=2'(beat);data=0;
      for(integer nibble=0;nibble<64;nibble++)
        data[nibble*4+:4]=weight_code(g,(beat*64+nibble)/16,nibble%16);
    end
    @(negedge clk);load=0;
  endtask
  task automatic burst(input bit stalls,input integer run_tag);
    integer issued,consumed,at,first,last,gaps,previous;
    bit held;
    parallel_step_t held_packet;
    issued=0;consumed=0;first=0;last=0;gaps=0;previous=0;held=0;
    @(negedge clk);request=1;step=0;tag=12'(run_tag);at=cycle;
    while(consumed<16 && cycle-at<200)begin
      array_ready=!stalls || (cycle%7!=2 && cycle%7!=3 && cycle%7!=5);
      #1;
      if(held && packet!==held_packet)$fatal(1,"packet changed while blocked");
      if(packet.valid && array_ready)begin
        if(packet.tag!==12'(run_tag) || packet.first!==(GROUP_BUFFER ? consumed%2==0 : consumed==0) ||
           packet.last!==(GROUP_BUFFER ? consumed%2==1 : consumed==15) ||
           packet.plane_mask!==8'hff || packet.column_mask!==16'hffff)$fatal(1,"tag/mask/order mismatch");
        for(integer p=0;p<8;p++)begin
          for(integer e=0;e<8;e++)
            if(packet.a[p*64+e*8+:8]!==activation(GROUP_BUFFER ? 2*p+consumed%2 : consumed,GROUP_BUFFER ? 0 : p,e))$fatal(1,"A mismatch group=%0d row=%0d",consumed,p);
          for(integer c=0;c<16;c++)for(integer e=0;e<8;e++)
            if(packet.b[(p*16+c)*32+e*4+:4]!==weight_code(GROUP_BUFFER ? 2*p+consumed%2 : consumed,e,c))$fatal(1,"W4 code mismatch group=%0d col=%0d",consumed,c);
        end
        if(consumed==0)first=cycle;
        else if(cycle!=previous+1)gaps+=cycle-previous-1;
        previous=cycle;last=cycle;consumed++;
      end
      held=packet.valid && !array_ready;held_packet=packet;
      if(request && ready)issued++;
      @(negedge clk);
      request=issued<16;step=4'(issued);
    end
    request=0;array_ready=1;
    if(consumed!=16 || issued!=16)$fatal(1,"stream did not drain");
    if(!stalls && EXPECT_II_ONE && gaps!=0)$fatal(1,"operand starvation gaps=%0d",gaps);
    $display("OPERAND_CREDIT_STREAM group=%0d stalls=%0d issued=%0d consumed=%0d span=%0d gaps=%0d",GROUP_BUFFER,stalls,issued,consumed,last-first+1,gaps);
    repeat(4)@(negedge clk);
  endtask
  initial begin
    repeat(3)@(negedge clk);reset_n=1;
    load_operands();
    burst(0,1);burst(1,2);burst(0,3);burst(1,4);
    // 中途clear必须取消未退休RAM/FIFO包，下一任务不依赖复位恢复。
    @(negedge clk);request=1;step=0;tag=99;array_ready=0;
    repeat(3)@(negedge clk);clear=1;request=0;
    @(negedge clk);clear=0;array_ready=1;
    load_operands();burst(0,5);
    $display("PASS operand credit: exact payload, require_II_one=%0d, backpressure, clear and reuse",EXPECT_II_ONE);$finish;
  end
  initial begin #1000000;$fatal(1,"watchdog");end
endmodule
