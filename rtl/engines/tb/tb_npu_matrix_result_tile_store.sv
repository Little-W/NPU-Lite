module tb_matrix_result_tile_store #(parameter int BITS=34);
  logic clk=0,reset_n=0,invalidate=0,capture=0,prepare=0,compact=0,consume=0;
  logic [1:0] topology=0,bgroup=0;
  logic [3:0] agroup=0;
  logic [2:0] pair=0;
  logic [16*BITS-1:0] payload=0;
  wire pending,ready;
  wire [511:0] low,high,raw;
  logic [BITS-1:0] reference [0:255];
  logic [63:0] rng=64'h942addee481253bc;
  integer checks=0;
  always #5 clk=~clk;
  npu_matrix_result_tile_store #(.RESULT_BITS(BITS)) dut(
    .clk_i(clk),.reset_n(reset_n),.invalidate_output_i(invalidate),.consume_i(consume),
    .capture_valid_i(capture),.topology_i(topology),.capture_a_group_i(agroup),
    .capture_b_group_i(bgroup),.capture_data_i(payload),.capture_pending_o(pending),
    .prepare_i(prepare),.pair_i(pair),.compact_i(compact),.prepared_o(ready),
    .low_o(low),.high_o(high),.raw_partial_o(raw));
  task automatic advance_rng;
    rng=rng^(rng<<13);rng=rng^(rng>>7);rng=rng^(rng<<17);
  endtask
  function automatic logic [31:0] clip(input logic [BITS-1:0] v);
    if(BITS==34)return v[BITS-1] ? 32'h7fffffff : v[BITS-2] ? 32'h80000000 : v[31:0];
    return v[32]==v[31] ? v[31:0] : v[32] ? 32'h80000000 : 32'h7fffffff;
  endfunction
  task automatic scoreboard_capture;
    integer lane;
    for(integer r=0;r<16;r++)for(integer c=0;c<16;c++)begin
      if(topology==0 && agroup==4'(r/4) && bgroup==2'(c/4))begin
        lane=(r%4)*4+c%4;reference[r*16+c]=payload[lane*BITS+:BITS];
      end
      if(topology==1 && agroup==4'(r/2) && bgroup==2'(c/8))begin
        lane=(r%2)*8+c%8;reference[r*16+c]=payload[lane*BITS+:BITS];
      end
      if(topology==2 && agroup==4'(r))reference[r*16+c]=payload[c*BITS+:BITS];
    end
  endtask
  task automatic check_views;
    integer index;
    for(integer row=0;row<16;row++)begin
      index=compact ? row*2 : row*16+int'(pair)*2;
      if(low[row*32+:32]!==clip(reference[index]) || high[row*32+:32]!==clip(reference[index+1]))
        $fatal(1,"view mismatch bits=%d compact=%d pair=%d row=%d",BITS,compact,pair,row);
      if(raw[row*32+:32]!==reference[row][31:0])$fatal(1,"raw mismatch row=%d",row);
      checks+=3;
    end
  endtask
  task automatic prepare_pair(input logic [2:0] requested_pair);
    @(negedge clk);pair=requested_pair;prepare=1;compact=0;
    for(integer timeout=0;timeout<16;timeout++)begin
      @(posedge clk);#1;
      if(ready)break;
      if(timeout==15)$fatal(1,"prepare timeout");
    end
    check_views;
    @(negedge clk);prepare=0;compact=1;
    #1;check_views;
    // Hold the packet across a downstream stall.
    repeat(3)begin @(posedge clk);#1;check_views;end
    @(negedge clk);compact=0;consume=1;
    @(posedge clk);#1;if(ready)$fatal(1,"consumed packet stayed valid");
    @(negedge clk);consume=0;
  endtask
  initial begin
    for(integer i=0;i<256;i++)reference[i]=0;
    repeat(3)@(posedge clk);@(negedge clk);reset_n=1;
    for(integer p=0;p<8;p++)prepare_pair(3'(p));
    for(integer sample=0;sample<96;sample++)begin
      @(negedge clk);capture=1;topology=2'(sample%4);
      advance_rng;agroup=rng[3:0];bgroup=rng[5:4];
      if(sample%3!=0)begin
        if(topology==0)agroup={2'd0,agroup[1:0]};
        if(topology==1)begin agroup={1'b0,agroup[2:0]};bgroup={1'b0,bgroup[0]};end
      end
      for(integer lane=0;lane<16;lane++)begin advance_rng;payload[lane*BITS+:BITS]=BITS'(rng);end
      @(posedge clk);scoreboard_capture;#1;
      @(negedge clk);capture=0;
      while(pending)begin @(posedge clk);#1;end
      // Task invalidation must not clear old tile contents.
      @(negedge clk);invalidate=1;@(posedge clk);@(negedge clk);invalidate=0;
      for(integer p=0;p<8;p++)prepare_pair(3'(p));
    end
    // Consecutive 1x16 captures replace the payload at the final write edge.
    for(integer sample=0;sample<32;sample++)begin
      @(negedge clk);capture=1;topology=2;agroup=4'(sample%16);bgroup=2'(sample%4);
      for(integer lane=0;lane<16;lane++)begin advance_rng;payload[lane*BITS+:BITS]=BITS'(rng);end
      @(posedge clk);scoreboard_capture;#1;@(negedge clk);capture=0;
      repeat(3)@(posedge clk);
    end
    while(pending)begin @(posedge clk);#1;end
    for(integer p=0;p<8;p++)prepare_pair(3'(p));
    @(negedge clk);reset_n=0;for(integer i=0;i<256;i++)reference[i]=0;
    repeat(2)@(posedge clk);@(negedge clk);reset_n=1;
    for(integer p=0;p<8;p++)prepare_pair(3'(p));
    $display("MATRIX_RESULT_BRAM_PASS bits=%d checks=%d",BITS,checks);$finish;
  end
  initial begin #2000000;$fatal(1,"test global timeout");end
endmodule
