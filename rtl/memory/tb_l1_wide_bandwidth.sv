`timescale 1ns/1ps
// 真实1R1W bank与宽端口持续吞吐：同时写回、窄读竞争、反压、有序返回。
module tb_l1_wide_bandwidth #(
  parameter int DATA_W=4096,BANKS=64,
  parameter bit NATIVE=1,
  localparam int LANES=DATA_W/64,CLIENTS=LANES+2,BYTES=DATA_W/8
);
  logic clk=0,reset_n=0;
  always #2.5 clk=~clk;
  logic [CLIENTS-1:0] qv,qr,qw,rv,rr;
  logic [CLIENTS*21-1:0] qa;
  logic [CLIENTS*64-1:0] qd,rd;
  logic [CLIENTS*8-1:0] qs;
  logic [CLIENTS*3-1:0] rs;
  logic [LANES-1:0] lv,lr,lw,lrv,lrr;
  logic [LANES*21-1:0] la;
  logic [DATA_W-1:0] ld,lrd,data;
  logic [LANES*8-1:0] ls;
  logic [LANES*3-1:0] lrs;
  logic ready,valid,pop,idle,mem_idle;
  logic native_ready,native_valid;
  logic [DATA_W-1:0] native_data;
  logic [2:0] native_status;
  if(NATIVE)begin:g_native_output
    assign ready=native_ready;assign valid=native_valid;assign data=native_data;assign status=native_status;
  end
  logic [2:0] status;
  logic init_valid=0,measure=0,with_narrow=0,with_stall=0,with_alias=0;
  logic [20:0] init_addr=0;
  logic [63:0] init_data=0;
  integer cycles=0,sent=0,retired=0,n_sent=0,n_retired=0,w_sent=0,w_retired=0;
  integer first=-1,last=-1,started=0;
  wire request=measure && sent<256;
  wire [20:0] address=21'h10000+21'((sent%16)*BYTES);
  assign pop=!with_stall || cycles-started>35;
  assign qv={lv,measure && with_narrow && n_sent<128,init_valid || measure};
  assign qw={lw,1'b0,1'b1};
  assign qa={la,21'h40000+21'((n_sent%32)*8),measure ? (with_alias ? 21'h10000 : 21'h50000)+21'((w_sent%16)*8) : init_addr};
  assign qd={ld,64'd0,measure ? (with_alias ? pattern(32'h10000/8+w_sent%16) : 64'(w_sent)) : init_data};
  assign qs={ls,8'd0,8'hff};
  assign rr={lrr,2'b11};
  assign lr=qr[CLIENTS-1:2];assign lrv=rv[CLIENTS-1:2];
  assign lrd=rd[CLIENTS*64-1:128];assign lrs=rs[CLIENTS*3-1:6];
  if(!NATIVE)begin:g_generic
  npu_l1_wide_port #(.DATA_W(DATA_W)) wide(
    .clk_i(clk),.reset_n,.req_valid_i(request),.req_ready_o(ready),
    .req_write_i(1'b0),.req_read_mask_i({LANES{1'b1}}),.req_addr_i(address),
    .req_wdata_i({DATA_W{1'b0}}),.req_wstrb_i({BYTES{1'b0}}),
    .rsp_valid_o(valid),.rsp_ready_i(pop),.rsp_rdata_o(data),.rsp_status_o(status),.idle_o(idle),
    .lane_req_valid_o(lv),.lane_req_ready_i(lr),.lane_req_write_o(lw),.lane_req_addr_o(la),
    .lane_req_wdata_o(ld),.lane_req_wstrb_o(ls),.lane_rsp_valid_i(lrv),.lane_rsp_ready_o(lrr),
    .lane_rsp_rdata_i(lrd),.lane_rsp_status_i(lrs));
  end else begin:g_native_unused
    assign lv=0;assign lw=0;assign la=0;assign ld=0;assign ls=0;assign lrr=0;assign idle=mem_idle;
  end
  npu_l1buf #(.CLIENTS(CLIENTS),.BANKS(BANKS),.L1_BYTES(2*1024*1024),
    .NATIVE_READ_ENABLE(NATIVE),.NATIVE_READ_DATA_W(DATA_W)) mem(
    .clk_i(clk),.reset_n,
    .native_req_valid_i(NATIVE && request),.native_req_ready_o(native_ready),
    .native_req_addr_i(address),.native_req_mask_i({LANES{1'b1}}),
    .native_rsp_valid_o(native_valid),.native_rsp_ready_i(pop),.native_rsp_data_o(native_data),.native_rsp_status_o(native_status),
    .req_valid_i(qv),.req_ready_o(qr),.req_write_i(qw),.req_addr_i(qa),
    .req_wdata_i(qd),.req_wstrb_i(qs),.rsp_valid_o(rv),.rsp_ready_i(rr),.rsp_rdata_o(rd),.rsp_status_o(rs),
    .panel_req_valid_i(1'b0),.panel_req_ready_o(),.panel_req_write_i(1'b0),.panel_req_b_only_i(1'b0),
    .panel_req_compact_a_i(1'b0),.panel_req_dtype_i(2'd0),.panel_req_a_base_i(21'd0),
    .panel_req_b_base_i(21'd0),.panel_req_c_base_i(21'd0),.panel_req_group_i(15'd0),
    .panel_req_pair_i(3'd0),.panel_req_wdata_i(1024'd0),.panel_rsp_valid_o(),.panel_rsp_ready_i(1'b0),
    .panel_rsp_rdata_o(),.panel_rsp_status_o(),.write_pending_o(),.panel_write_pending_o(),.l1_idle_o(mem_idle));
  function automatic logic [63:0] pattern(input integer word_address);
    return 64'(word_address)^64'h0123456789abcdef;
  endfunction
  always @(posedge clk)begin
    cycles<=cycles+1;
    if(measure && request && ready)sent<=sent+1;
    if(measure && qv[1] && qr[1])n_sent<=n_sent+1;
    if(measure && qv[0] && qr[0])w_sent<=w_sent+1;
    if(measure && rv[0])begin
      if(rs[2:0]!=0)$fatal(1,"concurrent write fault");
      w_retired<=w_retired+1;
    end
    if(measure && rv[1])begin
      if(rs[5:3]!=0 || rd[127:64]!==pattern(32'h40000/8+n_retired%32))
        $fatal(1,"concurrent narrow read mismatch");
      n_retired<=n_retired+1;
    end
    if(valid && pop)begin
      if(status!=0)$fatal(1,"wide read fault");
      for(int lane=0;lane<LANES;lane++)
        if(data[lane*64+:64]!==pattern(32'h10000/8+(retired%16)*LANES+lane))
          $fatal(1,"wide return mismatch beat=%0d lane=%0d",retired,lane);
      if(first<0)first<=cycles;
      last<=cycles;retired<=retired+1;
    end
    if(cycles>100000)$fatal(1,"L1 bandwidth timeout");
  end
  task automatic write_word(input logic [20:0] a,input logic [63:0] d);
    @(negedge clk);init_valid=1;init_addr=a;init_data=d;
    do @(posedge clk);while(!qr[0]);
    @(negedge clk);init_valid=0;
    wait(rv[0]);@(negedge clk);
    if(rs[2:0]!=0)$fatal(1,"initial write fault");
  endtask
  task automatic run(input bit narrow,stalled,input bit alias_write=0);
    @(negedge clk);sent=0;retired=0;n_sent=0;n_retired=0;w_sent=0;w_retired=0;
    first=-1;last=-1;started=cycles;with_narrow=narrow;with_stall=stalled;with_alias=alias_write;measure=1;
    wait(retired==256);@(negedge clk);measure=0;
    wait(mem_idle && idle);repeat(3)@(negedge clk);
    $display("L1_WIDE_BANDWIDTH native=%0d width=%0d banks=%0d narrow=%0d stall=%0d alias=%0d beats=%0d output_cycles=%0d bytes_per_cycle_x1000=%0d writes=%0d narrow_reads=%0d",
      NATIVE,DATA_W,BANKS,narrow,stalled,alias_write,retired,last-first+1,256*BYTES*1000/(last-first+1),w_retired,n_retired);
    if(!narrow && !stalled && !alias_write && 256*1000/(last-first+1)<950)$fatal(1,"sustained L1 read rate below 95 percent");
    if(w_retired==0 || (narrow && n_retired==0))$fatal(1,"missing concurrent traffic");
  endtask
  initial begin
    repeat(6)@(negedge clk);reset_n=1;
    for(int word_index=0;word_index<16*LANES;word_index++)
      write_word(21'h10000+21'(word_index*8),pattern(32'h10000/8+word_index));
    for(int word_index=0;word_index<32;word_index++)
      write_word(21'h40000+21'(word_index*8),pattern(32'h40000/8+word_index));
    wait(mem_idle);run(0,0);run(1,0);run(1,1);run(1,0,1);
    $display("L1_WIDE_BANDWIDTH_PASS");$finish;
  end
endmodule
