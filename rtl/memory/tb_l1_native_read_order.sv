`timescale 1ns/1ps
// 单级L1原生宽口：混合mask的多项在途、跨bank回绕、错误有序返回和背压。
module tb_l1_native_read_order;
  import npu_rtl_pkg::*;
  localparam int BANKS=64,DATA_W=4096,LANES=64,L1_BYTES=4096;
  logic clk=0,reset_n=0;
  always #2.5 clk=~clk;
  logic hv=0,hr,hresp,idle;
  logic [20:0] ha=0;
  logic [63:0] hd=0;
  logic [2:0] hs;
  logic qv=0,qr,rv,rready=0;
  logic [20:0] qa=0;
  logic [63:0] qm=0;
  logic [4095:0] rd;
  logic [2:0] rs;
  logic [20:0] addresses[12];
  logic [63:0] masks[12];
  logic [2:0] statuses[12];
  integer cycles=0,physical_reads=0;
  npu_l1buf #(.CLIENTS(1),.BANKS(BANKS),.L1_BYTES(L1_BYTES),
    .NATIVE_READ_ENABLE(1),.NATIVE_READ_DATA_W(DATA_W)) dut(
    .clk_i(clk),.reset_n,.req_valid_i(hv),.req_ready_o(hr),.req_write_i(1'b1),.req_addr_i(ha),
    .req_wdata_i(hd),.req_wstrb_i(8'hff),.rsp_valid_o(hresp),.rsp_ready_i(1'b1),
    .rsp_rdata_o(),.rsp_status_o(hs),.write_pending_o(),
    .native_req_valid_i(qv),.native_req_ready_o(qr),.native_req_addr_i(qa),.native_req_mask_i(qm),
    .native_rsp_valid_o(rv),.native_rsp_ready_i(rready),.native_rsp_data_o(rd),.native_rsp_status_o(rs),
    .panel_req_valid_i(1'b0),.panel_req_ready_o(),.panel_req_write_i(1'b0),.panel_req_b_only_i(1'b0),
    .panel_req_compact_a_i(1'b0),.panel_req_dtype_i(2'd0),.panel_req_a_base_i(21'd0),
    .panel_req_b_base_i(21'd0),.panel_req_c_base_i(21'd0),.panel_req_group_i(15'd0),
    .panel_req_pair_i(3'd0),.panel_req_wdata_i(1024'd0),.panel_rsp_valid_o(),.panel_rsp_ready_i(1'b0),
    .panel_rsp_rdata_o(),.panel_rsp_status_o(),.panel_write_pending_o(),.l1_idle_o(idle));
  function automatic logic[63:0] pattern(input integer byte_address);
    return 64'h0123456789abcdef ^ 64'(byte_address/8);
  endfunction
  always @(posedge clk)begin
    cycles<=cycles+1;
    physical_reads+=$countones(dut.native_grant);
    if(cycles>20000)$fatal(1,"native L1 order timeout");
  end
  task automatic check(input integer index);
    if(rs!==statuses[index])$fatal(1,"native status index=%0d got=%0d",index,rs);
    for(integer lane=0;lane<LANES;lane++)begin
      if(rd[lane*64+:64] !== ((statuses[index]==0 && masks[index][lane])
          ? pattern(int'(addresses[index])+8*lane) : 64'd0))
        $fatal(1,"native data order index=%0d lane=%0d",index,lane);
    end
  endtask
  initial begin
    repeat(6)@(negedge clk);reset_n=1;
    for(integer i=0;i<L1_BYTES;i+=8)begin
      @(negedge clk);hv=1;ha=21'(i);hd=pattern(i);
      do @(posedge clk);while(!hr);
      @(negedge clk);hv=0;wait(hresp);@(negedge clk);
      if(hs!=0)$fatal(1,"native init write failed");
    end
    wait(idle);
    for(integer i=0;i<12;i++)begin
      addresses[i]=21'(i*8);masks[i]='1;statuses[i]=NPU_L1_OK;
    end
    addresses[1]=21'd504;masks[1]=64'h5555555555555555;
    addresses[2]=21'(L1_BYTES-8);masks[2]=1;
    addresses[3]=21'(L1_BYTES-8);masks[3]=3;statuses[3]=NPU_L1_ADDR_FAULT;
    addresses[4]=21'd1;statuses[4]=NPU_L1_PROTOCOL_ERROR;
    masks[5]=0;
    addresses[6]=21'(L1_BYTES-512);
    masks[7]=64'hffff;
    addresses[8]=21'd3;masks[8]=0;statuses[8]=NPU_L1_PROTOCOL_ERROR;
    addresses[9]=21'(L1_BYTES);masks[9]=1;statuses[9]=NPU_L1_ADDR_FAULT;
    fork
      begin:producer
        for(integer i=0;i<12;i++)begin
          @(negedge clk);qv=1;qa=addresses[i];qm=masks[i];
          do @(posedge clk);while(!qr);
          @(negedge clk);qv=0;
        end
      end
      begin:consumer
        // 先填满在途额度，再恢复消费；每次输出还必须在背压下保持不变。
        repeat(35)@(negedge clk);
        for(integer i=0;i<12;i++)begin
          wait(rv);@(negedge clk);check(i);
          repeat(3)begin @(negedge clk);if(!rv)$fatal(1,"lost native valid");check(i);end
          rready=1;@(negedge clk);rready=0;
        end
      end
    join
    wait(idle);@(negedge clk);
    begin:count_reads
      integer expected_words=0;
      for(integer i=0;i<12;i++)if(statuses[i]==0)expected_words+=$countones(masks[i]);
      if(physical_reads!=expected_words)$fatal(1,"native surplus RAM reads got=%0d expected=%0d",physical_reads,expected_words);
    end
    $display("L1_NATIVE_READ_ORDER_PASS cases=12 words=%0d",physical_reads);$finish;
  end
endmodule
