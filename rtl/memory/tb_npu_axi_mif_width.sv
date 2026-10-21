`timescale 1ns/1ps
// 不依赖宿主浮点或模型包，验证三种原生拍宽的顺序、反压及 4 KiB 边界。
module tb_npu_axi_mif_width #(parameter int DATA_W=256);
  import npu_rtl_pkg::*;
  localparam int BYTES=DATA_W/8;
  logic clk=0,reset_n=0;
  always #2.5 clk=~clk;
  logic req_valid,req_ready,req_write,rsp_valid,rsp_ready;
  logic [47:0] req_addr;
  logic [DATA_W-1:0] req_data,rsp_data;
  logic [BYTES-1:0] req_strb;
  logic [7:0] req_len;
  logic [2:0] rsp_status;
  logic [7:0] awid,bid,arid,rid;
  logic [39:0] awaddr,araddr;
  logic [7:0] awlen,arlen;
  logic [2:0] awsize,arsize;
  logic awvalid,awready,wvalid,wready,wlast,bvalid,bready;
  logic arvalid,arready,rvalid,rready,rlast;
  logic [DATA_W-1:0] wdata,rdata;
  logic [BYTES-1:0] wstrb;
  logic idle,error;
  logic [47:0] error_addr;
  logic [2:0] error_status;
  npu_axi_mif_master #(.DATA_W(DATA_W)) dut(
    .clk_i(clk),.reset_n,.req_valid_i(req_valid),.req_ready_o(req_ready),
    .req_write_i(req_write),.req_addr_i(req_addr),.req_wdata_i(req_data),
    .req_wstrb_i(req_strb),.req_burst_len_i(req_len),
    .rsp_valid_o(rsp_valid),.rsp_ready_i(rsp_ready),.rsp_rdata_o(rsp_data),.rsp_status_o(rsp_status),
    .addr_base_i(48'd0),.addr_limit_i(48'd16383),
    .m_axi_awid_o(awid),.m_axi_awaddr_o(awaddr),.m_axi_awlen_o(awlen),.m_axi_awsize_o(awsize),
    .m_axi_awburst_o(),.m_axi_awlock_o(),.m_axi_awcache_o(),.m_axi_awprot_o(),.m_axi_awqos_o(),
    .m_axi_awvalid_o(awvalid),.m_axi_awready_i(awready),
    .m_axi_wdata_o(wdata),.m_axi_wstrb_o(wstrb),.m_axi_wlast_o(wlast),
    .m_axi_wvalid_o(wvalid),.m_axi_wready_i(wready),.m_axi_bid_i(bid),
    .m_axi_bresp_i(2'b00),.m_axi_bvalid_i(bvalid),.m_axi_bready_o(bready),
    .m_axi_arid_o(arid),.m_axi_araddr_o(araddr),.m_axi_arlen_o(arlen),.m_axi_arsize_o(arsize),
    .m_axi_arburst_o(),.m_axi_arlock_o(),.m_axi_arcache_o(),.m_axi_arprot_o(),.m_axi_arqos_o(),
    .m_axi_arvalid_o(arvalid),.m_axi_arready_i(arready),.m_axi_rid_i(rid),
    .m_axi_rdata_i(rdata),.m_axi_rresp_i(2'b00),.m_axi_rlast_i(rlast),
    .m_axi_rvalid_i(rvalid),.m_axi_rready_o(rready),.error_clear_i(1'b0),
    .error_valid_o(error),.error_addr_o(error_addr),.error_status_o(error_status),.mif_idle_o(idle));
  function automatic logic [DATA_W-1:0] pattern(input integer address);
    for(integer byte_index=0;byte_index<BYTES;byte_index++)
      pattern[byte_index*8+:8]=8'((address+byte_index)*37+((address+byte_index)>>4));
  endfunction
  integer cycle=0,head=0,tail=0,rleft=0,raddr=0;
  integer addresses[16],lengths[16];
  integer expected[2048],expected_head=0,expected_tail=0;
  integer writes=0,reads=0,duplex=0,errors=0;
  bit aw_seen=0,w_seen=0,expect_write=0,expect_error=0;
  logic [DATA_W-1:0] held_data;
  logic [2:0] held_status;
  bit stalled=0;
  assign arready=(tail-head)<8 && cycle%7!=0;
  assign awready=!aw_seen && cycle%3!=0;
  assign wready=!w_seen && cycle%5!=0;
  assign bid=0;
  assign rid=0;
  assign rvalid=rleft!=0;
  assign rdata=pattern(raddr);
  assign rlast=rleft==1;
  always @(posedge clk)if(reset_n)begin
    cycle<=cycle+1;
    if(arvalid && arready)begin
      if(arsize!=$clog2(BYTES) || araddr%BYTES || arid!=0)
        $fatal(1,"invalid native read address/size");
      if(integer'(araddr[11:0])+(integer'(arlen)+1)*BYTES>4096)
        $fatal(1,"burst crosses 4 KiB");
      addresses[tail%16]=integer'(araddr);lengths[tail%16]=integer'(arlen)+1;tail=tail+1;
    end
    if(rleft==0 && head<tail)begin
      raddr<=addresses[head%16];rleft<=lengths[head%16];head=head+1;
    end else if(rvalid && rready)begin
      raddr<=raddr+BYTES;rleft<=rleft-1;
    end
    if(awvalid && awready)begin
      if(awsize!=$clog2(BYTES) || awlen!=0 || awid!=0 || awaddr!=48'd12288)
        $fatal(1,"invalid native write address/size");
      aw_seen<=1;
    end
    if(wvalid && wready)begin
      if(!wlast || wdata!==pattern(12288) || wstrb!=={BYTES{1'b1}})
        $fatal(1,"write payload truncated");
      w_seen<=1;writes<=writes+1;
    end
    if(aw_seen && w_seen)bvalid<=1;
    if(bvalid && bready)begin bvalid<=0;aw_seen<=0;w_seen<=0;end
    if(wvalid && wready && rvalid && rready)duplex<=duplex+1;
    if(stalled && (!rsp_valid || held_data!==rsp_data || held_status!==rsp_status))
      $fatal(1,"response changed under backpressure");
    stalled<=rsp_valid && !rsp_ready;held_data<=rsp_data;held_status<=rsp_status;
    if(rsp_valid && rsp_ready)begin
      if(expected_head<expected_tail)begin
        if(rsp_status!=NPU_MEM_OK || rsp_data!==pattern(expected[expected_head]))
          $fatal(1,"read order/data mismatch index=%0d",expected_head);
        expected_head=expected_head+1;reads<=reads+1;
      end else if(expect_write)begin
        if(rsp_status!=NPU_MEM_OK)$fatal(1,"write failed");
        expect_write=0;
      end else if(expect_error)begin
        if(rsp_status!=NPU_MEM_ADDR)$fatal(1,"invalid request not rejected");
        expect_error=0;errors<=errors+1;
      end else $fatal(1,"unexpected response");
    end
  end
  always @(negedge clk)if(reset_n)rsp_ready=cycle%19>=6;
  task automatic send(input bit write_req,input integer address,input integer beats);
    @(negedge clk);
    req_valid=1;req_write=write_req;req_addr=48'(address);req_len=8'(beats-1);
    req_data=pattern(address);req_strb='1;
    do @(posedge clk);while(!req_ready);
    @(negedge clk);req_valid=0;
  endtask
  initial begin
    req_valid=0;req_write=0;req_addr=0;req_len=0;req_data=0;req_strb=0;
    rsp_ready=0;bvalid=0;
    repeat(4)@(negedge clk);reset_n=1;
    for(integer j=0;j<64;j++)begin expected[expected_tail]=j*BYTES;expected_tail++;end
    send(0,0,64);
    wait(reads>=4);expect_write=1;
    send(1,12288,1);
    for(integer j=0;j<64;j++)begin expected[expected_tail]=4096+j*BYTES;expected_tail++;end
    send(0,4096,64);
    wait(expected_head==expected_tail && !expect_write && idle);
    expect_error=1;send(0,BYTES/2,1);wait(!expect_error && idle);
    expect_error=1;send(0,4096-BYTES,2);wait(!expect_error && idle);
    expect_error=1;send(0,16384,1);wait(!expect_error && idle);
    if(reads!=128 || writes!=1 || duplex==0 || errors!=3)$fatal(1,"coverage missing");
    $display("MIF_NATIVE_WIDTH_PASS bits=%0d reads=%0d writes=%0d duplex=%0d errors=%0d",DATA_W,reads,writes,duplex,errors);
    $finish;
  end
  initial begin #100000;$fatal(1,"width test timeout");end
endmodule
