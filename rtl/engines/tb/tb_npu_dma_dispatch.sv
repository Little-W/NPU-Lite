`timescale 1ns/1ps
module tb_npu_dma_dispatch #(parameter int DATA_W=256,parameter bit USE_SYSTEM_FABRIC=0,parameter int SYSTEM_DATA_W=256);
  import npu_rtl_pkg::*;
  localparam int BYTES=DATA_W/8,LANES=DATA_W/64,CLIENTS=2*LANES;
  localparam int TEST_BYTES=8205,ROUNDED=((TEST_BYTES+BYTES-1)/BYTES)*BYTES;
`ifdef NPU_SOC_DDR_DPI
  import "DPI-C" function void npu_soc_ddr_write_word(
    input longint unsigned byte_offset,input longint unsigned data);
`endif
  logic clk=0,reset_n=0;
  always #2.5 clk=~clk;
  logic task_valid=0,task_ready,src_l1,dst_l1,done_valid,done_ready=0;
  logic [47:0] src,dst,fault;
  logic [31:0] bytes;
  logic [7:0] status;
  logic [63:0] progress;
  logic [1:0] wp_valid,wp_ready,wp_rsp_valid,wp_rsp_ready;
  logic [41:0] wp_addr;
  logic [2*DATA_W-1:0] wp_data,wp_rdata;
  logic [2*BYTES-1:0] wp_strb;
  logic [5:0] wp_status;
  logic [CLIENTS-1:0] lane_valid,lane_ready,lane_write,lane_rsp_valid,lane_rsp_ready;
  logic [CLIENTS*21-1:0] lane_addr;
  logic [CLIENTS*64-1:0] lane_data,lane_rdata;
  logic [CLIENTS*8-1:0] lane_strb;
  logic [CLIENTS*3-1:0] lane_status,lane_status_raw;
  bit inject_l1_error=0,l1_error_injected=0;
  always_comb begin
    lane_status=lane_status_raw;
    if(inject_l1_error && !l1_error_injected)begin
      lane_status[0+:3]=NPU_L1_ECC_UNCORRECT;
      if(LANES>1)lane_status[(LANES-1)*3+:3]=NPU_L1_ECC_CORRECTED;
    end
  end
  always @(posedge clk) if(inject_l1_error && lane_rsp_valid[0] && lane_rsp_ready[0])
    l1_error_injected<=1;
  logic [CLIENTS-1:0] lane_allow;
  logic awvalid,awready_raw,wvalid,wready_raw,wlast,bvalid,bready;
  logic arvalid,arready_raw,rvalid_raw,rready,rlast;
  logic [7:0] awid,arid,bid,rid,awlen,arlen;
  logic [39:0] awaddr,araddr;
  logic [2:0] awsize,arsize;
  logic [DATA_W-1:0] wdata,rdata;
  logic [BYTES-1:0] wstrb;
  logic [1:0] bresp,rresp;
  integer cycles=0,ar_count=0,aw_count=0,r_beats=0,w_beats=0,duplex=0;
  integer write_run=0,write_peak=0,l1_run=0,l1_peak=0;
  bit stalls=0,inject_error=0,error_injected=0;
  wire a_allow=!stalls || cycles%13>=3;
  wire w_allow=!stalls || cycles%19>=7;
  wire r_allow=!stalls || cycles%17>=6;
  for(genvar lane=0;lane<CLIENTS;lane++)
    assign lane_allow[lane]=!stalls || (cycles+lane*3)%23>=7;
  function automatic [DATA_W-1:0] pattern(input integer offset);
    for(integer byte_index=0;byte_index<BYTES;byte_index++)
      pattern[byte_index*8+:8]=8'((offset+byte_index)*53+((offset+byte_index)>>7));
  endfunction
  logic [2047:0] descriptor;
  integer descriptor_rows=1;
  bit implicit_inner_stride=0;
  bit force_bad_desc=0;integer legacy_tasks=0;
  logic [7:0] descriptor_burst=255,descriptor_pending=8;
  always_comb begin
    descriptor='0;descriptor[7:0]=force_bad_desc ? 2 : 1;descriptor[15:8]=1;descriptor[31:16]=256;
    descriptor[64+:64]=64'(src);descriptor[256+:64]=64'(dst);
    descriptor[448+:32]=32'h41;
    descriptor[16'h40*8+:8]=descriptor_rows==1 ? 1 : 2;
    descriptor[16'h41*8+:8]=src_l1 ? 0 : 1;
    descriptor[16'h42*8+:8]=dst_l1 ? 0 : 1;
    descriptor[16'h44*8+:8]=descriptor_burst;descriptor[16'h45*8+:8]=descriptor_pending;
    descriptor[16'h48*8+:32]=descriptor_rows==1 ? bytes : 32'(descriptor_rows);
    descriptor[16'h4c*8+:32]=descriptor_rows==1 ? 0 : bytes;
    descriptor[16'h60*8+:32]=descriptor_rows==1 ? (implicit_inner_stride ? 0 : 1) : 128;
    descriptor[16'h64*8+:32]=implicit_inner_stride ? 0 : 1;
    descriptor[16'h78*8+:32]=descriptor_rows==1 ? (implicit_inner_stride ? 0 : 1) : 128;
    descriptor[16'h7c*8+:32]=implicit_inner_stride ? 0 : 1;
    descriptor[16'h98*8+:64]=src_l1 ? 64'd65536-64'(src) : 64'h10000000000-64'(src);
    descriptor[16'ha0*8+:64]=dst_l1 ? 64'd65536-64'(dst) : 64'h10000000000-64'(dst);
  end
  npu_dma_dispatch #(.DATA_W(DATA_W),.AXI_ID_W(8),.L1_BYTES(65536)) dut(
    .clk_i(clk),.reset_n,.task_valid_i(task_valid),.task_ready_o(task_ready),
    .opcode_i(descriptor_rows==1 ? 8'h20 : 8'h21),.command_id_i(12'd9),.desc_i(descriptor),
    .l1_req_ready_i(1'b0),.l1_rsp_valid_i(1'b0),.l1_rsp_rdata_i(64'd0),.l1_rsp_status_i(3'd0),
    .l1_copy_write_req_ready_i(1'b0),.l1_copy_write_rsp_valid_i(1'b0),.l1_copy_write_rsp_status_i(3'd0),
    .mif_req_ready_i(1'b0),.mif_rsp_valid_i(1'b0),.mif_rsp_rdata_i(64'd0),.mif_rsp_status_i(3'd0),
    .s_axis_eth_rx_tdata_i(64'd0),.s_axis_eth_rx_tkeep_i(8'd0),
    .s_axis_eth_rx_tlast_i(1'b0),.s_axis_eth_rx_tvalid_i(1'b0),
    .external_axis_start_i(1'b0),.external_axis_dst_addr_i(48'd0),.external_axis_byte_count_i(21'd0),
    .addr_base_i(48'd0),.addr_limit_i(48'hffffffffff),
    .done_valid_o(done_valid),.done_ready_i(done_ready),.done_status_o(status),
    .done_fault_addr_o(fault),.done_progress_o(progress),
    .wide_read_valid_o(wp_valid[0]),.wide_read_ready_i(wp_ready[0]),
    .wide_read_addr_o(wp_addr[0+:21]),.wide_read_rsp_valid_i(wp_rsp_valid[0]),
    .wide_read_rsp_ready_o(wp_rsp_ready[0]),.wide_read_rsp_data_i(wp_rdata[0+:DATA_W]),
    .wide_read_rsp_status_i(wp_status[0+:3]),
    .wide_write_valid_o(wp_valid[1]),.wide_write_ready_i(wp_ready[1]),
    .wide_write_addr_o(wp_addr[21+:21]),.wide_write_data_o(wp_data[DATA_W+:DATA_W]),
    .wide_write_strb_o(wp_strb[BYTES+:BYTES]),
    .wide_write_rsp_valid_i(wp_rsp_valid[1]),.wide_write_rsp_ready_o(wp_rsp_ready[1]),
    .wide_write_rsp_status_i(wp_status[3+:3]),
    .m_axi_awid_o(awid),
    .m_axi_awaddr_o(awaddr),
    .m_axi_awlen_o(awlen),
    .m_axi_awsize_o(awsize),
    .m_axi_awvalid_o(awvalid),
    .m_axi_awready_i(awready_raw && a_allow),
    .m_axi_wdata_o(wdata),
    .m_axi_wstrb_o(wstrb),
    .m_axi_wlast_o(wlast),
    .m_axi_wvalid_o(wvalid),
    .m_axi_wready_i(wready_raw && w_allow),
    .m_axi_bid_i(bid),
    .m_axi_bresp_i(bresp),
    .m_axi_bvalid_i(bvalid),
    .m_axi_bready_o(bready),
    .m_axi_arid_o(arid),
    .m_axi_araddr_o(araddr),
    .m_axi_arlen_o(arlen),
    .m_axi_arsize_o(arsize),
    .m_axi_arvalid_o(arvalid),
    .m_axi_arready_i(arready_raw && a_allow),
    .m_axi_rid_i(rid),
    .m_axi_rdata_i(rdata),
    .m_axi_rresp_i(inject_error && !error_injected ? 2'b10 : rresp),
    .m_axi_rlast_i(rlast),
    .m_axi_rvalid_i(rvalid_raw && r_allow),
    .m_axi_rready_o(rready),
    .m_axi_awburst_o(),
    .m_axi_awlock_o(),
    .m_axi_awcache_o(),
    .m_axi_awprot_o(),
    .m_axi_awqos_o(),
    .m_axi_arburst_o(),
    .m_axi_arlock_o(),
    .m_axi_arcache_o(),
    .m_axi_arprot_o(),
    .m_axi_arqos_o());
  assign wp_data[0+:DATA_W]='0;
  assign wp_strb[0+:BYTES]='0;
  for(genvar port_index=0;port_index<2;port_index++)begin:g_wide
    npu_l1_wide_port #(.DATA_W(DATA_W),.L1_BYTES(65536)) adapter(
    .req_read_mask_i('1),
      .clk_i(clk),.reset_n,.req_valid_i(wp_valid[port_index]),.req_ready_o(wp_ready[port_index]),
      .req_write_i(port_index==1),.req_addr_i(wp_addr[port_index*21+:21]),
      .req_wdata_i(wp_data[port_index*DATA_W+:DATA_W]),.req_wstrb_i(wp_strb[port_index*BYTES+:BYTES]),
      .rsp_valid_o(wp_rsp_valid[port_index]),.rsp_ready_i(wp_rsp_ready[port_index]),
      .rsp_rdata_o(wp_rdata[port_index*DATA_W+:DATA_W]),.rsp_status_o(wp_status[port_index*3+:3]),
      .lane_req_valid_o(lane_valid[port_index*LANES+:LANES]),
      .lane_req_ready_i(lane_ready[port_index*LANES+:LANES] & lane_allow[port_index*LANES+:LANES]),
      .lane_req_write_o(lane_write[port_index*LANES+:LANES]),
      .lane_req_addr_o(lane_addr[port_index*LANES*21+:LANES*21]),
      .lane_req_wdata_o(lane_data[port_index*DATA_W+:DATA_W]),
      .lane_req_wstrb_o(lane_strb[port_index*BYTES+:BYTES]),
      .lane_rsp_valid_i(lane_rsp_valid[port_index*LANES+:LANES]),
      .lane_rsp_ready_o(lane_rsp_ready[port_index*LANES+:LANES]),
      .lane_rsp_rdata_i(lane_rdata[port_index*DATA_W+:DATA_W]),
      .lane_rsp_status_i(lane_status[port_index*LANES*3+:LANES*3]),.idle_o());
  end
  npu_l1buf #(.CLIENTS(CLIENTS),.L1_BYTES(65536),.BANKS(16)) l1(
    .clk_i(clk),.reset_n,.req_valid_i(lane_valid & lane_allow),.req_ready_o(lane_ready),
    .req_write_i(lane_write),.req_addr_i(lane_addr),.req_wdata_i(lane_data),.req_wstrb_i(lane_strb),
    .rsp_valid_o(lane_rsp_valid),.rsp_ready_i(lane_rsp_ready),.rsp_rdata_o(lane_rdata),.rsp_status_o(lane_status_raw),
    .panel_req_valid_i(1'b0),.panel_req_ready_o(),.panel_req_write_i(1'b0),.panel_req_b_only_i(1'b0),
    .panel_req_compact_a_i(1'b0),.panel_req_dtype_i(2'd1),.panel_req_a_base_i('0),.panel_req_b_base_i('0),
    .panel_req_c_base_i('0),.panel_req_group_i('0),.panel_req_pair_i('0),.panel_req_wdata_i('0),
    .panel_rsp_valid_o(),.panel_rsp_ready_i(1'b1),.panel_rsp_rdata_o(),.panel_rsp_status_o(),
    .l1_idle_o(),.write_pending_o(),.panel_write_pending_o());
  npu_wide_ddr_test_target #(.DATA_W(DATA_W),.USE_SYSTEM_FABRIC(USE_SYSTEM_FABRIC),.SYSTEM_DATA_W(SYSTEM_DATA_W)) ddr(
    .clk,.reset_n,
    .s_axi_awid(awid),
    .s_axi_awaddr(awaddr),
    .s_axi_awlen(awlen),
    .s_axi_awsize(awsize),
    .s_axi_awburst(2'b01),
    .s_axi_awlock(1'b0),
    .s_axi_awcache(4'b0011),
    .s_axi_awprot(3'd0),
    .s_axi_awqos(4'd0),
    .s_axi_awvalid(awvalid && a_allow),
    .s_axi_awready(awready_raw),
    .s_axi_wdata(wdata),
    .s_axi_wstrb(wstrb),
    .s_axi_wlast(wlast),
    .s_axi_wvalid(wvalid && w_allow),
    .s_axi_wready(wready_raw),
    .s_axi_bid(bid),
    .s_axi_bresp(bresp),
    .s_axi_bvalid(bvalid),
    .s_axi_bready(bready),
    .s_axi_arid(arid),
    .s_axi_araddr(araddr),
    .s_axi_arlen(arlen),
    .s_axi_arsize(arsize),
    .s_axi_arburst(2'b01),
    .s_axi_arlock(1'b0),
    .s_axi_arcache(4'b0011),
    .s_axi_arprot(3'd0),
    .s_axi_arqos(4'd0),
    .s_axi_arvalid(arvalid && a_allow),
    .s_axi_arready(arready_raw),
    .s_axi_rid(rid),
    .s_axi_rdata(rdata),
    .s_axi_rresp(rresp),
    .s_axi_rlast(rlast),
    .s_axi_rvalid(rvalid_raw),
    .s_axi_rready(rready && r_allow));
  always @(posedge clk)if(reset_n)begin
    cycles<=cycles+1;
    if(arvalid && arready_raw && a_allow)begin
      ar_count<=ar_count+1;
      if(arsize!=$clog2(BYTES) || integer'(araddr[11:0])+(integer'(arlen)+1)*BYTES>4096)
        $fatal(1,"bad AR width or 4K boundary");
    end
    if(awvalid && awready_raw && a_allow)begin
      aw_count<=aw_count+1;
      if(awsize!=$clog2(BYTES) || integer'(awaddr[11:0])+(integer'(awlen)+1)*BYTES>4096)
        $fatal(1,"bad AW width or 4K boundary");
    end
    if(rvalid_raw && rready && r_allow)begin
      r_beats<=r_beats+1;
      if(inject_error && !error_injected)error_injected<=1;
    end
    if(wvalid && wready_raw && w_allow)w_beats<=w_beats+1;
    if(wvalid && wready_raw && w_allow && rvalid_raw && rready && r_allow)duplex<=duplex+1;
    if(wvalid && wready_raw && w_allow)begin
      write_run<=write_run+1;if(write_run+1>write_peak)write_peak<=write_run+1;
    end else write_run<=0;
    if(wp_valid[1] && wp_ready[1])begin
      l1_run<=l1_run+1;if(l1_run+1>l1_peak)l1_peak<=l1_run+1;
    end else l1_run<=0;
  end
  always @(posedge clk) if(reset_n)begin
    if(dut.task_fire && !dut.eligible)legacy_tasks<=legacy_tasks+1;
    if(arvalid && arready_raw && a_allow && arlen>descriptor_burst)
      $fatal(1,"descriptor read burst cap ignored");
    if(awvalid && awready_raw && a_allow && awlen>descriptor_burst)
      $fatal(1,"descriptor write burst cap ignored");
  end
  task automatic copy(input bit source_l1,destination_l1,input integer source,destination,length,
                      input logic [7:0] expected_status);
    integer start_cycle;
    @(negedge clk);
    task_valid=1;src_l1=source_l1;dst_l1=destination_l1;
    src=48'(source);dst=48'(destination);bytes=32'(length);start_cycle=cycles;
    do @(posedge clk);while(!task_ready);
    @(negedge clk);task_valid=0;
    while(!done_valid)@(negedge clk);
    if(status!=expected_status || (status==0 && progress!=64'(length*descriptor_rows)))
      $fatal(1,"DMA status/progress mismatch got=%0d expected=%0d progress=%0d",status,expected_status,progress);
    // 完成结果须保持，直到软件侧应答。
    repeat(5)begin @(negedge clk);if(!done_valid)$fatal(1,"done pulse lost");end
    $display("DMA_WIDE_COPY bits=%0d src_l1=%0d dst_l1=%0d bytes=%0d cycles=%0d status=%0d stalls=%0d",DATA_W,source_l1,destination_l1,length,cycles-start_cycle,status,stalls);
    done_ready=1;@(negedge clk);done_ready=0;
  endtask
  task automatic check_ddr(input integer address,input bit tail_preserved);
    logic [DATA_W-1:0] word_value;
    integer absolute_index;
    for(integer offset=0;offset<ROUNDED;offset+=BYTES)begin
      word_value=ddr.memory_read(40'(address+offset));
      for(integer byte_index=0;byte_index<BYTES;byte_index++)begin
        absolute_index=offset+byte_index;
        if(absolute_index<TEST_BYTES)begin
          if(word_value[byte_index*8+:8]!==8'(absolute_index*53+(absolute_index>>7)))
            $fatal(1,"byte mismatch offset=%0d got=%h",absolute_index,word_value[byte_index*8+:8]);
        end else if(tail_preserved && word_value[byte_index*8+:8]!==8'ha5)
          $fatal(1,"tail overwritten offset=%0d",absolute_index);
      end
    end
  endtask
  initial begin
    for(integer offset=0;offset<ROUNDED;offset+=BYTES)begin
`ifdef NPU_SOC_DDR_DPI
      for(integer lane=0;lane<DATA_W/64;lane++)begin
        npu_soc_ddr_write_word(64'(16384+offset+lane*8),64'(pattern(offset)>>(lane*64)));
        npu_soc_ddr_write_word(64'(32768+offset+lane*8),64'ha5a5a5a5a5a5a5a5);
        npu_soc_ddr_write_word(64'(49152+offset+lane*8),64'ha5a5a5a5a5a5a5a5);
      end
`else
      ddr.seed(64'(16384+offset),pattern(offset));
      ddr.seed(64'(32768+offset),{BYTES{8'ha5}});
      ddr.seed(64'(49152+offset),{BYTES{8'ha5}});
`endif
    end
    repeat(5)@(negedge clk);reset_n=1;
    // 先用已知填充值初始化 L1，随后检查尾部 byte strobe。
    copy(0,1,32768,4096,ROUNDED,0);
    copy(0,1,16384,4096,TEST_BYTES,0);
    copy(1,0,4096,32768,ROUNDED,0);check_ddr(32768,1);
    copy(0,0,16384,49152,TEST_BYTES,0);check_ddr(49152,1);
    stalls=1;
    copy(0,1,16384,4096,TEST_BYTES,0);
    copy(1,1,4096,32768,TEST_BYTES,0);
    copy(1,0,32768,49152,TEST_BYTES,0);check_ddr(49152,1);
    // COPY_ND 连续行：每行保持 64-byte 数据，行间 64-byte 间隙不能被写。
    implicit_inner_stride=1;
    copy(0,1,16384,4096,TEST_BYTES,0);
    descriptor_rows=3;
    copy(0,1,16384,4096,64,0);
    copy(1,0,4096,49152,64,0);
    for(integer row=0;row<3;row++)begin
      for(integer offset=0;offset<64;offset+=BYTES)begin
        if(ddr.memory_read(40'(49152+row*128+offset))!==pattern(row*128+offset))
          $fatal(1,"COPY_ND row mismatch row=%0d offset=%0d",row,offset);
      end
    end
    descriptor_rows=1;implicit_inner_stride=0;
    descriptor_burst=3;descriptor_pending=1;
    copy(0,0,16384,49152,TEST_BYTES,0);check_ddr(49152,1);
    descriptor_burst=255;descriptor_pending=8;
    force_bad_desc=1;
    copy(0,1,16384,4096,64,NPU_STATUS_BAD_DESC);
    force_bad_desc=0;
    if(legacy_tasks!=1)$fatal(1,"missing generic descriptor fallback");
    stalls=0;inject_l1_error=1;
    copy(1,0,4096,49152,64,NPU_STATUS_L1_ECC_UNCORRECTABLE);
    inject_l1_error=0;stalls=1;
    inject_error=1;
    copy(0,0,16384,49152,TEST_BYTES,NPU_STATUS_BUS_SLVERR);
    wait(ddr.cpu_done);
    if(!error_injected || duplex==0 ||
       ((!USE_SYSTEM_FABRIC || SYSTEM_DATA_W>=DATA_W) && (l1_peak<16 || write_peak<16)))
      $fatal(1,"missing parallel throughput or error coverage l1=%0d w=%0d duplex=%0d",l1_peak,write_peak,duplex);
    $display("DMA_DESCRIPTOR_WIDTH_ALL_PASS bits=%0d ar=%0d aw=%0d r_beats=%0d w_beats=%0d duplex=%0d l1_run=%0d write_run=%0d",DATA_W,ar_count,aw_count,r_beats,w_beats,duplex,l1_peak,write_peak);
    $finish;
  end
  initial begin
    #2000000;
    $fatal(1,"dispatch timeout bits=%0d state=%0d eligible=%0d",DATA_W,dut.state_q,dut.eligible);
  end
endmodule
