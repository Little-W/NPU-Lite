`timescale 1ns/1ps
// 测试夹具：相同 DMA 用例可直接接 DDR，或与 64-bit CPU 参考主端共享宽系统总线。
module npu_wide_ddr_test_target #(
  parameter int DATA_W=256,parameter bit USE_SYSTEM_FABRIC=0,
  parameter int SYSTEM_DATA_W=256,
  localparam int MEM_DATA_W=USE_SYSTEM_FABRIC?SYSTEM_DATA_W:DATA_W,
  localparam int MEM_ID_W=USE_SYSTEM_FABRIC?9:8
)(input logic clk,reset_n,
  input logic [8-1:0] s_axi_awid,
  input logic [40-1:0] s_axi_awaddr,
  input logic [8-1:0] s_axi_awlen,
  input logic [3-1:0] s_axi_awsize,
  input logic [2-1:0] s_axi_awburst,
  input logic s_axi_awlock,
  input logic [4-1:0] s_axi_awcache,
  input logic [3-1:0] s_axi_awprot,
  input logic [4-1:0] s_axi_awqos,
  input logic s_axi_awvalid,
  output logic s_axi_awready,
  input logic [DATA_W-1:0] s_axi_wdata,
  input logic [DATA_W/8-1:0] s_axi_wstrb,
  input logic s_axi_wlast,
  input logic s_axi_wvalid,
  output logic s_axi_wready,
  output logic [8-1:0] s_axi_bid,
  output logic [2-1:0] s_axi_bresp,
  output logic s_axi_bvalid,
  input logic s_axi_bready,
  input logic [8-1:0] s_axi_arid,
  input logic [40-1:0] s_axi_araddr,
  input logic [8-1:0] s_axi_arlen,
  input logic [3-1:0] s_axi_arsize,
  input logic [2-1:0] s_axi_arburst,
  input logic s_axi_arlock,
  input logic [4-1:0] s_axi_arcache,
  input logic [3-1:0] s_axi_arprot,
  input logic [4-1:0] s_axi_arqos,
  input logic s_axi_arvalid,
  output logic s_axi_arready,
  output logic [8-1:0] s_axi_rid,
  output logic [DATA_W-1:0] s_axi_rdata,
  output logic [2-1:0] s_axi_rresp,
  output logic s_axi_rlast,
  output logic s_axi_rvalid,
  input logic s_axi_rready);
  logic [8-1:0] cpu_awid;
  logic [40-1:0] cpu_awaddr;
  logic [8-1:0] cpu_awlen;
  logic [3-1:0] cpu_awsize;
  logic [2-1:0] cpu_awburst;
  logic cpu_awlock;
  logic [4-1:0] cpu_awcache;
  logic [3-1:0] cpu_awprot;
  logic [4-1:0] cpu_awqos;
  logic cpu_awvalid;
  logic cpu_awready;
  logic [64-1:0] cpu_wdata;
  logic [8-1:0] cpu_wstrb;
  logic cpu_wlast;
  logic cpu_wvalid;
  logic cpu_wready;
  logic [8-1:0] cpu_bid;
  logic [2-1:0] cpu_bresp;
  logic cpu_bvalid;
  logic cpu_bready;
  logic [8-1:0] cpu_arid;
  logic [40-1:0] cpu_araddr;
  logic [8-1:0] cpu_arlen;
  logic [3-1:0] cpu_arsize;
  logic [2-1:0] cpu_arburst;
  logic cpu_arlock;
  logic [4-1:0] cpu_arcache;
  logic [3-1:0] cpu_arprot;
  logic [4-1:0] cpu_arqos;
  logic cpu_arvalid;
  logic cpu_arready;
  logic [8-1:0] cpu_rid;
  logic [64-1:0] cpu_rdata;
  logic [2-1:0] cpu_rresp;
  logic cpu_rlast;
  logic cpu_rvalid;
  logic cpu_rready;
  logic [MEM_ID_W-1:0] mem_awid;
  logic [40-1:0] mem_awaddr;
  logic [8-1:0] mem_awlen;
  logic [3-1:0] mem_awsize;
  logic [2-1:0] mem_awburst;
  logic mem_awlock;
  logic [4-1:0] mem_awcache;
  logic [3-1:0] mem_awprot;
  logic [4-1:0] mem_awqos;
  logic mem_awvalid;
  logic mem_awready;
  logic [MEM_DATA_W-1:0] mem_wdata;
  logic [MEM_DATA_W/8-1:0] mem_wstrb;
  logic mem_wlast;
  logic mem_wvalid;
  logic mem_wready;
  logic [MEM_ID_W-1:0] mem_bid;
  logic [2-1:0] mem_bresp;
  logic mem_bvalid;
  logic mem_bready;
  logic [MEM_ID_W-1:0] mem_arid;
  logic [40-1:0] mem_araddr;
  logic [8-1:0] mem_arlen;
  logic [3-1:0] mem_arsize;
  logic [2-1:0] mem_arburst;
  logic mem_arlock;
  logic [4-1:0] mem_arcache;
  logic [3-1:0] mem_arprot;
  logic [4-1:0] mem_arqos;
  logic mem_arvalid;
  logic mem_arready;
  logic [MEM_ID_W-1:0] mem_rid;
  logic [MEM_DATA_W-1:0] mem_rdata;
  logic [2-1:0] mem_rresp;
  logic mem_rlast;
  logic mem_rvalid;
  logic mem_rready;
  logic cpu_done;
  if(!USE_SYSTEM_FABRIC)begin:g_direct
    assign cpu_done=1;
    assign mem_awid=s_axi_awid;
    assign mem_awaddr=s_axi_awaddr;
    assign mem_awlen=s_axi_awlen;
    assign mem_awsize=s_axi_awsize;
    assign mem_awburst=s_axi_awburst;
    assign mem_awlock=s_axi_awlock;
    assign mem_awcache=s_axi_awcache;
    assign mem_awprot=s_axi_awprot;
    assign mem_awqos=s_axi_awqos;
    assign mem_awvalid=s_axi_awvalid;
    assign s_axi_awready=mem_awready;
    assign mem_wdata=s_axi_wdata;
    assign mem_wstrb=s_axi_wstrb;
    assign mem_wlast=s_axi_wlast;
    assign mem_wvalid=s_axi_wvalid;
    assign s_axi_wready=mem_wready;
    assign s_axi_bid=mem_bid;
    assign s_axi_bresp=mem_bresp;
    assign s_axi_bvalid=mem_bvalid;
    assign mem_bready=s_axi_bready;
    assign mem_arid=s_axi_arid;
    assign mem_araddr=s_axi_araddr;
    assign mem_arlen=s_axi_arlen;
    assign mem_arsize=s_axi_arsize;
    assign mem_arburst=s_axi_arburst;
    assign mem_arlock=s_axi_arlock;
    assign mem_arcache=s_axi_arcache;
    assign mem_arprot=s_axi_arprot;
    assign mem_arqos=s_axi_arqos;
    assign mem_arvalid=s_axi_arvalid;
    assign s_axi_arready=mem_arready;
    assign s_axi_rid=mem_rid;
    assign s_axi_rdata=mem_rdata;
    assign s_axi_rresp=mem_rresp;
    assign s_axi_rlast=mem_rlast;
    assign s_axi_rvalid=mem_rvalid;
    assign mem_rready=s_axi_rready;
  end else begin:g_system
    alkaid_ddr_wide_fabric #(.SYSTEM_DATA_W(SYSTEM_DATA_W),.NPU_DATA_W(DATA_W),
      .ADDR_W(40),.LEGACY_ID_W(8),.NPU_ID_W(8)) fabric(
      .clk_i(clk),.reset_n,
      .s_legacy_axi_awid_i(cpu_awid),
      .s_legacy_axi_awaddr_i(cpu_awaddr),
      .s_legacy_axi_awlen_i(cpu_awlen),
      .s_legacy_axi_awsize_i(cpu_awsize),
      .s_legacy_axi_awburst_i(cpu_awburst),
      .s_legacy_axi_awlock_i(cpu_awlock),
      .s_legacy_axi_awcache_i(cpu_awcache),
      .s_legacy_axi_awprot_i(cpu_awprot),
      .s_legacy_axi_awqos_i(cpu_awqos),
      .s_legacy_axi_awvalid_i(cpu_awvalid),
      .s_legacy_axi_awready_o(cpu_awready),
      .s_legacy_axi_wdata_i(cpu_wdata),
      .s_legacy_axi_wstrb_i(cpu_wstrb),
      .s_legacy_axi_wlast_i(cpu_wlast),
      .s_legacy_axi_wvalid_i(cpu_wvalid),
      .s_legacy_axi_wready_o(cpu_wready),
      .s_legacy_axi_bid_o(cpu_bid),
      .s_legacy_axi_bresp_o(cpu_bresp),
      .s_legacy_axi_bvalid_o(cpu_bvalid),
      .s_legacy_axi_bready_i(cpu_bready),
      .s_legacy_axi_arid_i(cpu_arid),
      .s_legacy_axi_araddr_i(cpu_araddr),
      .s_legacy_axi_arlen_i(cpu_arlen),
      .s_legacy_axi_arsize_i(cpu_arsize),
      .s_legacy_axi_arburst_i(cpu_arburst),
      .s_legacy_axi_arlock_i(cpu_arlock),
      .s_legacy_axi_arcache_i(cpu_arcache),
      .s_legacy_axi_arprot_i(cpu_arprot),
      .s_legacy_axi_arqos_i(cpu_arqos),
      .s_legacy_axi_arvalid_i(cpu_arvalid),
      .s_legacy_axi_arready_o(cpu_arready),
      .s_legacy_axi_rid_o(cpu_rid),
      .s_legacy_axi_rdata_o(cpu_rdata),
      .s_legacy_axi_rresp_o(cpu_rresp),
      .s_legacy_axi_rlast_o(cpu_rlast),
      .s_legacy_axi_rvalid_o(cpu_rvalid),
      .s_legacy_axi_rready_i(cpu_rready),
      .s_npu_axi_awid_i(s_axi_awid),
      .s_npu_axi_awaddr_i(s_axi_awaddr),
      .s_npu_axi_awlen_i(s_axi_awlen),
      .s_npu_axi_awsize_i(s_axi_awsize),
      .s_npu_axi_awburst_i(s_axi_awburst),
      .s_npu_axi_awlock_i(s_axi_awlock),
      .s_npu_axi_awcache_i(s_axi_awcache),
      .s_npu_axi_awprot_i(s_axi_awprot),
      .s_npu_axi_awqos_i(s_axi_awqos),
      .s_npu_axi_awvalid_i(s_axi_awvalid),
      .s_npu_axi_awready_o(s_axi_awready),
      .s_npu_axi_wdata_i(s_axi_wdata),
      .s_npu_axi_wstrb_i(s_axi_wstrb),
      .s_npu_axi_wlast_i(s_axi_wlast),
      .s_npu_axi_wvalid_i(s_axi_wvalid),
      .s_npu_axi_wready_o(s_axi_wready),
      .s_npu_axi_bid_o(s_axi_bid),
      .s_npu_axi_bresp_o(s_axi_bresp),
      .s_npu_axi_bvalid_o(s_axi_bvalid),
      .s_npu_axi_bready_i(s_axi_bready),
      .s_npu_axi_arid_i(s_axi_arid),
      .s_npu_axi_araddr_i(s_axi_araddr),
      .s_npu_axi_arlen_i(s_axi_arlen),
      .s_npu_axi_arsize_i(s_axi_arsize),
      .s_npu_axi_arburst_i(s_axi_arburst),
      .s_npu_axi_arlock_i(s_axi_arlock),
      .s_npu_axi_arcache_i(s_axi_arcache),
      .s_npu_axi_arprot_i(s_axi_arprot),
      .s_npu_axi_arqos_i(s_axi_arqos),
      .s_npu_axi_arvalid_i(s_axi_arvalid),
      .s_npu_axi_arready_o(s_axi_arready),
      .s_npu_axi_rid_o(s_axi_rid),
      .s_npu_axi_rdata_o(s_axi_rdata),
      .s_npu_axi_rresp_o(s_axi_rresp),
      .s_npu_axi_rlast_o(s_axi_rlast),
      .s_npu_axi_rvalid_o(s_axi_rvalid),
      .s_npu_axi_rready_i(s_axi_rready),
      .m_ddr_axi_awid_o(mem_awid),
      .m_ddr_axi_awaddr_o(mem_awaddr),
      .m_ddr_axi_awlen_o(mem_awlen),
      .m_ddr_axi_awsize_o(mem_awsize),
      .m_ddr_axi_awburst_o(mem_awburst),
      .m_ddr_axi_awlock_o(mem_awlock),
      .m_ddr_axi_awcache_o(mem_awcache),
      .m_ddr_axi_awprot_o(mem_awprot),
      .m_ddr_axi_awqos_o(mem_awqos),
      .m_ddr_axi_awvalid_o(mem_awvalid),
      .m_ddr_axi_awready_i(mem_awready),
      .m_ddr_axi_wdata_o(mem_wdata),
      .m_ddr_axi_wstrb_o(mem_wstrb),
      .m_ddr_axi_wlast_o(mem_wlast),
      .m_ddr_axi_wvalid_o(mem_wvalid),
      .m_ddr_axi_wready_i(mem_wready),
      .m_ddr_axi_bid_i(mem_bid),
      .m_ddr_axi_bresp_i(mem_bresp),
      .m_ddr_axi_bvalid_i(mem_bvalid),
      .m_ddr_axi_bready_o(mem_bready),
      .m_ddr_axi_arid_o(mem_arid),
      .m_ddr_axi_araddr_o(mem_araddr),
      .m_ddr_axi_arlen_o(mem_arlen),
      .m_ddr_axi_arsize_o(mem_arsize),
      .m_ddr_axi_arburst_o(mem_arburst),
      .m_ddr_axi_arlock_o(mem_arlock),
      .m_ddr_axi_arcache_o(mem_arcache),
      .m_ddr_axi_arprot_o(mem_arprot),
      .m_ddr_axi_arqos_o(mem_arqos),
      .m_ddr_axi_arvalid_o(mem_arvalid),
      .m_ddr_axi_arready_i(mem_arready),
      .m_ddr_axi_rid_i(mem_rid),
      .m_ddr_axi_rdata_i(mem_rdata),
      .m_ddr_axi_rresp_i(mem_rresp),
      .m_ddr_axi_rlast_i(mem_rlast),
      .m_ddr_axi_rvalid_i(mem_rvalid),
      .m_ddr_axi_rready_o(mem_rready));
    logic req_valid=0,req_ready,req_write=0,rsp_valid,rsp_ready=1;
    logic [47:0] req_addr=0;
    logic [63:0] req_data=0,rsp_data;
    logic [7:0] req_strb=0,req_len=0;
    logic [2:0] rsp_status;
    npu_axi_mif_master #(.DATA_W(64)) cpu_master(
      .clk_i(clk),.reset_n,.req_valid_i(req_valid),.req_ready_o(req_ready),
      .req_write_i(req_write),.req_addr_i(req_addr),.req_wdata_i(req_data),
      .req_wstrb_i(req_strb),.req_burst_len_i(req_len),
      .rsp_valid_o(rsp_valid),.rsp_ready_i(rsp_ready),.rsp_rdata_o(rsp_data),.rsp_status_o(rsp_status),
      .addr_base_i(48'd0),.addr_limit_i(48'hffffffffff),
      .m_axi_awid_o(cpu_awid),
      .m_axi_awaddr_o(cpu_awaddr),
      .m_axi_awlen_o(cpu_awlen),
      .m_axi_awsize_o(cpu_awsize),
      .m_axi_awburst_o(cpu_awburst),
      .m_axi_awlock_o(cpu_awlock),
      .m_axi_awcache_o(cpu_awcache),
      .m_axi_awprot_o(cpu_awprot),
      .m_axi_awqos_o(cpu_awqos),
      .m_axi_awvalid_o(cpu_awvalid),
      .m_axi_awready_i(cpu_awready),
      .m_axi_wdata_o(cpu_wdata),
      .m_axi_wstrb_o(cpu_wstrb),
      .m_axi_wlast_o(cpu_wlast),
      .m_axi_wvalid_o(cpu_wvalid),
      .m_axi_wready_i(cpu_wready),
      .m_axi_bid_i(cpu_bid),
      .m_axi_bresp_i(cpu_bresp),
      .m_axi_bvalid_i(cpu_bvalid),
      .m_axi_bready_o(cpu_bready),
      .m_axi_arid_o(cpu_arid),
      .m_axi_araddr_o(cpu_araddr),
      .m_axi_arlen_o(cpu_arlen),
      .m_axi_arsize_o(cpu_arsize),
      .m_axi_arburst_o(cpu_arburst),
      .m_axi_arlock_o(cpu_arlock),
      .m_axi_arcache_o(cpu_arcache),
      .m_axi_arprot_o(cpu_arprot),
      .m_axi_arqos_o(cpu_arqos),
      .m_axi_arvalid_o(cpu_arvalid),
      .m_axi_arready_i(cpu_arready),
      .m_axi_rid_i(cpu_rid),
      .m_axi_rdata_i(cpu_rdata),
      .m_axi_rresp_i(cpu_rresp),
      .m_axi_rlast_i(cpu_rlast),
      .m_axi_rvalid_i(cpu_rvalid),
      .m_axi_rready_o(cpu_rready),
      .error_clear_i(1'b0),
.error_valid_o(),
.error_addr_o(),
.error_status_o(),
.mif_idle_o());
    task automatic cpu_request(input bit wr,input logic [47:0] address,input integer count);
      @(negedge clk);req_valid=1;req_write=wr;req_addr=address;req_len=8'(count-1);
      req_data=64'h1122334455667788;req_strb=8'b11010101;
      do @(posedge clk);while(!req_ready);
      @(negedge clk);req_valid=0;
    endtask
    initial begin
      cpu_done=0;
      wait(reset_n);
      repeat(8)@(negedge clk);
      cpu_request(0,48'd16384,32);
      for(integer word_index=0;word_index<32;word_index++)begin
        while(!rsp_valid)@(negedge clk);
        if(rsp_status!=0)$fatal(1,"CPU wide-fabric read failed");
        for(integer byte_index=0;byte_index<8;byte_index++)
          if(rsp_data[byte_index*8+:8]!==8'((word_index*8+byte_index)*53+((word_index*8+byte_index)>>7)))
            $fatal(1,"CPU response corrupted by NPU arbitration");
        @(negedge clk);
      end
      cpu_request(1,48'd12296,1);
      while(!rsp_valid)@(negedge clk);
      if(rsp_status!=0)$fatal(1,"CPU partial write failed");
      @(negedge clk);
      cpu_request(0,48'd12296,1);
      while(!rsp_valid)@(negedge clk);
      if(rsp_status!=0 || rsp_data!==64'h1122004400660088)
        $fatal(1,"CPU narrow byte strobe or data lane failed got=%h",rsp_data);
      @(negedge clk);cpu_done=1;
      $display("CPU64_WIDE_FABRIC_PASS system_bits=%0d npu_bits=%0d",SYSTEM_DATA_W,DATA_W);
    end
  end
  ddr_sim_axi_controller #(.C_S_AXI_DATA_WIDTH(MEM_DATA_W),.C_S_AXI_ID_WIDTH(MEM_ID_W),
    .C_S_AXI_ADDR_WIDTH(40),.BASE_ADDR(0),.MEMORY_BYTES(64'd16*1024*1024*1024),
    .CHANNEL_COUNT(2),.DDR_T_CCD(1)) model(
    .S_AXI_ACLK(clk),.S_AXI_ARESETN(reset_n),
    .S_AXI_AWID(mem_awid),
    .S_AXI_AWADDR(mem_awaddr),
    .S_AXI_AWLEN(mem_awlen),
    .S_AXI_AWSIZE(mem_awsize),
    .S_AXI_AWBURST(mem_awburst),
    .S_AXI_AWLOCK(mem_awlock),
    .S_AXI_AWCACHE(mem_awcache),
    .S_AXI_AWPROT(mem_awprot),
    .S_AXI_AWQOS(mem_awqos),
    .S_AXI_AWVALID(mem_awvalid),
    .S_AXI_AWREADY(mem_awready),
    .S_AXI_WDATA(mem_wdata),
    .S_AXI_WSTRB(mem_wstrb),
    .S_AXI_WLAST(mem_wlast),
    .S_AXI_WVALID(mem_wvalid),
    .S_AXI_WREADY(mem_wready),
    .S_AXI_BID(mem_bid),
    .S_AXI_BRESP(mem_bresp),
    .S_AXI_BVALID(mem_bvalid),
    .S_AXI_BREADY(mem_bready),
    .S_AXI_ARID(mem_arid),
    .S_AXI_ARADDR(mem_araddr),
    .S_AXI_ARLEN(mem_arlen),
    .S_AXI_ARSIZE(mem_arsize),
    .S_AXI_ARBURST(mem_arburst),
    .S_AXI_ARLOCK(mem_arlock),
    .S_AXI_ARCACHE(mem_arcache),
    .S_AXI_ARPROT(mem_arprot),
    .S_AXI_ARQOS(mem_arqos),
    .S_AXI_ARVALID(mem_arvalid),
    .S_AXI_ARREADY(mem_arready),
    .S_AXI_RID(mem_rid),
    .S_AXI_RDATA(mem_rdata),
    .S_AXI_RRESP(mem_rresp),
    .S_AXI_RLAST(mem_rlast),
    .S_AXI_RVALID(mem_rvalid),
    .S_AXI_RREADY(mem_rready));
  // 用系统 byte 地址预置测试数据，兼容一个系统字中多个 NPU 子字的情况。
  task automatic seed(input longint unsigned address,input logic [DATA_W-1:0] data);
    longint unsigned key;
    logic [MEM_DATA_W-1:0] old;
    for(integer byte_index=0;byte_index<DATA_W/8;byte_index++)begin
      key=(address+64'(byte_index))/(MEM_DATA_W/8);
      old=model.sparse_mem.exists(key) ? model.sparse_mem[key] : '0;
      old[((address+64'(byte_index))%(MEM_DATA_W/8))*8+:8]=data[byte_index*8+:8];
      model.sparse_mem[key]=old;
    end
  endtask
  function automatic logic [DATA_W-1:0] memory_read(input logic [39:0] address);
    logic [MEM_DATA_W-1:0] value;
    // 按 byte 重新组成一个 NPU 字，覆盖系统宽度大于或小于 NPU 的情况。
    for(integer byte_index=0;byte_index<DATA_W/8;byte_index++)begin
      value=model.memory_read(address+40'(byte_index));
      memory_read[byte_index*8+:8]=value[((address+40'(byte_index))%(MEM_DATA_W/8))*8+:8];
    end
  endfunction
endmodule
