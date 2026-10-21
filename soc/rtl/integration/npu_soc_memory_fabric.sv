`timescale 1ns/1ps
// CPU 保持 64 bit；NPU 访问 DDR 时保持原生拍宽，片上目标采用兼容宽度。
module npu_soc_memory_fabric #(
  parameter int NPU_DATA_W=256,SYSTEM_DATA_W=256,
  parameter bit ENABLE_DDR_SIM=0,DDR_SIM_ENABLE_TIMING=1,
  parameter logic [63:0] DDR_BASE_ADDR=64'h0000001000000000,
  parameter logic [63:0] DDR_SIZE_BYTES=64'd16*1024*1024*1024,
  parameter int DDR_SIM_T_CCD=1,DDR_CHANNELS=2,
  parameter bit ENABLE_EXTERNAL_DDR=0
)(input logic clk_i,reset_n,
  input logic [8-1:0] npu_awid,
  input logic [64-1:0] npu_awaddr,
  input logic [8-1:0] npu_awlen,
  input logic [3-1:0] npu_awsize,
  input logic [2-1:0] npu_awburst,
  input logic [1-1:0] npu_awlock,
  input logic [4-1:0] npu_awcache,
  input logic [3-1:0] npu_awprot,
  input logic [4-1:0] npu_awqos,
  input logic [1-1:0] npu_awvalid,
  output logic [1-1:0] npu_awready,
  input logic [NPU_DATA_W-1:0] npu_wdata,
  input logic [NPU_DATA_W/8-1:0] npu_wstrb,
  input logic [1-1:0] npu_wlast,
  input logic [1-1:0] npu_wvalid,
  output logic [1-1:0] npu_wready,
  output logic [8-1:0] npu_bid,
  output logic [2-1:0] npu_bresp,
  output logic [1-1:0] npu_bvalid,
  input logic [1-1:0] npu_bready,
  input logic [8-1:0] npu_arid,
  input logic [64-1:0] npu_araddr,
  input logic [8-1:0] npu_arlen,
  input logic [3-1:0] npu_arsize,
  input logic [2-1:0] npu_arburst,
  input logic [1-1:0] npu_arlock,
  input logic [4-1:0] npu_arcache,
  input logic [3-1:0] npu_arprot,
  input logic [4-1:0] npu_arqos,
  input logic [1-1:0] npu_arvalid,
  output logic [1-1:0] npu_arready,
  output logic [8-1:0] npu_rid,
  output logic [NPU_DATA_W-1:0] npu_rdata,
  output logic [2-1:0] npu_rresp,
  output logic [1-1:0] npu_rlast,
  output logic [1-1:0] npu_rvalid,
  input logic [1-1:0] npu_rready,
  input logic [2-1:0] cpu_awid,
  input logic [64-1:0] cpu_awaddr,
  input logic [8-1:0] cpu_awlen,
  input logic [3-1:0] cpu_awsize,
  input logic [2-1:0] cpu_awburst,
  input logic [1-1:0] cpu_awlock,
  input logic [4-1:0] cpu_awcache,
  input logic [3-1:0] cpu_awprot,
  input logic [4-1:0] cpu_awqos,
  input logic [1-1:0] cpu_awvalid,
  output logic [1-1:0] cpu_awready,
  input logic [64-1:0] cpu_wdata,
  input logic [64/8-1:0] cpu_wstrb,
  input logic [1-1:0] cpu_wlast,
  input logic [1-1:0] cpu_wvalid,
  output logic [1-1:0] cpu_wready,
  output logic [2-1:0] cpu_bid,
  output logic [2-1:0] cpu_bresp,
  output logic [1-1:0] cpu_bvalid,
  input logic [1-1:0] cpu_bready,
  input logic [2-1:0] cpu_arid,
  input logic [64-1:0] cpu_araddr,
  input logic [8-1:0] cpu_arlen,
  input logic [3-1:0] cpu_arsize,
  input logic [2-1:0] cpu_arburst,
  input logic [1-1:0] cpu_arlock,
  input logic [4-1:0] cpu_arcache,
  input logic [3-1:0] cpu_arprot,
  input logic [4-1:0] cpu_arqos,
  input logic [1-1:0] cpu_arvalid,
  output logic [1-1:0] cpu_arready,
  output logic [2-1:0] cpu_rid,
  output logic [64-1:0] cpu_rdata,
  output logic [2-1:0] cpu_rresp,
  output logic [1-1:0] cpu_rlast,
  output logic [1-1:0] cpu_rvalid,
  input logic [1-1:0] cpu_rready,
  output logic [8-1:0] compat_awid,
  output logic [64-1:0] compat_awaddr,
  output logic [8-1:0] compat_awlen,
  output logic [3-1:0] compat_awsize,
  output logic [2-1:0] compat_awburst,
  output logic [1-1:0] compat_awlock,
  output logic [4-1:0] compat_awcache,
  output logic [3-1:0] compat_awprot,
  output logic [4-1:0] compat_awqos,
  output logic [1-1:0] compat_awvalid,
  input logic [1-1:0] compat_awready,
  output logic [64-1:0] compat_wdata,
  output logic [64/8-1:0] compat_wstrb,
  output logic [1-1:0] compat_wlast,
  output logic [1-1:0] compat_wvalid,
  input logic [1-1:0] compat_wready,
  input logic [8-1:0] compat_bid,
  input logic [2-1:0] compat_bresp,
  input logic [1-1:0] compat_bvalid,
  output logic [1-1:0] compat_bready,
  output logic [8-1:0] compat_arid,
  output logic [64-1:0] compat_araddr,
  output logic [8-1:0] compat_arlen,
  output logic [3-1:0] compat_arsize,
  output logic [2-1:0] compat_arburst,
  output logic [1-1:0] compat_arlock,
  output logic [4-1:0] compat_arcache,
  output logic [3-1:0] compat_arprot,
  output logic [4-1:0] compat_arqos,
  output logic [1-1:0] compat_arvalid,
  input logic [1-1:0] compat_arready,
  input logic [8-1:0] compat_rid,
  input logic [64-1:0] compat_rdata,
  input logic [2-1:0] compat_rresp,
  input logic [1-1:0] compat_rlast,
  input logic [1-1:0] compat_rvalid,
  output logic [1-1:0] compat_rready,
  output logic [9-1:0] ddr_awid,
  output logic [64-1:0] ddr_awaddr,
  output logic [8-1:0] ddr_awlen,
  output logic [3-1:0] ddr_awsize,
  output logic [2-1:0] ddr_awburst,
  output logic [1-1:0] ddr_awlock,
  output logic [4-1:0] ddr_awcache,
  output logic [3-1:0] ddr_awprot,
  output logic [4-1:0] ddr_awqos,
  output logic [1-1:0] ddr_awvalid,
  input logic [1-1:0] ddr_awready,
  output logic [SYSTEM_DATA_W-1:0] ddr_wdata,
  output logic [SYSTEM_DATA_W/8-1:0] ddr_wstrb,
  output logic [1-1:0] ddr_wlast,
  output logic [1-1:0] ddr_wvalid,
  input logic [1-1:0] ddr_wready,
  input logic [9-1:0] ddr_bid,
  input logic [2-1:0] ddr_bresp,
  input logic [1-1:0] ddr_bvalid,
  output logic [1-1:0] ddr_bready,
  output logic [9-1:0] ddr_arid,
  output logic [64-1:0] ddr_araddr,
  output logic [8-1:0] ddr_arlen,
  output logic [3-1:0] ddr_arsize,
  output logic [2-1:0] ddr_arburst,
  output logic [1-1:0] ddr_arlock,
  output logic [4-1:0] ddr_arcache,
  output logic [3-1:0] ddr_arprot,
  output logic [4-1:0] ddr_arqos,
  output logic [1-1:0] ddr_arvalid,
  input logic [1-1:0] ddr_arready,
  input logic [9-1:0] ddr_rid,
  input logic [SYSTEM_DATA_W-1:0] ddr_rdata,
  input logic [2-1:0] ddr_rresp,
  input logic [1-1:0] ddr_rlast,
  input logic [1-1:0] ddr_rvalid,
  output logic [1-1:0] ddr_rready);
  logic [2*(8)-1:0] route_awid;
  logic [2*(64)-1:0] route_awaddr;
  logic [2*(8)-1:0] route_awlen;
  logic [2*(3)-1:0] route_awsize;
  logic [2*(2)-1:0] route_awburst;
  logic [2*(1)-1:0] route_awlock;
  logic [2*(4)-1:0] route_awcache;
  logic [2*(3)-1:0] route_awprot;
  logic [2*(4)-1:0] route_awqos;
  logic [2*(1)-1:0] route_awvalid;
  logic [2*(1)-1:0] route_awready;
  logic [2*(NPU_DATA_W)-1:0] route_wdata;
  logic [2*(NPU_DATA_W/8)-1:0] route_wstrb;
  logic [2*(1)-1:0] route_wlast;
  logic [2*(1)-1:0] route_wvalid;
  logic [2*(1)-1:0] route_wready;
  logic [2*(8)-1:0] route_bid;
  logic [2*(2)-1:0] route_bresp;
  logic [2*(1)-1:0] route_bvalid;
  logic [2*(1)-1:0] route_bready;
  logic [2*(8)-1:0] route_arid;
  logic [2*(64)-1:0] route_araddr;
  logic [2*(8)-1:0] route_arlen;
  logic [2*(3)-1:0] route_arsize;
  logic [2*(2)-1:0] route_arburst;
  logic [2*(1)-1:0] route_arlock;
  logic [2*(4)-1:0] route_arcache;
  logic [2*(3)-1:0] route_arprot;
  logic [2*(4)-1:0] route_arqos;
  logic [2*(1)-1:0] route_arvalid;
  logic [2*(1)-1:0] route_arready;
  logic [2*(8)-1:0] route_rid;
  logic [2*(NPU_DATA_W)-1:0] route_rdata;
  logic [2*(2)-1:0] route_rresp;
  logic [2*(1)-1:0] route_rlast;
  logic [2*(1)-1:0] route_rvalid;
  logic [2*(1)-1:0] route_rready;
  logic [1*(9)-1:0] memory_awid;
  logic [1*(64)-1:0] memory_awaddr;
  logic [1*(8)-1:0] memory_awlen;
  logic [1*(3)-1:0] memory_awsize;
  logic [1*(2)-1:0] memory_awburst;
  logic [1*(1)-1:0] memory_awlock;
  logic [1*(4)-1:0] memory_awcache;
  logic [1*(3)-1:0] memory_awprot;
  logic [1*(4)-1:0] memory_awqos;
  logic [1*(1)-1:0] memory_awvalid;
  logic [1*(1)-1:0] memory_awready;
  logic [1*(SYSTEM_DATA_W)-1:0] memory_wdata;
  logic [1*(SYSTEM_DATA_W/8)-1:0] memory_wstrb;
  logic [1*(1)-1:0] memory_wlast;
  logic [1*(1)-1:0] memory_wvalid;
  logic [1*(1)-1:0] memory_wready;
  logic [1*(9)-1:0] memory_bid;
  logic [1*(2)-1:0] memory_bresp;
  logic [1*(1)-1:0] memory_bvalid;
  logic [1*(1)-1:0] memory_bready;
  logic [1*(9)-1:0] memory_arid;
  logic [1*(64)-1:0] memory_araddr;
  logic [1*(8)-1:0] memory_arlen;
  logic [1*(3)-1:0] memory_arsize;
  logic [1*(2)-1:0] memory_arburst;
  logic [1*(1)-1:0] memory_arlock;
  logic [1*(4)-1:0] memory_arcache;
  logic [1*(3)-1:0] memory_arprot;
  logic [1*(4)-1:0] memory_arqos;
  logic [1*(1)-1:0] memory_arvalid;
  logic [1*(1)-1:0] memory_arready;
  logic [1*(9)-1:0] memory_rid;
  logic [1*(SYSTEM_DATA_W)-1:0] memory_rdata;
  logic [1*(2)-1:0] memory_rresp;
  logic [1*(1)-1:0] memory_rlast;
  logic [1*(1)-1:0] memory_rvalid;
  logic [1*(1)-1:0] memory_rready;
  npu_axi_region_router #(.DATA_W(NPU_DATA_W),.ADDR_W(64),.ID_W(8),
    .DDR_BASE(DDR_BASE_ADDR),.DDR_BYTES((ENABLE_DDR_SIM || ENABLE_EXTERNAL_DDR) ? DDR_SIZE_BYTES : 0)) u_router(
    .clk_i,.reset_n,
    .s_axi_awid_i(npu_awid),
    .s_axi_awaddr_i(npu_awaddr),
    .s_axi_awlen_i(npu_awlen),
    .s_axi_awsize_i(npu_awsize),
    .s_axi_awburst_i(npu_awburst),
    .s_axi_awlock_i(npu_awlock),
    .s_axi_awcache_i(npu_awcache),
    .s_axi_awprot_i(npu_awprot),
    .s_axi_awqos_i(npu_awqos),
    .s_axi_awvalid_i(npu_awvalid),
    .s_axi_awready_o(npu_awready),
    .s_axi_wdata_i(npu_wdata),
    .s_axi_wstrb_i(npu_wstrb),
    .s_axi_wlast_i(npu_wlast),
    .s_axi_wvalid_i(npu_wvalid),
    .s_axi_wready_o(npu_wready),
    .s_axi_bid_o(npu_bid),
    .s_axi_bresp_o(npu_bresp),
    .s_axi_bvalid_o(npu_bvalid),
    .s_axi_bready_i(npu_bready),
    .s_axi_arid_i(npu_arid),
    .s_axi_araddr_i(npu_araddr),
    .s_axi_arlen_i(npu_arlen),
    .s_axi_arsize_i(npu_arsize),
    .s_axi_arburst_i(npu_arburst),
    .s_axi_arlock_i(npu_arlock),
    .s_axi_arcache_i(npu_arcache),
    .s_axi_arprot_i(npu_arprot),
    .s_axi_arqos_i(npu_arqos),
    .s_axi_arvalid_i(npu_arvalid),
    .s_axi_arready_o(npu_arready),
    .s_axi_rid_o(npu_rid),
    .s_axi_rdata_o(npu_rdata),
    .s_axi_rresp_o(npu_rresp),
    .s_axi_rlast_o(npu_rlast),
    .s_axi_rvalid_o(npu_rvalid),
    .s_axi_rready_i(npu_rready),
    .m_axi_awid_o(route_awid),
    .m_axi_awaddr_o(route_awaddr),
    .m_axi_awlen_o(route_awlen),
    .m_axi_awsize_o(route_awsize),
    .m_axi_awburst_o(route_awburst),
    .m_axi_awlock_o(route_awlock),
    .m_axi_awcache_o(route_awcache),
    .m_axi_awprot_o(route_awprot),
    .m_axi_awqos_o(route_awqos),
    .m_axi_awvalid_o(route_awvalid),
    .m_axi_awready_i(route_awready),
    .m_axi_wdata_o(route_wdata),
    .m_axi_wstrb_o(route_wstrb),
    .m_axi_wlast_o(route_wlast),
    .m_axi_wvalid_o(route_wvalid),
    .m_axi_wready_i(route_wready),
    .m_axi_bid_i(route_bid),
    .m_axi_bresp_i(route_bresp),
    .m_axi_bvalid_i(route_bvalid),
    .m_axi_bready_o(route_bready),
    .m_axi_arid_o(route_arid),
    .m_axi_araddr_o(route_araddr),
    .m_axi_arlen_o(route_arlen),
    .m_axi_arsize_o(route_arsize),
    .m_axi_arburst_o(route_arburst),
    .m_axi_arlock_o(route_arlock),
    .m_axi_arcache_o(route_arcache),
    .m_axi_arprot_o(route_arprot),
    .m_axi_arqos_o(route_arqos),
    .m_axi_arvalid_o(route_arvalid),
    .m_axi_arready_i(route_arready),
    .m_axi_rid_i(route_rid),
    .m_axi_rdata_i(route_rdata),
    .m_axi_rresp_i(route_rresp),
    .m_axi_rlast_i(route_rlast),
    .m_axi_rvalid_i(route_rvalid),
    .m_axi_rready_o(route_rready)
  );
  alkaid_axi_width_adapter #(.S_DATA_W(NPU_DATA_W),.M_DATA_W(64),.ADDR_W(64),.ID_W(8)) u_onchip_width(
    .clk_i,.reset_n,
    .s_axi_awid_i(route_awid[0+:(8)]),
    .s_axi_awaddr_i(route_awaddr[0+:(64)]),
    .s_axi_awlen_i(route_awlen[0+:(8)]),
    .s_axi_awsize_i(route_awsize[0+:(3)]),
    .s_axi_awburst_i(route_awburst[0+:(2)]),
    .s_axi_awlock_i(route_awlock[0+:(1)]),
    .s_axi_awcache_i(route_awcache[0+:(4)]),
    .s_axi_awprot_i(route_awprot[0+:(3)]),
    .s_axi_awqos_i(route_awqos[0+:(4)]),
    .s_axi_awvalid_i(route_awvalid[0+:(1)]),
    .s_axi_awready_o(route_awready[0+:(1)]),
    .s_axi_wdata_i(route_wdata[0+:(NPU_DATA_W)]),
    .s_axi_wstrb_i(route_wstrb[0+:(NPU_DATA_W/8)]),
    .s_axi_wlast_i(route_wlast[0+:(1)]),
    .s_axi_wvalid_i(route_wvalid[0+:(1)]),
    .s_axi_wready_o(route_wready[0+:(1)]),
    .s_axi_bid_o(route_bid[0+:(8)]),
    .s_axi_bresp_o(route_bresp[0+:(2)]),
    .s_axi_bvalid_o(route_bvalid[0+:(1)]),
    .s_axi_bready_i(route_bready[0+:(1)]),
    .s_axi_arid_i(route_arid[0+:(8)]),
    .s_axi_araddr_i(route_araddr[0+:(64)]),
    .s_axi_arlen_i(route_arlen[0+:(8)]),
    .s_axi_arsize_i(route_arsize[0+:(3)]),
    .s_axi_arburst_i(route_arburst[0+:(2)]),
    .s_axi_arlock_i(route_arlock[0+:(1)]),
    .s_axi_arcache_i(route_arcache[0+:(4)]),
    .s_axi_arprot_i(route_arprot[0+:(3)]),
    .s_axi_arqos_i(route_arqos[0+:(4)]),
    .s_axi_arvalid_i(route_arvalid[0+:(1)]),
    .s_axi_arready_o(route_arready[0+:(1)]),
    .s_axi_rid_o(route_rid[0+:(8)]),
    .s_axi_rdata_o(route_rdata[0+:(NPU_DATA_W)]),
    .s_axi_rresp_o(route_rresp[0+:(2)]),
    .s_axi_rlast_o(route_rlast[0+:(1)]),
    .s_axi_rvalid_o(route_rvalid[0+:(1)]),
    .s_axi_rready_i(route_rready[0+:(1)]),
    .m_axi_awid_o(compat_awid),
    .m_axi_awaddr_o(compat_awaddr),
    .m_axi_awlen_o(compat_awlen),
    .m_axi_awsize_o(compat_awsize),
    .m_axi_awburst_o(compat_awburst),
    .m_axi_awlock_o(compat_awlock),
    .m_axi_awcache_o(compat_awcache),
    .m_axi_awprot_o(compat_awprot),
    .m_axi_awqos_o(compat_awqos),
    .m_axi_awvalid_o(compat_awvalid),
    .m_axi_awready_i(compat_awready),
    .m_axi_wdata_o(compat_wdata),
    .m_axi_wstrb_o(compat_wstrb),
    .m_axi_wlast_o(compat_wlast),
    .m_axi_wvalid_o(compat_wvalid),
    .m_axi_wready_i(compat_wready),
    .m_axi_bid_i(compat_bid),
    .m_axi_bresp_i(compat_bresp),
    .m_axi_bvalid_i(compat_bvalid),
    .m_axi_bready_o(compat_bready),
    .m_axi_arid_o(compat_arid),
    .m_axi_araddr_o(compat_araddr),
    .m_axi_arlen_o(compat_arlen),
    .m_axi_arsize_o(compat_arsize),
    .m_axi_arburst_o(compat_arburst),
    .m_axi_arlock_o(compat_arlock),
    .m_axi_arcache_o(compat_arcache),
    .m_axi_arprot_o(compat_arprot),
    .m_axi_arqos_o(compat_arqos),
    .m_axi_arvalid_o(compat_arvalid),
    .m_axi_arready_i(compat_arready),
    .m_axi_rid_i(compat_rid),
    .m_axi_rdata_i(compat_rdata),
    .m_axi_rresp_i(compat_rresp),
    .m_axi_rlast_i(compat_rlast),
    .m_axi_rvalid_i(compat_rvalid),
    .m_axi_rready_o(compat_rready)
  );
  alkaid_ddr_wide_fabric #(.SYSTEM_DATA_W(SYSTEM_DATA_W),.NPU_DATA_W(NPU_DATA_W),
    .ADDR_W(64),.LEGACY_ID_W(2),.NPU_ID_W(8)) u_ddr_fabric(
    .clk_i,.reset_n,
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
    .s_npu_axi_awid_i(route_awid[(8)+:(8)]),
    .s_npu_axi_awaddr_i(route_awaddr[(64)+:(64)]),
    .s_npu_axi_awlen_i(route_awlen[(8)+:(8)]),
    .s_npu_axi_awsize_i(route_awsize[(3)+:(3)]),
    .s_npu_axi_awburst_i(route_awburst[(2)+:(2)]),
    .s_npu_axi_awlock_i(route_awlock[(1)+:(1)]),
    .s_npu_axi_awcache_i(route_awcache[(4)+:(4)]),
    .s_npu_axi_awprot_i(route_awprot[(3)+:(3)]),
    .s_npu_axi_awqos_i(route_awqos[(4)+:(4)]),
    .s_npu_axi_awvalid_i(route_awvalid[(1)+:(1)]),
    .s_npu_axi_awready_o(route_awready[(1)+:(1)]),
    .s_npu_axi_wdata_i(route_wdata[(NPU_DATA_W)+:(NPU_DATA_W)]),
    .s_npu_axi_wstrb_i(route_wstrb[(NPU_DATA_W/8)+:(NPU_DATA_W/8)]),
    .s_npu_axi_wlast_i(route_wlast[(1)+:(1)]),
    .s_npu_axi_wvalid_i(route_wvalid[(1)+:(1)]),
    .s_npu_axi_wready_o(route_wready[(1)+:(1)]),
    .s_npu_axi_bid_o(route_bid[(8)+:(8)]),
    .s_npu_axi_bresp_o(route_bresp[(2)+:(2)]),
    .s_npu_axi_bvalid_o(route_bvalid[(1)+:(1)]),
    .s_npu_axi_bready_i(route_bready[(1)+:(1)]),
    .s_npu_axi_arid_i(route_arid[(8)+:(8)]),
    .s_npu_axi_araddr_i(route_araddr[(64)+:(64)]),
    .s_npu_axi_arlen_i(route_arlen[(8)+:(8)]),
    .s_npu_axi_arsize_i(route_arsize[(3)+:(3)]),
    .s_npu_axi_arburst_i(route_arburst[(2)+:(2)]),
    .s_npu_axi_arlock_i(route_arlock[(1)+:(1)]),
    .s_npu_axi_arcache_i(route_arcache[(4)+:(4)]),
    .s_npu_axi_arprot_i(route_arprot[(3)+:(3)]),
    .s_npu_axi_arqos_i(route_arqos[(4)+:(4)]),
    .s_npu_axi_arvalid_i(route_arvalid[(1)+:(1)]),
    .s_npu_axi_arready_o(route_arready[(1)+:(1)]),
    .s_npu_axi_rid_o(route_rid[(8)+:(8)]),
    .s_npu_axi_rdata_o(route_rdata[(NPU_DATA_W)+:(NPU_DATA_W)]),
    .s_npu_axi_rresp_o(route_rresp[(2)+:(2)]),
    .s_npu_axi_rlast_o(route_rlast[(1)+:(1)]),
    .s_npu_axi_rvalid_o(route_rvalid[(1)+:(1)]),
    .s_npu_axi_rready_i(route_rready[(1)+:(1)]),
    .m_ddr_axi_awid_o(memory_awid),
    .m_ddr_axi_awaddr_o(memory_awaddr),
    .m_ddr_axi_awlen_o(memory_awlen),
    .m_ddr_axi_awsize_o(memory_awsize),
    .m_ddr_axi_awburst_o(memory_awburst),
    .m_ddr_axi_awlock_o(memory_awlock),
    .m_ddr_axi_awcache_o(memory_awcache),
    .m_ddr_axi_awprot_o(memory_awprot),
    .m_ddr_axi_awqos_o(memory_awqos),
    .m_ddr_axi_awvalid_o(memory_awvalid),
    .m_ddr_axi_awready_i(memory_awready),
    .m_ddr_axi_wdata_o(memory_wdata),
    .m_ddr_axi_wstrb_o(memory_wstrb),
    .m_ddr_axi_wlast_o(memory_wlast),
    .m_ddr_axi_wvalid_o(memory_wvalid),
    .m_ddr_axi_wready_i(memory_wready),
    .m_ddr_axi_bid_i(memory_bid),
    .m_ddr_axi_bresp_i(memory_bresp),
    .m_ddr_axi_bvalid_i(memory_bvalid),
    .m_ddr_axi_bready_o(memory_bready),
    .m_ddr_axi_arid_o(memory_arid),
    .m_ddr_axi_araddr_o(memory_araddr),
    .m_ddr_axi_arlen_o(memory_arlen),
    .m_ddr_axi_arsize_o(memory_arsize),
    .m_ddr_axi_arburst_o(memory_arburst),
    .m_ddr_axi_arlock_o(memory_arlock),
    .m_ddr_axi_arcache_o(memory_arcache),
    .m_ddr_axi_arprot_o(memory_arprot),
    .m_ddr_axi_arqos_o(memory_arqos),
    .m_ddr_axi_arvalid_o(memory_arvalid),
    .m_ddr_axi_arready_i(memory_arready),
    .m_ddr_axi_rid_i(memory_rid),
    .m_ddr_axi_rdata_i(memory_rdata),
    .m_ddr_axi_rresp_i(memory_rresp),
    .m_ddr_axi_rlast_i(memory_rlast),
    .m_ddr_axi_rvalid_i(memory_rvalid),
    .m_ddr_axi_rready_o(memory_rready)
  );
  if(ENABLE_DDR_SIM)begin:gen_ddr_sim_target
`ifndef SYNTHESIS
    ddr_sim_axi_controller #(.C_S_AXI_ID_WIDTH(9),.C_S_AXI_ADDR_WIDTH(64),
      .C_S_AXI_DATA_WIDTH(SYSTEM_DATA_W),.BASE_ADDR(DDR_BASE_ADDR),
      .MEMORY_BYTES(DDR_SIZE_BYTES),.ENABLE_DDR_TIMING(DDR_SIM_ENABLE_TIMING),
      .DDR_T_CCD(DDR_SIM_T_CCD),.CHANNEL_COUNT(DDR_CHANNELS)) u_ddr_sim_axi_controller(
      .S_AXI_ACLK(clk_i),.S_AXI_ARESETN(reset_n),
      .S_AXI_AWID(memory_awid),
      .S_AXI_AWADDR(memory_awaddr),
      .S_AXI_AWLEN(memory_awlen),
      .S_AXI_AWSIZE(memory_awsize),
      .S_AXI_AWBURST(memory_awburst),
      .S_AXI_AWLOCK(memory_awlock),
      .S_AXI_AWCACHE(memory_awcache),
      .S_AXI_AWPROT(memory_awprot),
      .S_AXI_AWQOS(memory_awqos),
      .S_AXI_AWVALID(memory_awvalid),
      .S_AXI_AWREADY(memory_awready),
      .S_AXI_WDATA(memory_wdata),
      .S_AXI_WSTRB(memory_wstrb),
      .S_AXI_WLAST(memory_wlast),
      .S_AXI_WVALID(memory_wvalid),
      .S_AXI_WREADY(memory_wready),
      .S_AXI_BID(memory_bid),
      .S_AXI_BRESP(memory_bresp),
      .S_AXI_BVALID(memory_bvalid),
      .S_AXI_BREADY(memory_bready),
      .S_AXI_ARID(memory_arid),
      .S_AXI_ARADDR(memory_araddr),
      .S_AXI_ARLEN(memory_arlen),
      .S_AXI_ARSIZE(memory_arsize),
      .S_AXI_ARBURST(memory_arburst),
      .S_AXI_ARLOCK(memory_arlock),
      .S_AXI_ARCACHE(memory_arcache),
      .S_AXI_ARPROT(memory_arprot),
      .S_AXI_ARQOS(memory_arqos),
      .S_AXI_ARVALID(memory_arvalid),
      .S_AXI_ARREADY(memory_arready),
      .S_AXI_RID(memory_rid),
      .S_AXI_RDATA(memory_rdata),
      .S_AXI_RRESP(memory_rresp),
      .S_AXI_RLAST(memory_rlast),
      .S_AXI_RVALID(memory_rvalid),
      .S_AXI_RREADY(memory_rready)
    );
`endif
    assign ddr_awid='0;
    assign ddr_awaddr='0;
    assign ddr_awlen='0;
    assign ddr_awsize='0;
    assign ddr_awburst='0;
    assign ddr_awlock='0;
    assign ddr_awcache='0;
    assign ddr_awprot='0;
    assign ddr_awqos='0;
    assign ddr_awvalid='0;
    assign ddr_wdata='0;
    assign ddr_wstrb='0;
    assign ddr_wlast='0;
    assign ddr_wvalid='0;
    assign ddr_bready='0;
    assign ddr_arid='0;
    assign ddr_araddr='0;
    assign ddr_arlen='0;
    assign ddr_arsize='0;
    assign ddr_arburst='0;
    assign ddr_arlock='0;
    assign ddr_arcache='0;
    assign ddr_arprot='0;
    assign ddr_arqos='0;
    assign ddr_arvalid='0;
    assign ddr_rready='0;
  end else begin:gen_external_ddr
    assign ddr_awid=memory_awid;
    assign ddr_awaddr=memory_awaddr;
    assign ddr_awlen=memory_awlen;
    assign ddr_awsize=memory_awsize;
    assign ddr_awburst=memory_awburst;
    assign ddr_awlock=memory_awlock;
    assign ddr_awcache=memory_awcache;
    assign ddr_awprot=memory_awprot;
    assign ddr_awqos=memory_awqos;
    assign ddr_awvalid=memory_awvalid;
    assign memory_awready=ddr_awready;
    assign ddr_wdata=memory_wdata;
    assign ddr_wstrb=memory_wstrb;
    assign ddr_wlast=memory_wlast;
    assign ddr_wvalid=memory_wvalid;
    assign memory_wready=ddr_wready;
    assign memory_bid=ddr_bid;
    assign memory_bresp=ddr_bresp;
    assign memory_bvalid=ddr_bvalid;
    assign ddr_bready=memory_bready;
    assign ddr_arid=memory_arid;
    assign ddr_araddr=memory_araddr;
    assign ddr_arlen=memory_arlen;
    assign ddr_arsize=memory_arsize;
    assign ddr_arburst=memory_arburst;
    assign ddr_arlock=memory_arlock;
    assign ddr_arcache=memory_arcache;
    assign ddr_arprot=memory_arprot;
    assign ddr_arqos=memory_arqos;
    assign ddr_arvalid=memory_arvalid;
    assign memory_arready=ddr_arready;
    assign memory_rid=ddr_rid;
    assign memory_rdata=ddr_rdata;
    assign memory_rresp=ddr_rresp;
    assign memory_rlast=ddr_rlast;
    assign memory_rvalid=ddr_rvalid;
    assign ddr_rready=memory_rready;
  end
endmodule
