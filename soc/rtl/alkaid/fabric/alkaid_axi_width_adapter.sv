// AXI4 位宽边界：同宽时直接连接，异宽时使用固定版本的标准 INCR 转换器。
module alkaid_axi_width_adapter #(
  parameter int unsigned S_DATA_W=64,M_DATA_W=256,ADDR_W=64,ID_W=8
)(
  input logic clk_i,reset_n,
  input logic [ID_W-1:0] s_axi_awid_i,
  input logic [ADDR_W-1:0] s_axi_awaddr_i,
  input logic [8-1:0] s_axi_awlen_i,
  input logic [3-1:0] s_axi_awsize_i,
  input logic [2-1:0] s_axi_awburst_i,
  input logic s_axi_awlock_i,
  input logic [4-1:0] s_axi_awcache_i,
  input logic [3-1:0] s_axi_awprot_i,
  input logic [4-1:0] s_axi_awqos_i,
  input logic s_axi_awvalid_i,
  output logic s_axi_awready_o,
  input logic [S_DATA_W-1:0] s_axi_wdata_i,
  input logic [S_DATA_W/8-1:0] s_axi_wstrb_i,
  input logic s_axi_wlast_i,
  input logic s_axi_wvalid_i,
  output logic s_axi_wready_o,
  output logic [ID_W-1:0] s_axi_bid_o,
  output logic [2-1:0] s_axi_bresp_o,
  output logic s_axi_bvalid_o,
  input logic s_axi_bready_i,
  input logic [ID_W-1:0] s_axi_arid_i,
  input logic [ADDR_W-1:0] s_axi_araddr_i,
  input logic [8-1:0] s_axi_arlen_i,
  input logic [3-1:0] s_axi_arsize_i,
  input logic [2-1:0] s_axi_arburst_i,
  input logic s_axi_arlock_i,
  input logic [4-1:0] s_axi_arcache_i,
  input logic [3-1:0] s_axi_arprot_i,
  input logic [4-1:0] s_axi_arqos_i,
  input logic s_axi_arvalid_i,
  output logic s_axi_arready_o,
  output logic [ID_W-1:0] s_axi_rid_o,
  output logic [S_DATA_W-1:0] s_axi_rdata_o,
  output logic [2-1:0] s_axi_rresp_o,
  output logic s_axi_rlast_o,
  output logic s_axi_rvalid_o,
  input logic s_axi_rready_i,
  output logic [ID_W-1:0] m_axi_awid_o,
  output logic [ADDR_W-1:0] m_axi_awaddr_o,
  output logic [8-1:0] m_axi_awlen_o,
  output logic [3-1:0] m_axi_awsize_o,
  output logic [2-1:0] m_axi_awburst_o,
  output logic m_axi_awlock_o,
  output logic [4-1:0] m_axi_awcache_o,
  output logic [3-1:0] m_axi_awprot_o,
  output logic [4-1:0] m_axi_awqos_o,
  output logic m_axi_awvalid_o,
  input logic m_axi_awready_i,
  output logic [M_DATA_W-1:0] m_axi_wdata_o,
  output logic [M_DATA_W/8-1:0] m_axi_wstrb_o,
  output logic m_axi_wlast_o,
  output logic m_axi_wvalid_o,
  input logic m_axi_wready_i,
  input logic [ID_W-1:0] m_axi_bid_i,
  input logic [2-1:0] m_axi_bresp_i,
  input logic m_axi_bvalid_i,
  output logic m_axi_bready_o,
  output logic [ID_W-1:0] m_axi_arid_o,
  output logic [ADDR_W-1:0] m_axi_araddr_o,
  output logic [8-1:0] m_axi_arlen_o,
  output logic [3-1:0] m_axi_arsize_o,
  output logic [2-1:0] m_axi_arburst_o,
  output logic m_axi_arlock_o,
  output logic [4-1:0] m_axi_arcache_o,
  output logic [3-1:0] m_axi_arprot_o,
  output logic [4-1:0] m_axi_arqos_o,
  output logic m_axi_arvalid_o,
  input logic m_axi_arready_i,
  input logic [ID_W-1:0] m_axi_rid_i,
  input logic [M_DATA_W-1:0] m_axi_rdata_i,
  input logic [2-1:0] m_axi_rresp_i,
  input logic m_axi_rlast_i,
  input logic m_axi_rvalid_i,
  output logic m_axi_rready_o);
  if(S_DATA_W==M_DATA_W)begin:g_same_width
    assign m_axi_awid_o=s_axi_awid_i;
    assign m_axi_awaddr_o=s_axi_awaddr_i;
    assign m_axi_awlen_o=s_axi_awlen_i;
    assign m_axi_awsize_o=s_axi_awsize_i;
    assign m_axi_awburst_o=s_axi_awburst_i;
    assign m_axi_awlock_o=s_axi_awlock_i;
    assign m_axi_awcache_o=s_axi_awcache_i;
    assign m_axi_awprot_o=s_axi_awprot_i;
    assign m_axi_awqos_o=s_axi_awqos_i;
    assign m_axi_awvalid_o=s_axi_awvalid_i;
    assign s_axi_awready_o=m_axi_awready_i;
    assign m_axi_wdata_o=s_axi_wdata_i;
    assign m_axi_wstrb_o=s_axi_wstrb_i;
    assign m_axi_wlast_o=s_axi_wlast_i;
    assign m_axi_wvalid_o=s_axi_wvalid_i;
    assign s_axi_wready_o=m_axi_wready_i;
    assign s_axi_bid_o=m_axi_bid_i;
    assign s_axi_bresp_o=m_axi_bresp_i;
    assign s_axi_bvalid_o=m_axi_bvalid_i;
    assign m_axi_bready_o=s_axi_bready_i;
    assign m_axi_arid_o=s_axi_arid_i;
    assign m_axi_araddr_o=s_axi_araddr_i;
    assign m_axi_arlen_o=s_axi_arlen_i;
    assign m_axi_arsize_o=s_axi_arsize_i;
    assign m_axi_arburst_o=s_axi_arburst_i;
    assign m_axi_arlock_o=s_axi_arlock_i;
    assign m_axi_arcache_o=s_axi_arcache_i;
    assign m_axi_arprot_o=s_axi_arprot_i;
    assign m_axi_arqos_o=s_axi_arqos_i;
    assign m_axi_arvalid_o=s_axi_arvalid_i;
    assign s_axi_arready_o=m_axi_arready_i;
    assign s_axi_rid_o=m_axi_rid_i;
    assign s_axi_rdata_o=m_axi_rdata_i;
    assign s_axi_rresp_o=m_axi_rresp_i;
    assign s_axi_rlast_o=m_axi_rlast_i;
    assign s_axi_rvalid_o=m_axi_rvalid_i;
    assign m_axi_rready_o=s_axi_rready_i;
  end else begin:g_convert
    axi_adapter #(.ADDR_WIDTH(ADDR_W),.S_DATA_WIDTH(S_DATA_W),.M_DATA_WIDTH(M_DATA_W),
      .ID_WIDTH(ID_W),.FORWARD_ID(1),.CONVERT_BURST(1),.CONVERT_NARROW_BURST(0)) u_adapter(
      .clk(clk_i),.rst(!reset_n),
      .s_axi_awid(s_axi_awid_i),
      .s_axi_awaddr(s_axi_awaddr_i),
      .s_axi_awlen(s_axi_awlen_i),
      .s_axi_awsize(s_axi_awsize_i),
      .s_axi_awburst(s_axi_awburst_i),
      .s_axi_awlock(s_axi_awlock_i),
      .s_axi_awcache(s_axi_awcache_i),
      .s_axi_awprot(s_axi_awprot_i),
      .s_axi_awqos(s_axi_awqos_i),
      .s_axi_awvalid(s_axi_awvalid_i),
      .s_axi_awready(s_axi_awready_o),
      .s_axi_wdata(s_axi_wdata_i),
      .s_axi_wstrb(s_axi_wstrb_i),
      .s_axi_wlast(s_axi_wlast_i),
      .s_axi_wvalid(s_axi_wvalid_i),
      .s_axi_wready(s_axi_wready_o),
      .s_axi_bid(s_axi_bid_o),
      .s_axi_bresp(s_axi_bresp_o),
      .s_axi_bvalid(s_axi_bvalid_o),
      .s_axi_bready(s_axi_bready_i),
      .s_axi_arid(s_axi_arid_i),
      .s_axi_araddr(s_axi_araddr_i),
      .s_axi_arlen(s_axi_arlen_i),
      .s_axi_arsize(s_axi_arsize_i),
      .s_axi_arburst(s_axi_arburst_i),
      .s_axi_arlock(s_axi_arlock_i),
      .s_axi_arcache(s_axi_arcache_i),
      .s_axi_arprot(s_axi_arprot_i),
      .s_axi_arqos(s_axi_arqos_i),
      .s_axi_arvalid(s_axi_arvalid_i),
      .s_axi_arready(s_axi_arready_o),
      .s_axi_rid(s_axi_rid_o),
      .s_axi_rdata(s_axi_rdata_o),
      .s_axi_rresp(s_axi_rresp_o),
      .s_axi_rlast(s_axi_rlast_o),
      .s_axi_rvalid(s_axi_rvalid_o),
      .s_axi_rready(s_axi_rready_i),
      .m_axi_awid(m_axi_awid_o),
      .m_axi_awaddr(m_axi_awaddr_o),
      .m_axi_awlen(m_axi_awlen_o),
      .m_axi_awsize(m_axi_awsize_o),
      .m_axi_awburst(m_axi_awburst_o),
      .m_axi_awlock(m_axi_awlock_o),
      .m_axi_awcache(m_axi_awcache_o),
      .m_axi_awprot(m_axi_awprot_o),
      .m_axi_awqos(m_axi_awqos_o),
      .m_axi_awvalid(m_axi_awvalid_o),
      .m_axi_awready(m_axi_awready_i),
      .m_axi_wdata(m_axi_wdata_o),
      .m_axi_wstrb(m_axi_wstrb_o),
      .m_axi_wlast(m_axi_wlast_o),
      .m_axi_wvalid(m_axi_wvalid_o),
      .m_axi_wready(m_axi_wready_i),
      .m_axi_bid(m_axi_bid_i),
      .m_axi_bresp(m_axi_bresp_i),
      .m_axi_bvalid(m_axi_bvalid_i),
      .m_axi_bready(m_axi_bready_o),
      .m_axi_arid(m_axi_arid_o),
      .m_axi_araddr(m_axi_araddr_o),
      .m_axi_arlen(m_axi_arlen_o),
      .m_axi_arsize(m_axi_arsize_o),
      .m_axi_arburst(m_axi_arburst_o),
      .m_axi_arlock(m_axi_arlock_o),
      .m_axi_arcache(m_axi_arcache_o),
      .m_axi_arprot(m_axi_arprot_o),
      .m_axi_arqos(m_axi_arqos_o),
      .m_axi_arvalid(m_axi_arvalid_o),
      .m_axi_arready(m_axi_arready_i),
      .m_axi_rid(m_axi_rid_i),
      .m_axi_rdata(m_axi_rdata_i),
      .m_axi_rresp(m_axi_rresp_i),
      .m_axi_rlast(m_axi_rlast_i),
      .m_axi_rvalid(m_axi_rvalid_i),
      .m_axi_rready(m_axi_rready_o),
      .s_axi_awregion('0),
      .s_axi_awuser('0),
      .s_axi_wuser('0),
      .s_axi_buser(),
      .s_axi_arregion('0),
      .s_axi_aruser('0),
      .s_axi_ruser(),
      .m_axi_awregion(),
      .m_axi_awuser(),
      .m_axi_wuser(),
      .m_axi_buser('0),
      .m_axi_arregion(),
      .m_axi_aruser(),
      .m_axi_ruser('0));
  end
  initial begin
    if(!(S_DATA_W==64 || S_DATA_W==128 || S_DATA_W==256) ||
       !(M_DATA_W==64 || M_DATA_W==128 || M_DATA_W==256))
      $fatal(1,"AXI data width must be 64, 128 or 256");
  end
endmodule
