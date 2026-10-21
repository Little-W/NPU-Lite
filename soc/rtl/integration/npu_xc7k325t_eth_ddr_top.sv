`timescale 1ns/1ps

// Board shell for the xc7k325tffg900-2 Ethernet/DDR3 example.
//
// Vivado supplies npu_tri_mode_ethernet_mac, npu_eth_rx_axis_width,
// npu_eth_rx_async_fifo, npu_clk_wiz_125, npu_ddr_axi_clock_conv and
// npu_mig_7series_0.  Keeping those generated IP names in this shell makes the
// board-specific source independent of the default simulation/synthesis
// filelists.  The SoC domain is 125 MHz; MIG's native UI remains in its own
// 200 MHz domain and is crossed by the AXI clock-converter IP.
module npu_xc7k325t_eth_ddr_top (
  input  logic       sys_clk_p,
  input  logic       sys_clk_n,
  input  logic       sys_rst_n,
  input  logic       e_rxc,
  input  logic       e_rxdv,
  input  logic       e_rxer,
  input  logic [7:0] e_rxd,
  input  logic       e_txc,
  output logic       e_gtxc,
  output logic       e_txen,
  output logic       e_txer,
  output logic [7:0] e_txd,
  output logic       e_reset,
  inout  wire [63:0] ddr3_dq,
  inout  wire [7:0]  ddr3_dqs_n,
  inout  wire [7:0]  ddr3_dqs_p,
  output wire [14:0] ddr3_addr,
  output wire [2:0]  ddr3_ba,
  output wire        ddr3_ras_n,
  output wire        ddr3_cas_n,
  output wire        ddr3_we_n,
  output wire        ddr3_reset_n,
  output wire [0:0]  ddr3_ck_p,
  output wire [0:0]  ddr3_ck_n,
  output wire [0:0]  ddr3_cke,
  output wire [0:0]  ddr3_cs_n,
  output wire [7:0]  ddr3_dm,
  output wire [0:0]  ddr3_odt
  // UART and calibration status stay internal to this board shell.  The
  // example pin file does not assign package pins for either signal, so they
  // are deliberately not exposed as unconstrained top-level I/O.
);

  wire ui_clk;
  wire ui_clk_sync_rst;
  wire init_calib_complete;
  wire app_rdy;
  wire app_wdf_rdy;
  wire [511:0] app_rd_data;
  wire app_rd_data_valid;
  wire app_rd_data_end;
  wire [28:0] app_addr;
  wire [2:0] app_cmd;
  wire app_en;
  wire [511:0] app_wdf_data;
  wire app_wdf_end;
  wire [63:0] app_wdf_mask;
  wire app_wdf_wren;

  // The MIG input sys_rst is active-low on the 7-series generated wrapper.
  npu_mig_7series_0 u_mig (
    .ddr3_dq(ddr3_dq), .ddr3_dqs_n(ddr3_dqs_n), .ddr3_dqs_p(ddr3_dqs_p),
    .ddr3_addr(ddr3_addr), .ddr3_ba(ddr3_ba), .ddr3_ras_n(ddr3_ras_n),
    .ddr3_cas_n(ddr3_cas_n), .ddr3_we_n(ddr3_we_n),
    .ddr3_reset_n(ddr3_reset_n), .ddr3_ck_p(ddr3_ck_p),
    .ddr3_ck_n(ddr3_ck_n), .ddr3_cke(ddr3_cke), .ddr3_cs_n(ddr3_cs_n),
    .ddr3_dm(ddr3_dm), .ddr3_odt(ddr3_odt),
    .sys_clk_p(sys_clk_p), .sys_clk_n(sys_clk_n), .sys_rst(sys_rst_n),
    .app_addr(app_addr), .app_cmd(app_cmd), .app_en(app_en),
    .app_wdf_data(app_wdf_data), .app_wdf_end(app_wdf_end),
    .app_wdf_mask(app_wdf_mask), .app_wdf_wren(app_wdf_wren),
    .app_rd_data(app_rd_data), .app_rd_data_end(app_rd_data_end),
    .app_rd_data_valid(app_rd_data_valid), .app_rdy(app_rdy),
    .app_wdf_rdy(app_wdf_rdy), .app_sr_req(1'b0), .app_ref_req(1'b0),
    .app_zq_req(1'b0), .app_sr_active(), .app_ref_ack(), .app_zq_ack(),
    .ui_clk(ui_clk), .ui_clk_sync_rst(ui_clk_sync_rst),
    .init_calib_complete(init_calib_complete), .device_temp()
  );

  // MIG owns the 200 MHz DDR user clock.  The board-level Clock Wizard IP
  // converts it to the 125 MHz SoC/GMII clock.  AXI traffic crosses back to
  // ui_clk through the generated AXI clock-converter IP below.
  wire soc_clk_125;
  wire soc_clk_locked;
  wire mig_reset_n = !ui_clk_sync_rst && init_calib_complete && sys_rst_n;
  wire soc_reset_n = mig_reset_n && soc_clk_locked;
  npu_clk_wiz_125 u_soc_clk_wiz (
    .clk_in1(ui_clk), .reset(!mig_reset_n), .clk_out1(soc_clk_125),
    .locked(soc_clk_locked)
  );
  wire eth_reset_n = soc_reset_n;

  wire [7:0] mac_rx_data;
  wire mac_rx_valid;
  wire mac_rx_last;
  wire mac_rx_user;
  wire mac_rx_aclk;
  wire mac_rx_reset;
  wire [7:0] mac_tx_data;
  wire mac_tx_valid;
  wire mac_tx_last;
  wire mac_tx_user;
  wire mac_tx_ready;
  wire mac_tx_aclk;
  wire mac_tx_reset;
  wire [7:0] mac_gmii_txd;
  wire mac_gmii_tx_en;
  wire mac_gmii_tx_er;
  wire mac_gmii_tx_clk;

  npu_tri_mode_ethernet_mac u_eth_mac (
    .gtx_clk(soc_clk_125), .glbl_rstn(eth_reset_n),
    .rx_axi_rstn(eth_reset_n), .tx_axi_rstn(eth_reset_n),
    .rx_enable(), .rx_statistics_vector(), .rx_statistics_valid(),
    .rx_mac_aclk(mac_rx_aclk), .rx_reset(mac_rx_reset),
    .rx_axis_mac_tdata(mac_rx_data), .rx_axis_mac_tvalid(mac_rx_valid),
    .rx_axis_mac_tlast(mac_rx_last), .rx_axis_mac_tuser(mac_rx_user),
    .tx_enable(), .tx_ifg_delay(8'd0), .tx_statistics_vector(),
    .tx_statistics_valid(), .tx_mac_aclk(mac_tx_aclk), .tx_reset(mac_tx_reset),
    .tx_axis_mac_tdata(mac_tx_data), .tx_axis_mac_tvalid(mac_tx_valid),
    .tx_axis_mac_tlast(mac_tx_last), .tx_axis_mac_tuser(mac_tx_user),
    .tx_axis_mac_tready(mac_tx_ready), .pause_req(1'b0), .pause_val(16'd0),
    .speedis100(), .speedis10100(), .gmii_txd(mac_gmii_txd),
    .gmii_tx_en(mac_gmii_tx_en), .gmii_tx_er(mac_gmii_tx_er),
    .gmii_tx_clk(mac_gmii_tx_clk), .gmii_rxd(e_rxd), .gmii_rx_dv(e_rxdv),
    .gmii_rx_er(e_rxer), .gmii_rx_clk(e_rxc), .mii_tx_clk(e_txc),
    .rx_configuration_vector(80'd0), .tx_configuration_vector(80'd0)
  );

  assign e_gtxc = mac_gmii_tx_clk;
  assign e_txd = mac_gmii_txd;
  assign e_txen = mac_gmii_tx_en;
  assign e_txer = mac_gmii_tx_er;
  assign e_reset = !eth_reset_n;

  wire [7:0] udp_payload_data;
  wire udp_payload_valid;
  wire udp_payload_last;
  wire udp_payload_ready;
  wire udp_protocol_error;
  npu_eth_udp_axis_parser #(.UDP_PORT(16'd8080)) u_udp_parser (
    .clk_i(mac_rx_aclk), .reset_n(eth_reset_n && !mac_rx_reset),
    .s_axis_tdata_i(mac_rx_data), .s_axis_tvalid_i(mac_rx_valid),
    .s_axis_tlast_i(mac_rx_last), .s_axis_tuser_i(mac_rx_user),
    .s_axis_tready_o(), .m_axis_tdata_o(udp_payload_data),
    .m_axis_tvalid_o(udp_payload_valid), .m_axis_tlast_o(udp_payload_last),
    .m_axis_tready_i(udp_payload_ready), .protocol_error_o(udp_protocol_error)
  );

  wire [63:0] width_data;
  wire [7:0] width_keep;
  wire width_last;
  wire width_valid;
  wire width_ready;
  npu_eth_rx_axis_width u_eth_width (
    .aclk(mac_rx_aclk), .aresetn(eth_reset_n && !mac_rx_reset),
    .s_axis_tvalid(udp_payload_valid), .s_axis_tready(udp_payload_ready),
    .s_axis_tdata(udp_payload_data), .s_axis_tkeep(1'b1),
    .s_axis_tlast(udp_payload_last), .m_axis_tvalid(width_valid),
    .m_axis_tready(width_ready), .m_axis_tdata(width_data),
    .m_axis_tkeep(width_keep), .m_axis_tlast(width_last)
  );

  wire [63:0] soc_axis_data;
  wire [7:0] soc_axis_keep;
  wire soc_axis_last;
  wire soc_axis_valid;
  wire soc_axis_ready;
  npu_eth_rx_async_fifo u_eth_fifo (
    .s_axis_aresetn(eth_reset_n && !mac_rx_reset),
    .s_axis_aclk(mac_rx_aclk), .s_axis_tvalid(width_valid),
    .s_axis_tready(width_ready), .s_axis_tdata(width_data),
    .s_axis_tkeep(width_keep), .s_axis_tlast(width_last),
    .m_axis_aclk(soc_clk_125), .m_axis_tvalid(soc_axis_valid),
    .m_axis_tready(soc_axis_ready), .m_axis_tdata(soc_axis_data),
    .m_axis_tkeep(soc_axis_keep), .m_axis_tlast(soc_axis_last)
  );

  wire [8:0] ddr_awid, ddr_bid, ddr_arid, ddr_rid;
  wire [63:0] ddr_awaddr, ddr_wdata, ddr_araddr, ddr_rdata;
  wire [7:0] ddr_awlen, ddr_wstrb, ddr_arlen;
  wire [2:0] ddr_awsize, ddr_arsize;
  wire [1:0] ddr_awburst, ddr_arburst, ddr_bresp, ddr_rresp;
  wire ddr_awlock, ddr_awvalid, ddr_awready, ddr_wlast, ddr_wvalid,
       ddr_wready, ddr_bvalid, ddr_bready, ddr_arlock, ddr_arvalid,
       ddr_arready, ddr_rlast, ddr_rvalid, ddr_rready;
  wire [3:0] ddr_awcache, ddr_awqos, ddr_arcache, ddr_arqos;
  wire [2:0] ddr_awprot, ddr_arprot;

  // AXI clock-converter master side (125 MHz SoC -> 200 MHz MIG UI).
  wire [8:0] mig_awid, mig_bid, mig_arid, mig_rid;
  wire [63:0] mig_awaddr, mig_wdata, mig_araddr, mig_rdata;
  wire [7:0] mig_awlen, mig_wstrb, mig_arlen;
  wire [2:0] mig_awsize, mig_arsize;
  wire [1:0] mig_awburst, mig_arburst, mig_bresp, mig_rresp;
  wire mig_awlock, mig_awvalid, mig_awready, mig_wlast, mig_wvalid,
       mig_wready, mig_bvalid, mig_bready, mig_arlock, mig_arvalid,
       mig_arready, mig_rlast, mig_rvalid, mig_rready;
  wire [3:0] mig_awcache, mig_awqos, mig_arcache, mig_arqos;
  wire [2:0] mig_awprot, mig_arprot;

  npu_ddr_axi_clock_conv u_ddr_axi_clock_conv (
    .s_axi_aclk(soc_clk_125), .s_axi_aresetn(soc_reset_n),
    .s_axi_awid(ddr_awid), .s_axi_awaddr(ddr_awaddr),
    .s_axi_awlen(ddr_awlen), .s_axi_awsize(ddr_awsize),
    .s_axi_awburst(ddr_awburst), .s_axi_awlock(ddr_awlock),
    .s_axi_awcache(ddr_awcache), .s_axi_awprot(ddr_awprot),
    .s_axi_awregion(4'b0), .s_axi_awqos(ddr_awqos),
    .s_axi_awvalid(ddr_awvalid), .s_axi_awready(ddr_awready),
    .s_axi_wdata(ddr_wdata), .s_axi_wstrb(ddr_wstrb),
    .s_axi_wlast(ddr_wlast), .s_axi_wvalid(ddr_wvalid),
    .s_axi_wready(ddr_wready), .s_axi_bid(ddr_bid),
    .s_axi_bresp(ddr_bresp), .s_axi_bvalid(ddr_bvalid),
    .s_axi_bready(ddr_bready), .s_axi_arid(ddr_arid),
    .s_axi_araddr(ddr_araddr), .s_axi_arlen(ddr_arlen),
    .s_axi_arsize(ddr_arsize), .s_axi_arburst(ddr_arburst),
    .s_axi_arlock(ddr_arlock), .s_axi_arcache(ddr_arcache),
    .s_axi_arprot(ddr_arprot), .s_axi_arregion(4'b0),
    .s_axi_arqos(ddr_arqos), .s_axi_arvalid(ddr_arvalid),
    .s_axi_arready(ddr_arready), .s_axi_rid(ddr_rid),
    .s_axi_rdata(ddr_rdata), .s_axi_rresp(ddr_rresp),
    .s_axi_rlast(ddr_rlast), .s_axi_rvalid(ddr_rvalid),
    .s_axi_rready(ddr_rready),
    .m_axi_aclk(ui_clk), .m_axi_aresetn(mig_reset_n),
    .m_axi_awid(mig_awid), .m_axi_awaddr(mig_awaddr),
    .m_axi_awlen(mig_awlen), .m_axi_awsize(mig_awsize),
    .m_axi_awburst(mig_awburst), .m_axi_awlock(mig_awlock),
    .m_axi_awcache(mig_awcache), .m_axi_awprot(mig_awprot),
    .m_axi_awregion(), .m_axi_awqos(mig_awqos),
    .m_axi_awvalid(mig_awvalid), .m_axi_awready(mig_awready),
    .m_axi_wdata(mig_wdata), .m_axi_wstrb(mig_wstrb),
    .m_axi_wlast(mig_wlast), .m_axi_wvalid(mig_wvalid),
    .m_axi_wready(mig_wready), .m_axi_bid(mig_bid),
    .m_axi_bresp(mig_bresp), .m_axi_bvalid(mig_bvalid),
    .m_axi_bready(mig_bready), .m_axi_arid(mig_arid),
    .m_axi_araddr(mig_araddr), .m_axi_arlen(mig_arlen),
    .m_axi_arsize(mig_arsize), .m_axi_arburst(mig_arburst),
    .m_axi_arlock(mig_arlock), .m_axi_arcache(mig_arcache),
    .m_axi_arprot(mig_arprot), .m_axi_arregion(),
    .m_axi_arqos(mig_arqos), .m_axi_arvalid(mig_arvalid),
    .m_axi_arready(mig_arready), .m_axi_rid(mig_rid),
    .m_axi_rdata(mig_rdata), .m_axi_rresp(mig_rresp),
    .m_axi_rlast(mig_rlast), .m_axi_rvalid(mig_rvalid),
    .m_axi_rready(mig_rready)
  );

  npu_rv64_soc_top #(
    .NPU_AXI_DATA_WIDTH(64),.SYSTEM_AXI_DATA_WIDTH(64),
    .ENABLE_EXTERNAL_DDR(1'b1),
    .ENABLE_DDR_SIM(1'b0),
    // The NPU AXI master is 40 address bits wide.  Keep the board DDR window
    // below bit 40 while leaving the low MMIO/TCM map untouched.
    .DDR_BASE_ADDR(64'h0000_0080_0000_0000),
    .DDR_SIZE_BYTES(64'd512 * 1024 * 1024),
    .NPU_L1_BYTES(1024 * 1024)
  ) u_soc (
    .clk_i(soc_clk_125), .reset_n_i(soc_reset_n), .low_speed_clk_i(soc_clk_125),
    .uart0_rxd_i(1'b1), .uart0_txd_o(),
    .eth_rx_axis_tdata_i(soc_axis_data), .eth_rx_axis_tkeep_i(soc_axis_keep),
    .eth_rx_axis_tlast_i(soc_axis_last), .eth_rx_axis_tvalid_i(soc_axis_valid),
    .eth_rx_axis_tready_o(soc_axis_ready),
    .ddr_axi_awid_o(ddr_awid), .ddr_axi_awaddr_o(ddr_awaddr),
    .ddr_axi_awlen_o(ddr_awlen), .ddr_axi_awsize_o(ddr_awsize),
    .ddr_axi_awburst_o(ddr_awburst), .ddr_axi_awlock_o(ddr_awlock),
    .ddr_axi_awcache_o(ddr_awcache), .ddr_axi_awprot_o(ddr_awprot),
    .ddr_axi_awqos_o(ddr_awqos), .ddr_axi_awvalid_o(ddr_awvalid),
    .ddr_axi_awready_i(ddr_awready), .ddr_axi_wdata_o(ddr_wdata),
    .ddr_axi_wstrb_o(ddr_wstrb), .ddr_axi_wlast_o(ddr_wlast),
    .ddr_axi_wvalid_o(ddr_wvalid), .ddr_axi_wready_i(ddr_wready),
    .ddr_axi_bid_i(ddr_bid), .ddr_axi_bresp_i(ddr_bresp),
    .ddr_axi_bvalid_i(ddr_bvalid), .ddr_axi_bready_o(ddr_bready),
    .ddr_axi_arid_o(ddr_arid), .ddr_axi_araddr_o(ddr_araddr),
    .ddr_axi_arlen_o(ddr_arlen), .ddr_axi_arsize_o(ddr_arsize),
    .ddr_axi_arburst_o(ddr_arburst), .ddr_axi_arlock_o(ddr_arlock),
    .ddr_axi_arcache_o(ddr_arcache), .ddr_axi_arprot_o(ddr_arprot),
    .ddr_axi_arqos_o(ddr_arqos), .ddr_axi_arvalid_o(ddr_arvalid),
    .ddr_axi_arready_i(ddr_arready), .ddr_axi_rid_i(ddr_rid),
    .ddr_axi_rdata_i(ddr_rdata), .ddr_axi_rresp_i(ddr_rresp),
    .ddr_axi_rlast_i(ddr_rlast), .ddr_axi_rvalid_i(ddr_rvalid),
    .ddr_axi_rready_o(ddr_rready), .npu_accept_new_cmd_o(),
    .npu_core_idle_o(), .npu_wdt_reset_req_o(), .npu_irq_o()
  );

  npu_mig_axi64_bridge #(
    .AXI_ID_WIDTH(9), .DDR_BASE_ADDR(64'h0000_0080_0000_0000)
  ) u_axi_to_mig (
    .clk_i(ui_clk), .reset_n(mig_reset_n),
    .s_axi_awid_i(mig_awid), .s_axi_awaddr_i(mig_awaddr),
    .s_axi_awlen_i(mig_awlen), .s_axi_awsize_i(mig_awsize),
    .s_axi_awburst_i(mig_awburst), .s_axi_awvalid_i(mig_awvalid),
    .s_axi_awready_o(mig_awready), .s_axi_wdata_i(mig_wdata),
    .s_axi_wstrb_i(mig_wstrb), .s_axi_wlast_i(mig_wlast),
    .s_axi_wvalid_i(mig_wvalid), .s_axi_wready_o(mig_wready),
    .s_axi_bid_o(mig_bid), .s_axi_bresp_o(mig_bresp),
    .s_axi_bvalid_o(mig_bvalid), .s_axi_bready_i(mig_bready),
    .s_axi_arid_i(mig_arid), .s_axi_araddr_i(mig_araddr),
    .s_axi_arlen_i(mig_arlen), .s_axi_arsize_i(mig_arsize),
    .s_axi_arburst_i(mig_arburst), .s_axi_arvalid_i(mig_arvalid),
    .s_axi_arready_o(mig_arready), .s_axi_rid_o(mig_rid),
    .s_axi_rdata_o(mig_rdata), .s_axi_rresp_o(mig_rresp),
    .s_axi_rlast_o(mig_rlast), .s_axi_rvalid_o(mig_rvalid),
    .s_axi_rready_i(mig_rready), .app_addr_o(app_addr),
    .app_cmd_o(app_cmd), .app_en_o(app_en), .app_rdy_i(app_rdy),
    .app_wdf_data_o(app_wdf_data), .app_wdf_end_o(app_wdf_end),
    .app_wdf_mask_o(app_wdf_mask), .app_wdf_wren_o(app_wdf_wren),
    .app_wdf_rdy_i(app_wdf_rdy), .app_rd_data_i(app_rd_data),
    .app_rd_data_valid_i(app_rd_data_valid), .app_rd_data_end_i(app_rd_data_end)
  );

endmodule
