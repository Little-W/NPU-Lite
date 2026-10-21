// 两主端原生 AXI4 仲裁。读写独立，返回 ID 的最高位表示主端来源。
// W 按已经接收的 AW 顺序服务；所有源的原始 ID 均保留，不依靠当前地址猜响应归属。
module npu_axi_pair_arbiter #(
  parameter int unsigned DATA_W=256,ADDR_W=40,S_ID_W=7,
  parameter int unsigned WRITE_CONTEXTS=8
)(
  input logic clk_i,reset_n,
  input logic [2*(S_ID_W)-1:0] s_axi_awid_i,
  input logic [2*(ADDR_W)-1:0] s_axi_awaddr_i,
  input logic [2*(8)-1:0] s_axi_awlen_i,
  input logic [2*(3)-1:0] s_axi_awsize_i,
  input logic [2*(2)-1:0] s_axi_awburst_i,
  input logic [2*(1)-1:0] s_axi_awlock_i,
  input logic [2*(4)-1:0] s_axi_awcache_i,
  input logic [2*(3)-1:0] s_axi_awprot_i,
  input logic [2*(4)-1:0] s_axi_awqos_i,
  input logic [2*(1)-1:0] s_axi_awvalid_i,
  output logic [2*(1)-1:0] s_axi_awready_o,
  input logic [2*(DATA_W)-1:0] s_axi_wdata_i,
  input logic [2*(DATA_W/8)-1:0] s_axi_wstrb_i,
  input logic [2*(1)-1:0] s_axi_wlast_i,
  input logic [2*(1)-1:0] s_axi_wvalid_i,
  output logic [2*(1)-1:0] s_axi_wready_o,
  output logic [2*(S_ID_W)-1:0] s_axi_bid_o,
  output logic [2*(2)-1:0] s_axi_bresp_o,
  output logic [2*(1)-1:0] s_axi_bvalid_o,
  input logic [2*(1)-1:0] s_axi_bready_i,
  input logic [2*(S_ID_W)-1:0] s_axi_arid_i,
  input logic [2*(ADDR_W)-1:0] s_axi_araddr_i,
  input logic [2*(8)-1:0] s_axi_arlen_i,
  input logic [2*(3)-1:0] s_axi_arsize_i,
  input logic [2*(2)-1:0] s_axi_arburst_i,
  input logic [2*(1)-1:0] s_axi_arlock_i,
  input logic [2*(4)-1:0] s_axi_arcache_i,
  input logic [2*(3)-1:0] s_axi_arprot_i,
  input logic [2*(4)-1:0] s_axi_arqos_i,
  input logic [2*(1)-1:0] s_axi_arvalid_i,
  output logic [2*(1)-1:0] s_axi_arready_o,
  output logic [2*(S_ID_W)-1:0] s_axi_rid_o,
  output logic [2*(DATA_W)-1:0] s_axi_rdata_o,
  output logic [2*(2)-1:0] s_axi_rresp_o,
  output logic [2*(1)-1:0] s_axi_rlast_o,
  output logic [2*(1)-1:0] s_axi_rvalid_o,
  input logic [2*(1)-1:0] s_axi_rready_i,
  output logic [S_ID_W+1-1:0] m_axi_awid_o,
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
  output logic [DATA_W-1:0] m_axi_wdata_o,
  output logic [DATA_W/8-1:0] m_axi_wstrb_o,
  output logic m_axi_wlast_o,
  output logic m_axi_wvalid_o,
  input logic m_axi_wready_i,
  input logic [S_ID_W+1-1:0] m_axi_bid_i,
  input logic [2-1:0] m_axi_bresp_i,
  input logic m_axi_bvalid_i,
  output logic m_axi_bready_o,
  output logic [S_ID_W+1-1:0] m_axi_arid_o,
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
  input logic [S_ID_W+1-1:0] m_axi_rid_i,
  input logic [DATA_W-1:0] m_axi_rdata_i,
  input logic [2-1:0] m_axi_rresp_i,
  input logic m_axi_rlast_i,
  input logic m_axi_rvalid_i,
  output logic m_axi_rready_o);
  logic aw_last_q,ar_last_q,aw_lock_q,ar_lock_q;
  logic aw_locked_owner_q,ar_locked_owner_q;
  logic aw_owner,ar_owner,write_owner,write_owner_valid,write_credit;
  wire aw_fire=m_axi_awvalid_o && m_axi_awready_i;
  wire ar_fire=m_axi_arvalid_o && m_axi_arready_i;
  wire w_finish=m_axi_wvalid_o && m_axi_wready_i && m_axi_wlast_o;
  assign aw_owner=aw_lock_q ? aw_locked_owner_q :
    (s_axi_awvalid_i[!aw_last_q] ? !aw_last_q : aw_last_q);
  assign ar_owner=ar_lock_q ? ar_locked_owner_q :
    (s_axi_arvalid_i[!ar_last_q] ? !ar_last_q : ar_last_q);
  assign m_axi_awvalid_o=write_credit && s_axi_awvalid_i[aw_owner];
  assign m_axi_arvalid_o=s_axi_arvalid_i[ar_owner];
  always_comb begin
    s_axi_awready_o='0;s_axi_arready_o='0;
    s_axi_awready_o[aw_owner]=write_credit && m_axi_awready_i;
    s_axi_arready_o[ar_owner]=m_axi_arready_i;
  end
  assign m_axi_awid_o={aw_owner,s_axi_awid_i[aw_owner*S_ID_W+:S_ID_W]};
  assign m_axi_awaddr_o=s_axi_awaddr_i[aw_owner*(ADDR_W)+:(ADDR_W)];
  assign m_axi_awlen_o=s_axi_awlen_i[aw_owner*(8)+:(8)];
  assign m_axi_awsize_o=s_axi_awsize_i[aw_owner*(3)+:(3)];
  assign m_axi_awburst_o=s_axi_awburst_i[aw_owner*(2)+:(2)];
  assign m_axi_awlock_o=s_axi_awlock_i[aw_owner*(1)+:(1)];
  assign m_axi_awcache_o=s_axi_awcache_i[aw_owner*(4)+:(4)];
  assign m_axi_awprot_o=s_axi_awprot_i[aw_owner*(3)+:(3)];
  assign m_axi_awqos_o=s_axi_awqos_i[aw_owner*(4)+:(4)];
  assign m_axi_arid_o={ar_owner,s_axi_arid_i[ar_owner*S_ID_W+:S_ID_W]};
  assign m_axi_araddr_o=s_axi_araddr_i[ar_owner*(ADDR_W)+:(ADDR_W)];
  assign m_axi_arlen_o=s_axi_arlen_i[ar_owner*(8)+:(8)];
  assign m_axi_arsize_o=s_axi_arsize_i[ar_owner*(3)+:(3)];
  assign m_axi_arburst_o=s_axi_arburst_i[ar_owner*(2)+:(2)];
  assign m_axi_arlock_o=s_axi_arlock_i[ar_owner*(1)+:(1)];
  assign m_axi_arcache_o=s_axi_arcache_i[ar_owner*(4)+:(4)];
  assign m_axi_arprot_o=s_axi_arprot_i[ar_owner*(3)+:(3)];
  assign m_axi_arqos_o=s_axi_arqos_i[ar_owner*(4)+:(4)];
  npu_sync_fifo #(.WIDTH(1),.DEPTH(WRITE_CONTEXTS),.CUT_READY(1),.REGISTER_STORAGE(1)) u_write_owners(
    .clk_i,.reset_n,.clear_i(1'b0),.s_valid_i(aw_fire),.s_ready_o(write_credit),.s_data_i(aw_owner),
    .m_valid_o(write_owner_valid),.m_ready_i(w_finish),.m_data_o(write_owner),.empty_after_o());
  assign m_axi_wdata_o=s_axi_wdata_i[write_owner*DATA_W+:DATA_W];
  assign m_axi_wstrb_o=s_axi_wstrb_i[write_owner*(DATA_W/8)+:DATA_W/8];
  assign m_axi_wlast_o=s_axi_wlast_i[write_owner];
  assign m_axi_wvalid_o=write_owner_valid && s_axi_wvalid_i[write_owner];
  always_comb begin
    s_axi_wready_o='0;
    s_axi_wready_o[write_owner]=write_owner_valid && m_axi_wready_i;
    s_axi_bvalid_o='0;s_axi_rvalid_o='0;
    s_axi_bvalid_o[m_axi_bid_i[S_ID_W]]=m_axi_bvalid_i;
    s_axi_rvalid_o[m_axi_rid_i[S_ID_W]]=m_axi_rvalid_i;
  end
  assign m_axi_bready_o=s_axi_bready_i[m_axi_bid_i[S_ID_W]];
  assign m_axi_rready_o=s_axi_rready_i[m_axi_rid_i[S_ID_W]];
  assign s_axi_bid_o={2{m_axi_bid_i[S_ID_W-1:0]}};
  assign s_axi_rid_o={2{m_axi_rid_i[S_ID_W-1:0]}};
  assign s_axi_bresp_o={2{m_axi_bresp_i}};
  assign s_axi_rresp_o={2{m_axi_rresp_i}};
  assign s_axi_rdata_o={2{m_axi_rdata_i}};
  assign s_axi_rlast_o={2{m_axi_rlast_i}};
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin
      aw_last_q<=1;ar_last_q<=1;aw_lock_q<=0;ar_lock_q<=0;
      aw_locked_owner_q<=0;ar_locked_owner_q<=0;
    end else begin
      if(aw_fire)begin aw_last_q<=aw_owner;aw_lock_q<=0;end
      else if(m_axi_awvalid_o)begin aw_lock_q<=1;aw_locked_owner_q<=aw_owner;end
      if(ar_fire)begin ar_last_q<=ar_owner;ar_lock_q<=0;end
      else if(m_axi_arvalid_o)begin ar_lock_q<=1;ar_locked_owner_q<=ar_owner;end
    end
  end
  initial begin
    if(!(DATA_W==64 || DATA_W==128 || DATA_W==256) || S_ID_W<1 || WRITE_CONTEXTS<2)
      $fatal(1,"invalid native AXI arbiter configuration");
  end
endmodule
