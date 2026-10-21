// 单主端的地址区域分流：0 为片上/兼容目标，1 为 DDR。
// 同一方向的在途事务保持在同一目标；读写方向可以选择不同目标。
module npu_axi_region_router #(
  parameter int unsigned DATA_W=256,ADDR_W=64,ID_W=8,MAX_OUTSTANDING=16,
  parameter logic [ADDR_W-1:0] DDR_BASE=64'h0000001000000000,
  parameter logic [63:0] DDR_BYTES=64'd16*1024*1024*1024,
  localparam int COUNT_W=$clog2(MAX_OUTSTANDING+1)
)(input logic clk_i,reset_n,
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
  input logic [DATA_W-1:0] s_axi_wdata_i,
  input logic [DATA_W/8-1:0] s_axi_wstrb_i,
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
  output logic [DATA_W-1:0] s_axi_rdata_o,
  output logic [2-1:0] s_axi_rresp_o,
  output logic s_axi_rlast_o,
  output logic s_axi_rvalid_o,
  input logic s_axi_rready_i,
  output logic [2*(ID_W)-1:0] m_axi_awid_o,
  output logic [2*(ADDR_W)-1:0] m_axi_awaddr_o,
  output logic [2*(8)-1:0] m_axi_awlen_o,
  output logic [2*(3)-1:0] m_axi_awsize_o,
  output logic [2*(2)-1:0] m_axi_awburst_o,
  output logic [2*(1)-1:0] m_axi_awlock_o,
  output logic [2*(4)-1:0] m_axi_awcache_o,
  output logic [2*(3)-1:0] m_axi_awprot_o,
  output logic [2*(4)-1:0] m_axi_awqos_o,
  output logic [2*(1)-1:0] m_axi_awvalid_o,
  input logic [2*(1)-1:0] m_axi_awready_i,
  output logic [2*(DATA_W)-1:0] m_axi_wdata_o,
  output logic [2*(DATA_W/8)-1:0] m_axi_wstrb_o,
  output logic [2*(1)-1:0] m_axi_wlast_o,
  output logic [2*(1)-1:0] m_axi_wvalid_o,
  input logic [2*(1)-1:0] m_axi_wready_i,
  input logic [2*(ID_W)-1:0] m_axi_bid_i,
  input logic [2*(2)-1:0] m_axi_bresp_i,
  input logic [2*(1)-1:0] m_axi_bvalid_i,
  output logic [2*(1)-1:0] m_axi_bready_o,
  output logic [2*(ID_W)-1:0] m_axi_arid_o,
  output logic [2*(ADDR_W)-1:0] m_axi_araddr_o,
  output logic [2*(8)-1:0] m_axi_arlen_o,
  output logic [2*(3)-1:0] m_axi_arsize_o,
  output logic [2*(2)-1:0] m_axi_arburst_o,
  output logic [2*(1)-1:0] m_axi_arlock_o,
  output logic [2*(4)-1:0] m_axi_arcache_o,
  output logic [2*(3)-1:0] m_axi_arprot_o,
  output logic [2*(4)-1:0] m_axi_arqos_o,
  output logic [2*(1)-1:0] m_axi_arvalid_o,
  input logic [2*(1)-1:0] m_axi_arready_i,
  input logic [2*(ID_W)-1:0] m_axi_rid_i,
  input logic [2*(DATA_W)-1:0] m_axi_rdata_i,
  input logic [2*(2)-1:0] m_axi_rresp_i,
  input logic [2*(1)-1:0] m_axi_rlast_i,
  input logic [2*(1)-1:0] m_axi_rvalid_i,
  output logic [2*(1)-1:0] m_axi_rready_o);
  logic read_owner_q,write_owner_q;
  logic [COUNT_W-1:0] reads_q,writes_q;
  wire ar_target=s_axi_araddr_i>=DDR_BASE && 64'(s_axi_araddr_i-DDR_BASE)<DDR_BYTES;
  wire aw_target=s_axi_awaddr_i>=DDR_BASE && 64'(s_axi_awaddr_i-DDR_BASE)<DDR_BYTES;
  wire can_ar=reads_q<COUNT_W'(MAX_OUTSTANDING) && (reads_q==0 || ar_target==read_owner_q);
  wire can_aw=writes_q<COUNT_W'(MAX_OUTSTANDING) && (writes_q==0 || aw_target==write_owner_q);
  wire ar_fire=s_axi_arvalid_i && s_axi_arready_o;
  wire aw_fire=s_axi_awvalid_i && s_axi_awready_o;
  wire r_finish=s_axi_rvalid_o && s_axi_rready_i && s_axi_rlast_o;
  wire b_finish=s_axi_bvalid_o && s_axi_bready_i;
  assign s_axi_arready_o=can_ar && m_axi_arready_i[ar_target];
  assign s_axi_awready_o=can_aw && m_axi_awready_i[aw_target];
  assign s_axi_wready_o=writes_q!=0 && m_axi_wready_i[write_owner_q];
  always_comb begin
    m_axi_awvalid_o='0;m_axi_arvalid_o='0;m_axi_wvalid_o='0;
    m_axi_rready_o='0;m_axi_bready_o='0;
    m_axi_arvalid_o[ar_target]=can_ar && s_axi_arvalid_i;
    m_axi_awvalid_o[aw_target]=can_aw && s_axi_awvalid_i;
    m_axi_wvalid_o[write_owner_q]=writes_q!=0 && s_axi_wvalid_i;
    m_axi_rready_o[read_owner_q]=reads_q!=0 && s_axi_rready_i;
    m_axi_bready_o[write_owner_q]=writes_q!=0 && s_axi_bready_i;
  end
  assign m_axi_awid_o={2{s_axi_awid_i}};
  assign m_axi_awaddr_o={2{s_axi_awaddr_i}};
  assign m_axi_awlen_o={2{s_axi_awlen_i}};
  assign m_axi_awsize_o={2{s_axi_awsize_i}};
  assign m_axi_awburst_o={2{s_axi_awburst_i}};
  assign m_axi_awlock_o={2{s_axi_awlock_i}};
  assign m_axi_awcache_o={2{s_axi_awcache_i}};
  assign m_axi_awprot_o={2{s_axi_awprot_i}};
  assign m_axi_awqos_o={2{s_axi_awqos_i}};
  assign m_axi_wdata_o={2{s_axi_wdata_i}};
  assign m_axi_wstrb_o={2{s_axi_wstrb_i}};
  assign m_axi_wlast_o={2{s_axi_wlast_i}};
  assign s_axi_bid_o=m_axi_bid_i[write_owner_q*(ID_W)+:(ID_W)];
  assign s_axi_bresp_o=m_axi_bresp_i[write_owner_q*(2)+:(2)];
  assign s_axi_bvalid_o=(writes_q!=0 && m_axi_bvalid_i[write_owner_q*(1)+:(1)]);
  assign m_axi_arid_o={2{s_axi_arid_i}};
  assign m_axi_araddr_o={2{s_axi_araddr_i}};
  assign m_axi_arlen_o={2{s_axi_arlen_i}};
  assign m_axi_arsize_o={2{s_axi_arsize_i}};
  assign m_axi_arburst_o={2{s_axi_arburst_i}};
  assign m_axi_arlock_o={2{s_axi_arlock_i}};
  assign m_axi_arcache_o={2{s_axi_arcache_i}};
  assign m_axi_arprot_o={2{s_axi_arprot_i}};
  assign m_axi_arqos_o={2{s_axi_arqos_i}};
  assign s_axi_rid_o=m_axi_rid_i[read_owner_q*(ID_W)+:(ID_W)];
  assign s_axi_rdata_o=m_axi_rdata_i[read_owner_q*(DATA_W)+:(DATA_W)];
  assign s_axi_rresp_o=m_axi_rresp_i[read_owner_q*(2)+:(2)];
  assign s_axi_rlast_o=m_axi_rlast_i[read_owner_q*(1)+:(1)];
  assign s_axi_rvalid_o=(reads_q!=0 && m_axi_rvalid_i[read_owner_q*(1)+:(1)]);
  always_ff @(posedge clk_i or negedge reset_n)begin
    if(!reset_n)begin reads_q<=0;writes_q<=0;read_owner_q<=0;write_owner_q<=0;end
    else begin
      if(ar_fire)read_owner_q<=ar_target;
      if(aw_fire)write_owner_q<=aw_target;
      case({ar_fire,r_finish})
        2'b10:reads_q<=reads_q+1'b1;
        2'b01:reads_q<=reads_q-1'b1;
        default:begin end
      endcase
      case({aw_fire,b_finish})
        2'b10:writes_q<=writes_q+1'b1;
        2'b01:writes_q<=writes_q-1'b1;
        default:begin end
      endcase
    end
  end
  initial if(!(DATA_W==64 || DATA_W==128 || DATA_W==256) || MAX_OUTSTANDING<1)
    $fatal(1,"invalid AXI region router configuration");
endmodule
