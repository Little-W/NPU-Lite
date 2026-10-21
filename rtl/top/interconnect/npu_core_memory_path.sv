// 程序/描述符的 MIF 仲裁与原生 bulk DMA 共用外存主端。
module npu_core_memory_path #(
    parameter int AXI_M_DATA_W=64,AXI_M_ADDR_W=40,AXI_M_ID_W=8,
    parameter int MIF_READ_OUTSTANDING=8,MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS=4
)(
    input logic core_clk_i,functional_reset_n,interface_error_clear,
    input logic [47:0] m_axi_addr_base,m_axi_addr_limit,
    input npu_memory_bus_pkg::npu_mif_source_t [2:0] sources_i,
    output npu_memory_bus_pkg::npu_mif_return_t [2:0] sources_rsp_o,
    input npu_memory_bus_pkg::npu_axi_request_t bulk_axi_i,
    output npu_memory_bus_pkg::npu_axi_response_t bulk_axi_o,
    output logic mif_idle,mif_fabric_activity,mif_error_valid,
    output logic [47:0] mif_error_addr,output logic [2:0] mif_error_status,
    output logic [AXI_M_ID_W-1:0] m_axi_awid_o,
    output logic [AXI_M_ADDR_W-1:0] m_axi_awaddr_o,
    output logic [8-1:0] m_axi_awlen_o,
    output logic [3-1:0] m_axi_awsize_o,
    output logic [2-1:0] m_axi_awburst_o,
    output logic [1-1:0] m_axi_awlock_o,
    output logic [4-1:0] m_axi_awcache_o,
    output logic [3-1:0] m_axi_awprot_o,
    output logic [4-1:0] m_axi_awqos_o,
    output logic [1-1:0] m_axi_awvalid_o,
    input logic [1-1:0] m_axi_awready_i,
    output logic [AXI_M_DATA_W-1:0] m_axi_wdata_o,
    output logic [AXI_M_DATA_W/8-1:0] m_axi_wstrb_o,
    output logic [1-1:0] m_axi_wlast_o,
    output logic [1-1:0] m_axi_wvalid_o,
    input logic [1-1:0] m_axi_wready_i,
    input logic [AXI_M_ID_W-1:0] m_axi_bid_i,
    input logic [2-1:0] m_axi_bresp_i,
    input logic [1-1:0] m_axi_bvalid_i,
    output logic [1-1:0] m_axi_bready_o,
    output logic [AXI_M_ID_W-1:0] m_axi_arid_o,
    output logic [AXI_M_ADDR_W-1:0] m_axi_araddr_o,
    output logic [8-1:0] m_axi_arlen_o,
    output logic [3-1:0] m_axi_arsize_o,
    output logic [2-1:0] m_axi_arburst_o,
    output logic [1-1:0] m_axi_arlock_o,
    output logic [4-1:0] m_axi_arcache_o,
    output logic [3-1:0] m_axi_arprot_o,
    output logic [4-1:0] m_axi_arqos_o,
    output logic [1-1:0] m_axi_arvalid_o,
    input logic [1-1:0] m_axi_arready_i,
    input logic [AXI_M_ID_W-1:0] m_axi_rid_i,
    input logic [AXI_M_DATA_W-1:0] m_axi_rdata_i,
    input logic [2-1:0] m_axi_rresp_i,
    input logic [1-1:0] m_axi_rlast_i,
    input logic [1-1:0] m_axi_rvalid_i,
    output logic [1-1:0] m_axi_rready_o
);
    localparam int NATIVE_ID_W=AXI_M_ID_W-1;
    logic [2:0] native_req_valid,native_req_ready,native_req_write;
    logic [3*48-1:0] native_req_addr;
    logic [3*AXI_M_DATA_W-1:0] native_req_data,native_rsp_data;
    logic [3*(AXI_M_DATA_W/8)-1:0] native_req_strb;
    logic [23:0] native_req_len;
    logic [2:0] native_rsp_valid,native_rsp_ready;
    logic [8:0] native_rsp_status;
    logic [1:0] narrow_idle;
    logic physical_mif_idle,control_activity;
    logic [4:0] bulk_reads_q,bulk_writes_q;
    wire bulk_ar=bulk_axi_i.arvalid && bulk_axi_o.arready;
    wire bulk_aw=bulk_axi_i.awvalid && bulk_axi_o.awready;
    wire bulk_r=bulk_axi_o.rvalid && bulk_axi_i.rready;
    wire bulk_b=bulk_axi_o.bvalid && bulk_axi_i.bready;
    always_ff @(posedge core_clk_i or negedge functional_reset_n)
      if(!functional_reset_n)begin bulk_reads_q<=0;bulk_writes_q<=0;end
      else begin
        case({bulk_ar,bulk_r && bulk_axi_o.rlast})
          2'b10:bulk_reads_q<=bulk_reads_q+1'b1;
          2'b01:bulk_reads_q<=bulk_reads_q-1'b1;
          default:begin end
        endcase
        case({bulk_aw,bulk_b})
          2'b10:bulk_writes_q<=bulk_writes_q+1'b1;
          2'b01:bulk_writes_q<=bulk_writes_q-1'b1;
          default:begin end
        endcase
      end
    // 原生 DDR→DDR 没有 L1 请求，仍须作为真实进展喂给看门狗。
    assign mif_fabric_activity=control_activity || bulk_ar || bulk_aw || bulk_r || bulk_b ||
      (bulk_axi_i.wvalid && bulk_axi_o.wready);
    logic [2*(NATIVE_ID_W)-1:0] memory_axi_awid;
    logic [2*(AXI_M_ADDR_W)-1:0] memory_axi_awaddr;
    logic [2*(8)-1:0] memory_axi_awlen;
    logic [2*(3)-1:0] memory_axi_awsize;
    logic [2*(2)-1:0] memory_axi_awburst;
    logic [2*(1)-1:0] memory_axi_awlock;
    logic [2*(4)-1:0] memory_axi_awcache;
    logic [2*(3)-1:0] memory_axi_awprot;
    logic [2*(4)-1:0] memory_axi_awqos;
    logic [2*(1)-1:0] memory_axi_awvalid;
    logic [2*(1)-1:0] memory_axi_awready;
    logic [2*(AXI_M_DATA_W)-1:0] memory_axi_wdata;
    logic [2*(AXI_M_DATA_W/8)-1:0] memory_axi_wstrb;
    logic [2*(1)-1:0] memory_axi_wlast;
    logic [2*(1)-1:0] memory_axi_wvalid;
    logic [2*(1)-1:0] memory_axi_wready;
    logic [2*(NATIVE_ID_W)-1:0] memory_axi_bid;
    logic [2*(2)-1:0] memory_axi_bresp;
    logic [2*(1)-1:0] memory_axi_bvalid;
    logic [2*(1)-1:0] memory_axi_bready;
    logic [2*(NATIVE_ID_W)-1:0] memory_axi_arid;
    logic [2*(AXI_M_ADDR_W)-1:0] memory_axi_araddr;
    logic [2*(8)-1:0] memory_axi_arlen;
    logic [2*(3)-1:0] memory_axi_arsize;
    logic [2*(2)-1:0] memory_axi_arburst;
    logic [2*(1)-1:0] memory_axi_arlock;
    logic [2*(4)-1:0] memory_axi_arcache;
    logic [2*(3)-1:0] memory_axi_arprot;
    logic [2*(4)-1:0] memory_axi_arqos;
    logic [2*(1)-1:0] memory_axi_arvalid;
    logic [2*(1)-1:0] memory_axi_arready;
    logic [2*(NATIVE_ID_W)-1:0] memory_axi_rid;
    logic [2*(AXI_M_DATA_W)-1:0] memory_axi_rdata;
    logic [2*(2)-1:0] memory_axi_rresp;
    logic [2*(1)-1:0] memory_axi_rlast;
    logic [2*(1)-1:0] memory_axi_rvalid;
    logic [2*(1)-1:0] memory_axi_rready;

    logic [1-1:0] dma_mem_req_valid;
    logic [1-1:0] dma_mem_req_ready;
    logic [1-1:0] dma_mem_req_write;
    logic [48-1:0] dma_mem_req_addr;
    logic [64-1:0] dma_mem_req_wdata;
    logic [8-1:0] dma_mem_req_wstrb;
    logic [8-1:0] dma_mem_req_burst_len;
    logic [1-1:0] dma_mem_rsp_valid;
    logic [1-1:0] dma_mem_rsp_ready;
    logic [64-1:0] dma_mem_rsp_rdata;
    logic [3-1:0] dma_mem_rsp_status;
    logic [1-1:0] program_mem_req_valid;
    logic [1-1:0] program_mem_req_ready;
    logic [1-1:0] program_mem_req_write;
    logic [48-1:0] program_mem_req_addr;
    logic [AXI_M_DATA_W-1:0] program_mem_req_wdata;
    logic [AXI_M_DATA_W/8-1:0] program_mem_req_wstrb;
    logic [8-1:0] program_mem_req_burst_len;
    logic [1-1:0] program_mem_rsp_valid;
    logic [1-1:0] program_mem_rsp_ready;
    logic [AXI_M_DATA_W-1:0] program_mem_rsp_rdata;
    logic [3-1:0] program_mem_rsp_status;
    logic [1-1:0] descriptor_mem_req_valid;
    logic [1-1:0] descriptor_mem_req_ready;
    logic [1-1:0] descriptor_mem_req_write;
    logic [48-1:0] descriptor_mem_req_addr;
    logic [64-1:0] descriptor_mem_req_wdata;
    logic [8-1:0] descriptor_mem_req_wstrb;
    logic [8-1:0] descriptor_mem_req_burst_len;
    logic [1-1:0] descriptor_mem_rsp_valid;
    logic [1-1:0] descriptor_mem_rsp_ready;
    logic [64-1:0] descriptor_mem_rsp_rdata;
    logic [3-1:0] descriptor_mem_rsp_status;
    assign dma_mem_req_valid=sources_i[0].valid;
    assign sources_rsp_o[0].ready=1'(dma_mem_req_ready);
    assign dma_mem_req_write=sources_i[0].write;
    assign dma_mem_req_addr=sources_i[0].addr;
    assign dma_mem_req_wdata=64'(sources_i[0].data);
    assign dma_mem_req_wstrb=(8)'(sources_i[0].strb);
    assign dma_mem_req_burst_len=sources_i[0].len;
    assign sources_rsp_o[0].valid=1'(dma_mem_rsp_valid);
    assign dma_mem_rsp_ready=sources_i[0].rsp_ready;
    assign sources_rsp_o[0].data=256'(dma_mem_rsp_rdata);
    assign sources_rsp_o[0].status=3'(dma_mem_rsp_status);
    assign program_mem_req_valid=sources_i[1].valid;
    assign sources_rsp_o[1].ready=1'(program_mem_req_ready);
    assign program_mem_req_write=sources_i[1].write;
    assign program_mem_req_addr=sources_i[1].addr;
    assign program_mem_req_wdata=AXI_M_DATA_W'(sources_i[1].data);
    assign program_mem_req_wstrb=(AXI_M_DATA_W/8)'(sources_i[1].strb);
    assign program_mem_req_burst_len=sources_i[1].len;
    assign sources_rsp_o[1].valid=1'(program_mem_rsp_valid);
    assign program_mem_rsp_ready=sources_i[1].rsp_ready;
    assign sources_rsp_o[1].data=256'(program_mem_rsp_rdata);
    assign sources_rsp_o[1].status=3'(program_mem_rsp_status);
    assign descriptor_mem_req_valid=sources_i[2].valid;
    assign sources_rsp_o[2].ready=1'(descriptor_mem_req_ready);
    assign descriptor_mem_req_write=sources_i[2].write;
    assign descriptor_mem_req_addr=sources_i[2].addr;
    assign descriptor_mem_req_wdata=64'(sources_i[2].data);
    assign descriptor_mem_req_wstrb=(8)'(sources_i[2].strb);
    assign descriptor_mem_req_burst_len=sources_i[2].len;
    assign sources_rsp_o[2].valid=1'(descriptor_mem_rsp_valid);
    assign descriptor_mem_rsp_ready=sources_i[2].rsp_ready;
    assign sources_rsp_o[2].data=256'(descriptor_mem_rsp_rdata);
    assign sources_rsp_o[2].status=3'(descriptor_mem_rsp_status);
    assign memory_axi_awid[(NATIVE_ID_W)+:(NATIVE_ID_W)]=bulk_axi_i.awid[0+:(NATIVE_ID_W)];
    assign memory_axi_awaddr[(AXI_M_ADDR_W)+:(AXI_M_ADDR_W)]=bulk_axi_i.awaddr[0+:(AXI_M_ADDR_W)];
    assign memory_axi_awlen[(8)+:(8)]=bulk_axi_i.awlen[0+:(8)];
    assign memory_axi_awsize[(3)+:(3)]=bulk_axi_i.awsize[0+:(3)];
    assign memory_axi_awburst[(2)+:(2)]=bulk_axi_i.awburst[0+:(2)];
    assign memory_axi_awlock[(1)+:(1)]=bulk_axi_i.awlock[0+:(1)];
    assign memory_axi_awcache[(4)+:(4)]=bulk_axi_i.awcache[0+:(4)];
    assign memory_axi_awprot[(3)+:(3)]=bulk_axi_i.awprot[0+:(3)];
    assign memory_axi_awqos[(4)+:(4)]=bulk_axi_i.awqos[0+:(4)];
    assign memory_axi_awvalid[(1)+:(1)]=bulk_axi_i.awvalid[0+:(1)];
    assign bulk_axi_o.awready=1'(memory_axi_awready[(1)+:(1)]);
    assign memory_axi_wdata[(AXI_M_DATA_W)+:(AXI_M_DATA_W)]=bulk_axi_i.wdata[0+:(AXI_M_DATA_W)];
    assign memory_axi_wstrb[(AXI_M_DATA_W/8)+:(AXI_M_DATA_W/8)]=bulk_axi_i.wstrb[0+:(AXI_M_DATA_W/8)];
    assign memory_axi_wlast[(1)+:(1)]=bulk_axi_i.wlast[0+:(1)];
    assign memory_axi_wvalid[(1)+:(1)]=bulk_axi_i.wvalid[0+:(1)];
    assign bulk_axi_o.wready=1'(memory_axi_wready[(1)+:(1)]);
    assign bulk_axi_o.bid=8'(memory_axi_bid[(NATIVE_ID_W)+:(NATIVE_ID_W)]);
    assign bulk_axi_o.bresp=2'(memory_axi_bresp[(2)+:(2)]);
    assign bulk_axi_o.bvalid=1'(memory_axi_bvalid[(1)+:(1)]);
    assign memory_axi_bready[(1)+:(1)]=bulk_axi_i.bready[0+:(1)];
    assign memory_axi_arid[(NATIVE_ID_W)+:(NATIVE_ID_W)]=bulk_axi_i.arid[0+:(NATIVE_ID_W)];
    assign memory_axi_araddr[(AXI_M_ADDR_W)+:(AXI_M_ADDR_W)]=bulk_axi_i.araddr[0+:(AXI_M_ADDR_W)];
    assign memory_axi_arlen[(8)+:(8)]=bulk_axi_i.arlen[0+:(8)];
    assign memory_axi_arsize[(3)+:(3)]=bulk_axi_i.arsize[0+:(3)];
    assign memory_axi_arburst[(2)+:(2)]=bulk_axi_i.arburst[0+:(2)];
    assign memory_axi_arlock[(1)+:(1)]=bulk_axi_i.arlock[0+:(1)];
    assign memory_axi_arcache[(4)+:(4)]=bulk_axi_i.arcache[0+:(4)];
    assign memory_axi_arprot[(3)+:(3)]=bulk_axi_i.arprot[0+:(3)];
    assign memory_axi_arqos[(4)+:(4)]=bulk_axi_i.arqos[0+:(4)];
    assign memory_axi_arvalid[(1)+:(1)]=bulk_axi_i.arvalid[0+:(1)];
    assign bulk_axi_o.arready=1'(memory_axi_arready[(1)+:(1)]);
    assign bulk_axi_o.rid=8'(memory_axi_rid[(NATIVE_ID_W)+:(NATIVE_ID_W)]);
    assign bulk_axi_o.rdata=256'(memory_axi_rdata[(AXI_M_DATA_W)+:(AXI_M_DATA_W)]);
    assign bulk_axi_o.rresp=2'(memory_axi_rresp[(2)+:(2)]);
    assign bulk_axi_o.rlast=1'(memory_axi_rlast[(1)+:(1)]);
    assign bulk_axi_o.rvalid=1'(memory_axi_rvalid[(1)+:(1)]);
    assign memory_axi_rready[(1)+:(1)]=bulk_axi_i.rready[0+:(1)];
    npu_mif_narrow_adapter #(.DATA_W(AXI_M_DATA_W)) u_dma_memory_width(
        .clk_i(core_clk_i),.reset_n(functional_reset_n),
        .req_valid_i(dma_mem_req_valid),
        .req_ready_o(dma_mem_req_ready),
        .req_write_i(dma_mem_req_write),
        .req_addr_i(dma_mem_req_addr),
        .req_wdata_i(dma_mem_req_wdata),
        .req_wstrb_i(dma_mem_req_wstrb),
        .req_burst_len_i(dma_mem_req_burst_len),
        .rsp_valid_o(dma_mem_rsp_valid),
        .rsp_ready_i(dma_mem_rsp_ready),
        .rsp_rdata_o(dma_mem_rsp_rdata),
        .rsp_status_o(dma_mem_rsp_status),
        .wide_req_valid_o(native_req_valid[0*(1)+:(1)]),
        .wide_req_ready_i(native_req_ready[0*(1)+:(1)]),
        .wide_req_write_o(native_req_write[0*(1)+:(1)]),
        .wide_req_addr_o(native_req_addr[0*(48)+:(48)]),
        .wide_req_wdata_o(native_req_data[0*(AXI_M_DATA_W)+:(AXI_M_DATA_W)]),
        .wide_req_wstrb_o(native_req_strb[0*(AXI_M_DATA_W/8)+:(AXI_M_DATA_W/8)]),
        .wide_req_burst_len_o(native_req_len[0*(8)+:(8)]),
        .wide_rsp_valid_i(native_rsp_valid[0*(1)+:(1)]),
        .wide_rsp_ready_o(native_rsp_ready[0*(1)+:(1)]),
        .wide_rsp_rdata_i(native_rsp_data[0*(AXI_M_DATA_W)+:(AXI_M_DATA_W)]),
        .wide_rsp_status_i(native_rsp_status[0*(3)+:(3)]),
        .idle_o(narrow_idle[0]));
    npu_mif_narrow_adapter #(.DATA_W(AXI_M_DATA_W)) u_descriptor_memory_width(
        .clk_i(core_clk_i),.reset_n(functional_reset_n),
        .req_valid_i(descriptor_mem_req_valid),
        .req_ready_o(descriptor_mem_req_ready),
        .req_write_i(descriptor_mem_req_write),
        .req_addr_i(descriptor_mem_req_addr),
        .req_wdata_i(descriptor_mem_req_wdata),
        .req_wstrb_i(descriptor_mem_req_wstrb),
        .req_burst_len_i(descriptor_mem_req_burst_len),
        .rsp_valid_o(descriptor_mem_rsp_valid),
        .rsp_ready_i(descriptor_mem_rsp_ready),
        .rsp_rdata_o(descriptor_mem_rsp_rdata),
        .rsp_status_o(descriptor_mem_rsp_status),
        .wide_req_valid_o(native_req_valid[2*(1)+:(1)]),
        .wide_req_ready_i(native_req_ready[2*(1)+:(1)]),
        .wide_req_write_o(native_req_write[2*(1)+:(1)]),
        .wide_req_addr_o(native_req_addr[2*(48)+:(48)]),
        .wide_req_wdata_o(native_req_data[2*(AXI_M_DATA_W)+:(AXI_M_DATA_W)]),
        .wide_req_wstrb_o(native_req_strb[2*(AXI_M_DATA_W/8)+:(AXI_M_DATA_W/8)]),
        .wide_req_burst_len_o(native_req_len[2*(8)+:(8)]),
        .wide_rsp_valid_i(native_rsp_valid[2*(1)+:(1)]),
        .wide_rsp_ready_o(native_rsp_ready[2*(1)+:(1)]),
        .wide_rsp_rdata_i(native_rsp_data[2*(AXI_M_DATA_W)+:(AXI_M_DATA_W)]),
        .wide_rsp_status_i(native_rsp_status[2*(3)+:(3)]),
        .idle_o(narrow_idle[1]));
    assign native_req_valid[1*(1)+:(1)]=program_mem_req_valid;
    assign program_mem_req_ready=native_req_ready[1*(1)+:(1)];
    assign native_req_write[1*(1)+:(1)]=program_mem_req_write;
    assign native_req_addr[1*(48)+:(48)]=program_mem_req_addr;
    assign native_req_data[1*(AXI_M_DATA_W)+:(AXI_M_DATA_W)]=program_mem_req_wdata;
    assign native_req_strb[1*(AXI_M_DATA_W/8)+:(AXI_M_DATA_W/8)]=program_mem_req_wstrb;
    assign native_req_len[1*(8)+:(8)]=program_mem_req_burst_len;
    assign program_mem_rsp_valid=native_rsp_valid[1*(1)+:(1)];
    assign native_rsp_ready[1*(1)+:(1)]=program_mem_rsp_ready;
    assign program_mem_rsp_rdata=native_rsp_data[1*(AXI_M_DATA_W)+:(AXI_M_DATA_W)];
    assign program_mem_rsp_status=native_rsp_status[1*(3)+:(3)];
    assign mif_idle=physical_mif_idle && (&narrow_idle) && bulk_reads_q==0 &&
      bulk_writes_q==0 && !bulk_axi_i.arvalid && !bulk_axi_i.awvalid;

    // LSC 的上限是最后一个可访问 64-bit 字的首地址，转换成含尾 byte 的上限。
    // 保留现有 CSR/驱动 ABI，宽 master 仍检查每个实际读取的 byte。
    npu_mif_system_path #(
        .AXI_ADDR_W(AXI_M_ADDR_W), .AXI_ID_W(NATIVE_ID_W), .DATA_W(AXI_M_DATA_W),
        .READ_OUTSTANDING(MIF_READ_OUTSTANDING),
        .DMA_WINDOW_WHILE_PROGRAM_WAITS(MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS)
    ) u_mif_system_path (
        .clk_i(core_clk_i), .reset_n(functional_reset_n),
        .error_clear_i(interface_error_clear),
        .req_valid_i(native_req_valid),
        .req_ready_o(native_req_ready),
        .req_write_i(native_req_write),
        .req_addr_i(native_req_addr),
        .req_wdata_i(native_req_data),
        .req_wstrb_i(native_req_strb),
        .req_burst_len_i(native_req_len),
        .rsp_valid_o(native_rsp_valid),
        .rsp_ready_i(native_rsp_ready),
        .rsp_rdata_o(native_rsp_data),
        .rsp_status_o(native_rsp_status),
        .addr_base_i(m_axi_addr_base), .addr_limit_i(m_axi_addr_limit | 48'd7),
        .activity_o(control_activity), .idle_o(physical_mif_idle),
        .error_valid_o(mif_error_valid), .error_addr_o(mif_error_addr),
        .error_status_o(mif_error_status),
        .m_axi_awid_o(memory_axi_awid[0*(NATIVE_ID_W)+:(NATIVE_ID_W)]), .m_axi_awaddr_o(memory_axi_awaddr[0*(AXI_M_ADDR_W)+:(AXI_M_ADDR_W)]),
        .m_axi_awlen_o(memory_axi_awlen[0*(8)+:(8)]), .m_axi_awsize_o(memory_axi_awsize[0*(3)+:(3)]),
        .m_axi_awburst_o(memory_axi_awburst[0*(2)+:(2)]), .m_axi_awlock_o(memory_axi_awlock[0*(1)+:(1)]),
        .m_axi_awcache_o(memory_axi_awcache[0*(4)+:(4)]), .m_axi_awprot_o(memory_axi_awprot[0*(3)+:(3)]),
        .m_axi_awqos_o(memory_axi_awqos[0*(4)+:(4)]), .m_axi_awvalid_o(memory_axi_awvalid[0*(1)+:(1)]),
        .m_axi_awready_i(memory_axi_awready[0*(1)+:(1)]), .m_axi_wdata_o(memory_axi_wdata[0*(AXI_M_DATA_W)+:(AXI_M_DATA_W)]),
        .m_axi_wstrb_o(memory_axi_wstrb[0*(AXI_M_DATA_W/8)+:(AXI_M_DATA_W/8)]), .m_axi_wlast_o(memory_axi_wlast[0*(1)+:(1)]),
        .m_axi_wvalid_o(memory_axi_wvalid[0*(1)+:(1)]), .m_axi_wready_i(memory_axi_wready[0*(1)+:(1)]),
        .m_axi_bid_i(memory_axi_bid[0*(NATIVE_ID_W)+:(NATIVE_ID_W)]), .m_axi_bresp_i(memory_axi_bresp[0*(2)+:(2)]),
        .m_axi_bvalid_i(memory_axi_bvalid[0*(1)+:(1)]), .m_axi_bready_o(memory_axi_bready[0*(1)+:(1)]),
        .m_axi_arid_o(memory_axi_arid[0*(NATIVE_ID_W)+:(NATIVE_ID_W)]), .m_axi_araddr_o(memory_axi_araddr[0*(AXI_M_ADDR_W)+:(AXI_M_ADDR_W)]),
        .m_axi_arlen_o(memory_axi_arlen[0*(8)+:(8)]), .m_axi_arsize_o(memory_axi_arsize[0*(3)+:(3)]),
        .m_axi_arburst_o(memory_axi_arburst[0*(2)+:(2)]), .m_axi_arlock_o(memory_axi_arlock[0*(1)+:(1)]),
        .m_axi_arcache_o(memory_axi_arcache[0*(4)+:(4)]), .m_axi_arprot_o(memory_axi_arprot[0*(3)+:(3)]),
        .m_axi_arqos_o(memory_axi_arqos[0*(4)+:(4)]), .m_axi_arvalid_o(memory_axi_arvalid[0*(1)+:(1)]),
        .m_axi_arready_i(memory_axi_arready[0*(1)+:(1)]), .m_axi_rid_i(memory_axi_rid[0*(NATIVE_ID_W)+:(NATIVE_ID_W)]),
        .m_axi_rdata_i(memory_axi_rdata[0*(AXI_M_DATA_W)+:(AXI_M_DATA_W)]), .m_axi_rresp_i(memory_axi_rresp[0*(2)+:(2)]),
        .m_axi_rlast_i(memory_axi_rlast[0*(1)+:(1)]), .m_axi_rvalid_i(memory_axi_rvalid[0*(1)+:(1)]),
        .m_axi_rready_o(memory_axi_rready[0*(1)+:(1)])
    );

    npu_axi_pair_arbiter #(.DATA_W(AXI_M_DATA_W),.ADDR_W(AXI_M_ADDR_W),.S_ID_W(NATIVE_ID_W)) u_memory_axi_arbiter(
        .clk_i(core_clk_i),.reset_n(functional_reset_n),
        .s_axi_awid_i(memory_axi_awid),
        .s_axi_awaddr_i(memory_axi_awaddr),
        .s_axi_awlen_i(memory_axi_awlen),
        .s_axi_awsize_i(memory_axi_awsize),
        .s_axi_awburst_i(memory_axi_awburst),
        .s_axi_awlock_i(memory_axi_awlock),
        .s_axi_awcache_i(memory_axi_awcache),
        .s_axi_awprot_i(memory_axi_awprot),
        .s_axi_awqos_i(memory_axi_awqos),
        .s_axi_awvalid_i(memory_axi_awvalid),
        .s_axi_awready_o(memory_axi_awready),
        .s_axi_wdata_i(memory_axi_wdata),
        .s_axi_wstrb_i(memory_axi_wstrb),
        .s_axi_wlast_i(memory_axi_wlast),
        .s_axi_wvalid_i(memory_axi_wvalid),
        .s_axi_wready_o(memory_axi_wready),
        .s_axi_bid_o(memory_axi_bid),
        .s_axi_bresp_o(memory_axi_bresp),
        .s_axi_bvalid_o(memory_axi_bvalid),
        .s_axi_bready_i(memory_axi_bready),
        .s_axi_arid_i(memory_axi_arid),
        .s_axi_araddr_i(memory_axi_araddr),
        .s_axi_arlen_i(memory_axi_arlen),
        .s_axi_arsize_i(memory_axi_arsize),
        .s_axi_arburst_i(memory_axi_arburst),
        .s_axi_arlock_i(memory_axi_arlock),
        .s_axi_arcache_i(memory_axi_arcache),
        .s_axi_arprot_i(memory_axi_arprot),
        .s_axi_arqos_i(memory_axi_arqos),
        .s_axi_arvalid_i(memory_axi_arvalid),
        .s_axi_arready_o(memory_axi_arready),
        .s_axi_rid_o(memory_axi_rid),
        .s_axi_rdata_o(memory_axi_rdata),
        .s_axi_rresp_o(memory_axi_rresp),
        .s_axi_rlast_o(memory_axi_rlast),
        .s_axi_rvalid_o(memory_axi_rvalid),
        .s_axi_rready_i(memory_axi_rready),
        .m_axi_awid_o(m_axi_awid_o),
        .m_axi_awaddr_o(m_axi_awaddr_o),
        .m_axi_awlen_o(m_axi_awlen_o),
        .m_axi_awsize_o(m_axi_awsize_o),
        .m_axi_awburst_o(m_axi_awburst_o),
        .m_axi_awlock_o(m_axi_awlock_o),
        .m_axi_awcache_o(m_axi_awcache_o),
        .m_axi_awprot_o(m_axi_awprot_o),
        .m_axi_awqos_o(m_axi_awqos_o),
        .m_axi_awvalid_o(m_axi_awvalid_o),
        .m_axi_awready_i(m_axi_awready_i),
        .m_axi_wdata_o(m_axi_wdata_o),
        .m_axi_wstrb_o(m_axi_wstrb_o),
        .m_axi_wlast_o(m_axi_wlast_o),
        .m_axi_wvalid_o(m_axi_wvalid_o),
        .m_axi_wready_i(m_axi_wready_i),
        .m_axi_bid_i(m_axi_bid_i),
        .m_axi_bresp_i(m_axi_bresp_i),
        .m_axi_bvalid_i(m_axi_bvalid_i),
        .m_axi_bready_o(m_axi_bready_o),
        .m_axi_arid_o(m_axi_arid_o),
        .m_axi_araddr_o(m_axi_araddr_o),
        .m_axi_arlen_o(m_axi_arlen_o),
        .m_axi_arsize_o(m_axi_arsize_o),
        .m_axi_arburst_o(m_axi_arburst_o),
        .m_axi_arlock_o(m_axi_arlock_o),
        .m_axi_arcache_o(m_axi_arcache_o),
        .m_axi_arprot_o(m_axi_arprot_o),
        .m_axi_arqos_o(m_axi_arqos_o),
        .m_axi_arvalid_o(m_axi_arvalid_o),
        .m_axi_arready_i(m_axi_arready_i),
        .m_axi_rid_i(m_axi_rid_i),
        .m_axi_rdata_i(m_axi_rdata_i),
        .m_axi_rresp_i(m_axi_rresp_i),
        .m_axi_rlast_i(m_axi_rlast_i),
        .m_axi_rvalid_i(m_axi_rvalid_i),
        .m_axi_rready_o(m_axi_rready_o));

endmodule
