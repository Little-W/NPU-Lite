`timescale 1ns/1ps

// Alkaid RV64 SoC shell integrated with the repository's canonical NPU top.
// A write-only adapter preserves ordinary NPU transactions and converts the
// command alias registers into the FIXED2 burst required by CMD_DATA.
module npu_rv64_soc_top #(
    parameter int PIPELINE_STAGES = 5,
    parameter bit ENABLE_ZBA = 1'b1,
    parameter bit ENABLE_ZBB = 1'b1,
    parameter bit ENABLE_ZBS = 1'b1,
    parameter bit ENABLE_ZBC = 1'b1,
    parameter bit ENABLE_C = 1'b0,
    parameter bit ENABLE_A = 1'b0,
    parameter bit ENABLE_MISALIGNED_DATA = 1'b1,
    parameter bit ENABLE_LSU_HOT_CACHE = 1'b1,

    parameter int LSU_HOT_CACHE_DEPTH = 64,
    parameter int LSU_HOT_CACHE_WAYS = 1,
    parameter int AXI_PINGPONG_MASTER_STAGES = 1,
    parameter int AXI_PINGPONG_SLAVE_STAGES = 1,
    parameter bit ENABLE_ICACHE = 1'b1,
    parameter int ICACHE_ENTRIES = 2048,
    parameter int ICACHE_WAYS = 2,
    parameter int ICACHE_OUTSTANDING_DEPTH = 4,
    parameter bit ICACHE_PREFETCH = 1'b0,
    parameter bit ENABLE_DCACHE = 1'b1,
    parameter int DCACHE_ENTRIES = 4096,
    parameter int DCACHE_WAYS = 2,
    parameter int DCACHE_OUTSTANDING_DEPTH = 4,
    parameter bit DCACHE_PREFETCH = 1'b1,
    parameter bit DTCM_REGISTER_RDATA = 1'b0,
    parameter bit ENABLE_NPU_AXI = 1'b1,
    parameter bit ENABLE_SOC_DMA = 1'b1,
    parameter bit ENABLE_EXTERNAL_DDR = 1'b0,
    parameter bit ENABLE_DDR_SIM = 1'b0,
    parameter logic [63:0] DDR_BASE_ADDR = 64'h0000_0010_0000_0000,
    parameter logic [63:0] DDR_SIZE_BYTES = 64'd2 * 1024 * 1024 * 1024,
    parameter bit DDR_SIM_ENABLE_TIMING = 1'b1,
    parameter int unsigned DDR_SIM_T_CCD = 2,
    parameter bit INIT_ITCM = 1'b0,
    parameter string ITCM_INIT_FILE = "main_itcm.mem",
    parameter bit INIT_DTCM = 1'b0,
    parameter string DTCM_INIT_FILE = "main_dtcm.mem",
    // 1 MiB keeps all 16 L1 banks inside RAMB36 depth granularity on
    // XC7K325T; larger values spill complete banks into LUTRAM.
    parameter int unsigned NPU_L1_BYTES = 1024 * 1024,
    // Expose the NPU MIF read ring at the SoC boundary.  The default keeps
    // the legacy eight-burst implementation; DDR-tuned simulations may
    // increase it to hide longer first-beat latency.
    parameter int unsigned NPU_MIF_READ_OUTSTANDING = 8,
    parameter int unsigned NPU_MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS = 4,
    // The Qwen/LLM SoC profile emits Direct Array and MQR4 matrix work. Keep
    // the generic scalar GEMM fallback selectable for other models, but omit
    // it from the FPGA-oriented default to save fabric area.
    parameter bit NPU_MATRIX_SCALAR_ENABLE = 1'b0,
    parameter bit NPU_MATRIX_W4A8_ONLY = 1'b1,
    // The current Qwen image still has Direct GEMM commands with MQR1/MQR2/MQR3
    // epilogues alongside its MQR4 graph, so retain this datapath by default.
    // It may be disabled only for packages proven to contain no such command.
    parameter bit NPU_MATRIX_MQR1_REQUANT_ENABLE = 1'b1,
    // The production Qwen instruction profile has no FP32_SUM opcode.
    // Enable this only for SoC images that require the generic reduction API.
    parameter bit NPU_COMPLEX_GENERIC_SUM_STREAMS = 1'b0,
    // The production Qwen graph uses ONLINE_SOFTMAX_PV and has no legacy
    // generic SOFTMAX/STAT commands. Keep the latter selectable for other
    // images while pruning their controller decode by default on FPGA.
    parameter bit NPU_COMPLEX_GENERIC_SOFTMAX_STAT = 1'b0,
    // Qwen's command graph has no packed FP16 mixed-FMA operations. Keep the
    // general Complex engine configurable, but prune this datapath by default
    // in the FPGA-oriented SoC profile.
    parameter bit NPU_COMPLEX_FP16_MIXED_PIPELINE = 1'b0,
    // The shipped Qwen instruction graph does not issue MIXED_FMA. Keep the
    // stream available to general SoC images, but omit it in the Qwen profile.
    parameter bit NPU_COMPLEX_MIXED_FMA_STREAM = 1'b0,
    // The default FPGA image targets the Qwen command graph: retain the
    // generic NORM fallback, while rejecting scalar fallback opcodes that
    // must use the pipelined stream datapaths. Other images can override both.
    parameter bit NPU_COMPLEX_LEGACY_SLOW_CONTROLLER = 1'b0,
    parameter bit NPU_COMPLEX_QWEN_NORM_ONLY_CONTROLLER = 1'b1,
    parameter int unsigned NPU_COMPLEX_RMS_A8_CACHE_DEPTH = 2048,
    parameter int unsigned NPU_DESC_CACHE_ENTRIES = 512,
    // Current SoC command profile uses only the defined first 216 descriptor
    // bytes. Override to 2048 for integrations that use the full generic ABI.
    parameter int unsigned NPU_DESC_CONTEXT_W = 1728,
    // Qwen LLM command streams use Matrix Direct/MQR4 and Complex opcodes;
    // generic standalone Vector opcodes remain available by overriding this.
    parameter bit NPU_VECTOR_ENABLE = 1'b0
) (
    input  logic clk_i,
    input  logic reset_n_i,
    input  logic low_speed_clk_i,
    input  logic uart0_rxd_i,
    output logic uart0_txd_o,

    // Connect the RX AXI4-Stream master from the board-level Vivado Ethernet
    // IP here.  The endpoint is 64-bit; use axis_dwidth_converter for MACs
    // configured with a narrower data path.
    input  logic [63:0] eth_rx_axis_tdata_i,
    input  logic [7:0]  eth_rx_axis_tkeep_i,
    input  logic        eth_rx_axis_tlast_i,
    input  logic        eth_rx_axis_tvalid_i,
    output logic        eth_rx_axis_tready_o,

    // Optional board-side DDR AXI4-Full slave, normally connected to MIG.
    output logic [1:0]  ddr_axi_awid_o,
    output logic [63:0] ddr_axi_awaddr_o,
    output logic [7:0]  ddr_axi_awlen_o,
    output logic [2:0]  ddr_axi_awsize_o,
    output logic [1:0]  ddr_axi_awburst_o,
    output logic        ddr_axi_awlock_o,
    output logic [3:0]  ddr_axi_awcache_o,
    output logic [2:0]  ddr_axi_awprot_o,
    output logic [3:0]  ddr_axi_awqos_o,
    output logic        ddr_axi_awvalid_o,
    input  logic        ddr_axi_awready_i,
    output logic [63:0] ddr_axi_wdata_o,
    output logic [7:0]  ddr_axi_wstrb_o,
    output logic        ddr_axi_wlast_o,
    output logic        ddr_axi_wvalid_o,
    input  logic        ddr_axi_wready_i,
    input  logic [1:0]  ddr_axi_bid_i,
    input  logic [1:0]  ddr_axi_bresp_i,
    input  logic        ddr_axi_bvalid_i,
    output logic        ddr_axi_bready_o,
    output logic [1:0]  ddr_axi_arid_o,
    output logic [63:0] ddr_axi_araddr_o,
    output logic [7:0]  ddr_axi_arlen_o,
    output logic [2:0]  ddr_axi_arsize_o,
    output logic [1:0]  ddr_axi_arburst_o,
    output logic        ddr_axi_arlock_o,
    output logic [3:0]  ddr_axi_arcache_o,
    output logic [2:0]  ddr_axi_arprot_o,
    output logic [3:0]  ddr_axi_arqos_o,
    output logic        ddr_axi_arvalid_o,
    input  logic        ddr_axi_arready_i,
    input  logic [1:0]  ddr_axi_rid_i,
    input  logic [63:0] ddr_axi_rdata_i,
    input  logic [1:0]  ddr_axi_rresp_i,
    input  logic        ddr_axi_rlast_i,
    input  logic        ddr_axi_rvalid_i,
    output logic        ddr_axi_rready_o,

    output logic npu_accept_new_cmd_o,
    output logic npu_core_idle_o,
    output logic npu_wdt_reset_req_o,
    output logic npu_irq_o
);

    logic [31:0] unused_gpio0_out;
    logic [31:0] unused_gpio0_dir;
    logic [31:0] unused_gpio1_out;
    logic [31:0] unused_gpio1_dir;

    logic        unused_dvfs_prepare_ack;
    logic        unused_soft_reset_done;
    logic        unused_power_down_ack;
    logic [7:0]  unused_module_clk_active;

    logic [7:0]  ctrl_awid;
    logic [63:0] ctrl_awaddr;
    logic [7:0]  ctrl_awlen;
    logic [2:0]  ctrl_awsize;
    logic [1:0]  ctrl_awburst;
    logic        ctrl_awlock;
    logic [3:0]  ctrl_awcache;
    logic [2:0]  ctrl_awprot;
    logic [3:0]  ctrl_awqos;
    logic        ctrl_awvalid;
    logic        ctrl_awready;
    logic [63:0] ctrl_wdata;
    logic [7:0]  ctrl_wstrb;
    logic        ctrl_wlast;
    logic        ctrl_wvalid;
    logic        ctrl_wready;
    logic [7:0]  ctrl_bid;
    logic [1:0]  ctrl_bresp;
    logic        ctrl_bvalid;
    logic        ctrl_bready;

    logic [7:0]  npu_awid;
    logic [63:0] npu_awaddr;
    logic [7:0]  npu_awlen;
    logic [2:0]  npu_awsize;
    logic [1:0]  npu_awburst;
    logic        npu_awlock;
    logic [3:0]  npu_awcache;
    logic [2:0]  npu_awprot;
    logic [3:0]  npu_awqos;
    logic        npu_awvalid;
    logic        npu_awready;
    logic [63:0] npu_wdata;
    logic [7:0]  npu_wstrb;
    logic        npu_wlast;
    logic        npu_wvalid;
    logic        npu_wready;
    logic [7:0]  npu_bid;
    logic [1:0]  npu_bresp;
    logic        npu_bvalid;
    logic        npu_bready;
    logic [7:0]  ctrl_arid;
    logic [63:0] ctrl_araddr;
    logic [7:0]  ctrl_arlen;
    logic [2:0]  ctrl_arsize;
    logic [1:0]  ctrl_arburst;
    logic        ctrl_arlock;
    logic [3:0]  ctrl_arcache;
    logic [2:0]  ctrl_arprot;
    logic [3:0]  ctrl_arqos;
    logic        ctrl_arvalid;
    logic        ctrl_arready;
    logic [7:0]  ctrl_rid;
    logic [63:0] ctrl_rdata;
    logic [1:0]  ctrl_rresp;
    logic        ctrl_rlast;
    logic        ctrl_rvalid;
    logic        ctrl_rready;

    logic [7:0]  dma_awid;
    logic [39:0] dma_awaddr;
    logic [7:0]  dma_awlen;
    logic [2:0]  dma_awsize;
    logic [1:0]  dma_awburst;
    logic        dma_awlock;
    logic [3:0]  dma_awcache;
    logic [2:0]  dma_awprot;
    logic [3:0]  dma_awqos;
    logic        dma_awvalid;
    logic        dma_awready;
    logic [63:0] dma_wdata;
    logic [7:0]  dma_wstrb;
    logic        dma_wlast;
    logic        dma_wvalid;
    logic        dma_wready;
    logic [7:0]  dma_bid;
    logic [1:0]  dma_bresp;
    logic        dma_bvalid;
    logic        dma_bready;
    logic [7:0]  dma_arid;
    logic [39:0] dma_araddr;
    logic [7:0]  dma_arlen;
    logic [2:0]  dma_arsize;
    logic [1:0]  dma_arburst;
    logic        dma_arlock;
    logic [3:0]  dma_arcache;
    logic [2:0]  dma_arprot;
    logic [3:0]  dma_arqos;
    logic        dma_arvalid;
    logic        dma_arready;
    logic [7:0]  dma_rid;
    logic [63:0] dma_rdata;
    logic [1:0]  dma_rresp;
    logic        dma_rlast;
    logic        dma_rvalid;
    logic        dma_rready;
    logic        npu_irq_done;
    logic        npu_irq_exception;
    logic        npu_irq_error;
    logic [63:0] npu_matrix_compute_window_cycles;
    logic [63:0] npu_matrix_active_step_cycles;
    logic [63:0] npu_matrix_active_pe_slots;
    logic [63:0] npu_matrix_available_pe_slots;
    logic [63:0] eth_dma_axis_tdata;
    logic [7:0]  eth_dma_axis_tkeep;
    logic        eth_dma_axis_tlast;
    logic        eth_dma_axis_tvalid;
    logic        eth_dma_axis_tready;
    logic        eth_dma_start;
    logic [47:0] eth_dma_dst_addr;
    logic [20:0] eth_dma_byte_count;
    logic        eth_dma_ready;
    logic        eth_dma_active;
    logic        eth_dma_done;
    logic        eth_frontend_protocol_error;
    logic        eth_dma_protocol_error;
    logic        eth_dma_bus_error;
    logic [2:0]  eth_dma_bus_error_status;
    logic [47:0] eth_dma_fault_addr;

    assign npu_irq_o = npu_irq_done || npu_irq_exception || npu_irq_error;

    // The board MAC/UDP IP supplies one datagram payload per AXIS packet.  A
    // small synchronous parser removes the 16-byte NPU header and submits the
    // destination/length sideband to the existing response-backed DMA.
    npu_eth_dma_axis_frontend u_eth_dma_frontend (
        .clk_i(clk_i),
        .reset_n(reset_n_i),
        .dma_ready_i(eth_dma_ready),
        .s_axis_tvalid_i(eth_rx_axis_tvalid_i),
        .s_axis_tready_o(eth_rx_axis_tready_o),
        .s_axis_tdata_i(eth_rx_axis_tdata_i),
        .s_axis_tkeep_i(eth_rx_axis_tkeep_i),
        .s_axis_tlast_i(eth_rx_axis_tlast_i),
        .dma_start_o(eth_dma_start),
        .dma_dst_addr_o(eth_dma_dst_addr),
        .dma_byte_count_o(eth_dma_byte_count),
        .dma_active_i(eth_dma_active),
        .m_axis_tvalid_o(eth_dma_axis_tvalid),
        .m_axis_tready_i(eth_dma_axis_tready),
        .m_axis_tdata_o(eth_dma_axis_tdata),
        .m_axis_tkeep_o(eth_dma_axis_tkeep),
        .m_axis_tlast_o(eth_dma_axis_tlast),
        .protocol_error_o(eth_frontend_protocol_error)
    );

    alkaid_soc_top #(
        .ENABLE_RV64(1'b1),
        .PIPELINE_STAGES(PIPELINE_STAGES),
        .ENABLE_ZBA(ENABLE_ZBA),
        .ENABLE_ZBB(ENABLE_ZBB),
        .ENABLE_ZBS(ENABLE_ZBS),
        .ENABLE_ZBC(ENABLE_ZBC),
        .ENABLE_C(ENABLE_C),
        .ENABLE_A(ENABLE_A),
        .ENABLE_MISALIGNED_DATA(ENABLE_MISALIGNED_DATA),
        .ENABLE_LSU_HOT_CACHE(ENABLE_LSU_HOT_CACHE),
        .LSU_HOT_CACHE_DEPTH(LSU_HOT_CACHE_DEPTH),
        .LSU_HOT_CACHE_WAYS(LSU_HOT_CACHE_WAYS),
        .AXI_PINGPONG_MASTER_STAGES(AXI_PINGPONG_MASTER_STAGES),
        .AXI_PINGPONG_SLAVE_STAGES(AXI_PINGPONG_SLAVE_STAGES),
        .ENABLE_NPU_AXI(ENABLE_NPU_AXI),
        .ENABLE_DDR_SIM(ENABLE_DDR_SIM),
        .DDR_SIM_BASE_ADDR(DDR_BASE_ADDR),
        .DDR_SIM_SIZE_BYTES(DDR_SIZE_BYTES),
        .DDR_SIM_ENABLE_TIMING(DDR_SIM_ENABLE_TIMING),
        .DDR_SIM_T_CCD(DDR_SIM_T_CCD),
        .INIT_ITCM(INIT_ITCM),
        .ITCM_INIT_FILE(ITCM_INIT_FILE),
        .INIT_DTCM(INIT_DTCM),
        .DTCM_INIT_FILE(DTCM_INIT_FILE),
        .ENABLE_ICACHE(ENABLE_ICACHE),
        .ICACHE_ENTRIES(ICACHE_ENTRIES),
        .ICACHE_WAYS(ICACHE_WAYS),
        .ICACHE_OUTSTANDING_DEPTH(ICACHE_OUTSTANDING_DEPTH),
        .ICACHE_PREFETCH(ICACHE_PREFETCH),
        .ENABLE_DCACHE(ENABLE_DCACHE),
        .DCACHE_ENTRIES(DCACHE_ENTRIES),
        .DCACHE_WAYS(DCACHE_WAYS),
        .DCACHE_OUTSTANDING_DEPTH(DCACHE_OUTSTANDING_DEPTH),
        .DCACHE_PREFETCH(DCACHE_PREFETCH),
        .DTCM_REGISTER_RDATA(DTCM_REGISTER_RDATA),
        .ENABLE_SOC_DMA(ENABLE_SOC_DMA),
        .ENABLE_EXTERNAL_DDR(ENABLE_EXTERNAL_DDR),
        .ENABLE_PERIP_TIMER(1'b0),
        .ENABLE_PERIP_SPI(1'b0),
        .ENABLE_PERIP_I2C0(1'b0),
        .ENABLE_PERIP_I2C1(1'b0),
        .ENABLE_PERIP_UART0(1'b1),
        .ENABLE_PERIP_UART1(1'b0),
        .ENABLE_PERIP_GPIO0(1'b0),
        .ENABLE_PERIP_GPIO1(1'b0)
    ) u_soc (
        .clk(clk_i),
        .rst_n(reset_n_i),

        .DDR_AXI_AWID(ddr_axi_awid_o),
        .DDR_AXI_AWADDR(ddr_axi_awaddr_o),
        .DDR_AXI_AWLEN(ddr_axi_awlen_o),
        .DDR_AXI_AWSIZE(ddr_axi_awsize_o),
        .DDR_AXI_AWBURST(ddr_axi_awburst_o),
        .DDR_AXI_AWLOCK(ddr_axi_awlock_o),
        .DDR_AXI_AWCACHE(ddr_axi_awcache_o),
        .DDR_AXI_AWPROT(ddr_axi_awprot_o),
        .DDR_AXI_AWQOS(ddr_axi_awqos_o),
        .DDR_AXI_AWVALID(ddr_axi_awvalid_o),
        .DDR_AXI_AWREADY(ddr_axi_awready_i),
        .DDR_AXI_WDATA(ddr_axi_wdata_o),
        .DDR_AXI_WSTRB(ddr_axi_wstrb_o),
        .DDR_AXI_WLAST(ddr_axi_wlast_o),
        .DDR_AXI_WVALID(ddr_axi_wvalid_o),
        .DDR_AXI_WREADY(ddr_axi_wready_i),
        .DDR_AXI_BID(ddr_axi_bid_i),
        .DDR_AXI_BRESP(ddr_axi_bresp_i),
        .DDR_AXI_BVALID(ddr_axi_bvalid_i),
        .DDR_AXI_BREADY(ddr_axi_bready_o),
        .DDR_AXI_ARID(ddr_axi_arid_o),
        .DDR_AXI_ARADDR(ddr_axi_araddr_o),
        .DDR_AXI_ARLEN(ddr_axi_arlen_o),
        .DDR_AXI_ARSIZE(ddr_axi_arsize_o),
        .DDR_AXI_ARBURST(ddr_axi_arburst_o),
        .DDR_AXI_ARLOCK(ddr_axi_arlock_o),
        .DDR_AXI_ARCACHE(ddr_axi_arcache_o),
        .DDR_AXI_ARPROT(ddr_axi_arprot_o),
        .DDR_AXI_ARQOS(ddr_axi_arqos_o),
        .DDR_AXI_ARVALID(ddr_axi_arvalid_o),
        .DDR_AXI_ARREADY(ddr_axi_arready_i),
        .DDR_AXI_RID(ddr_axi_rid_i),
        .DDR_AXI_RDATA(ddr_axi_rdata_i),
        .DDR_AXI_RRESP(ddr_axi_rresp_i),
        .DDR_AXI_RLAST(ddr_axi_rlast_i),
        .DDR_AXI_RVALID(ddr_axi_rvalid_i),
        .DDR_AXI_RREADY(ddr_axi_rready_o),

        .NPU_DMA_AXI_AWID(dma_awid),
        .NPU_DMA_AXI_AWADDR({24'd0, dma_awaddr}),
        .NPU_DMA_AXI_AWLEN(dma_awlen),
        .NPU_DMA_AXI_AWSIZE(dma_awsize),
        .NPU_DMA_AXI_AWBURST(dma_awburst),
        .NPU_DMA_AXI_AWLOCK(dma_awlock),
        .NPU_DMA_AXI_AWCACHE(dma_awcache),
        .NPU_DMA_AXI_AWPROT(dma_awprot),
        .NPU_DMA_AXI_AWQOS(dma_awqos),
        .NPU_DMA_AXI_AWVALID(dma_awvalid),
        .NPU_DMA_AXI_AWREADY(dma_awready),
        .NPU_DMA_AXI_WDATA(dma_wdata),
        .NPU_DMA_AXI_WSTRB(dma_wstrb),
        .NPU_DMA_AXI_WLAST(dma_wlast),
        .NPU_DMA_AXI_WVALID(dma_wvalid),
        .NPU_DMA_AXI_WREADY(dma_wready),
        .NPU_DMA_AXI_BID(dma_bid),
        .NPU_DMA_AXI_BRESP(dma_bresp),
        .NPU_DMA_AXI_BVALID(dma_bvalid),
        .NPU_DMA_AXI_BREADY(dma_bready),
        .NPU_DMA_AXI_ARID(dma_arid),
        .NPU_DMA_AXI_ARADDR({24'd0, dma_araddr}),
        .NPU_DMA_AXI_ARLEN(dma_arlen),
        .NPU_DMA_AXI_ARSIZE(dma_arsize),
        .NPU_DMA_AXI_ARBURST(dma_arburst),
        .NPU_DMA_AXI_ARLOCK(dma_arlock),
        .NPU_DMA_AXI_ARCACHE(dma_arcache),
        .NPU_DMA_AXI_ARPROT(dma_arprot),
        .NPU_DMA_AXI_ARQOS(dma_arqos),
        .NPU_DMA_AXI_ARVALID(dma_arvalid),
        .NPU_DMA_AXI_ARREADY(dma_arready),
        .NPU_DMA_AXI_RID(dma_rid),
        .NPU_DMA_AXI_RDATA(dma_rdata),
        .NPU_DMA_AXI_RRESP(dma_rresp),
        .NPU_DMA_AXI_RLAST(dma_rlast),
        .NPU_DMA_AXI_RVALID(dma_rvalid),
        .NPU_DMA_AXI_RREADY(dma_rready),

        .NPU_CTRL_AXI_AWID(ctrl_awid),
        .NPU_CTRL_AXI_AWADDR(ctrl_awaddr),
        .NPU_CTRL_AXI_AWLEN(ctrl_awlen),
        .NPU_CTRL_AXI_AWSIZE(ctrl_awsize),
        .NPU_CTRL_AXI_AWBURST(ctrl_awburst),
        .NPU_CTRL_AXI_AWLOCK(ctrl_awlock),
        .NPU_CTRL_AXI_AWCACHE(ctrl_awcache),
        .NPU_CTRL_AXI_AWPROT(ctrl_awprot),
        .NPU_CTRL_AXI_AWQOS(ctrl_awqos),
        .NPU_CTRL_AXI_AWVALID(ctrl_awvalid),
        .NPU_CTRL_AXI_AWREADY(ctrl_awready),
        .NPU_CTRL_AXI_WDATA(ctrl_wdata),
        .NPU_CTRL_AXI_WSTRB(ctrl_wstrb),
        .NPU_CTRL_AXI_WLAST(ctrl_wlast),
        .NPU_CTRL_AXI_WVALID(ctrl_wvalid),
        .NPU_CTRL_AXI_WREADY(ctrl_wready),
        .NPU_CTRL_AXI_BID(ctrl_bid),
        .NPU_CTRL_AXI_BRESP(ctrl_bresp),
        .NPU_CTRL_AXI_BVALID(ctrl_bvalid),
        .NPU_CTRL_AXI_BREADY(ctrl_bready),
        .NPU_CTRL_AXI_ARID(ctrl_arid),
        .NPU_CTRL_AXI_ARADDR(ctrl_araddr),
        .NPU_CTRL_AXI_ARLEN(ctrl_arlen),
        .NPU_CTRL_AXI_ARSIZE(ctrl_arsize),
        .NPU_CTRL_AXI_ARBURST(ctrl_arburst),
        .NPU_CTRL_AXI_ARLOCK(ctrl_arlock),
        .NPU_CTRL_AXI_ARCACHE(ctrl_arcache),
        .NPU_CTRL_AXI_ARPROT(ctrl_arprot),
        .NPU_CTRL_AXI_ARQOS(ctrl_arqos),
        .NPU_CTRL_AXI_ARVALID(ctrl_arvalid),
        .NPU_CTRL_AXI_ARREADY(ctrl_arready),
        .NPU_CTRL_AXI_RID(ctrl_rid),
        .NPU_CTRL_AXI_RDATA(ctrl_rdata),
        .NPU_CTRL_AXI_RRESP(ctrl_rresp),
        .NPU_CTRL_AXI_RLAST(ctrl_rlast),
        .NPU_CTRL_AXI_RVALID(ctrl_rvalid),
        .NPU_CTRL_AXI_RREADY(ctrl_rready),

        .uart0_rxd_i(uart0_rxd_i),
        .uart0_txd_o(uart0_txd_o),
        .gpio0_in_i(32'd0),
        .gpio0_out_o(unused_gpio0_out),
        .gpio0_dir_o(unused_gpio0_dir),
        .gpio1_in_i(32'd0),
        .gpio1_out_o(unused_gpio1_out),
        .gpio1_dir_o(unused_gpio1_dir),
        .npu_irq_i(npu_irq_o),
        .low_speed_clk_i(low_speed_clk_i)
    );

    npu_soc_write_adapter #(
        .ADDR_WIDTH(64),
        .ID_WIDTH(8)
    ) u_npu_write_adapter (
        .clk_i(clk_i),
        .reset_n_i(reset_n_i),
        .s_axi_awid_i(ctrl_awid),
        .s_axi_awaddr_i(ctrl_awaddr),
        .s_axi_awlen_i(ctrl_awlen),
        .s_axi_awsize_i(ctrl_awsize),
        .s_axi_awburst_i(ctrl_awburst),
        .s_axi_awlock_i(ctrl_awlock),
        .s_axi_awcache_i(ctrl_awcache),
        .s_axi_awprot_i(ctrl_awprot),
        .s_axi_awqos_i(ctrl_awqos),
        .s_axi_awvalid_i(ctrl_awvalid),
        .s_axi_awready_o(ctrl_awready),
        .s_axi_wdata_i(ctrl_wdata),
        .s_axi_wstrb_i(ctrl_wstrb),
        .s_axi_wlast_i(ctrl_wlast),
        .s_axi_wvalid_i(ctrl_wvalid),
        .s_axi_wready_o(ctrl_wready),
        .s_axi_bid_o(ctrl_bid),
        .s_axi_bresp_o(ctrl_bresp),
        .s_axi_bvalid_o(ctrl_bvalid),
        .s_axi_bready_i(ctrl_bready),
        .m_axi_awid_o(npu_awid),
        .m_axi_awaddr_o(npu_awaddr),
        .m_axi_awlen_o(npu_awlen),
        .m_axi_awsize_o(npu_awsize),
        .m_axi_awburst_o(npu_awburst),
        .m_axi_awlock_o(npu_awlock),
        .m_axi_awcache_o(npu_awcache),
        .m_axi_awprot_o(npu_awprot),
        .m_axi_awqos_o(npu_awqos),
        .m_axi_awvalid_o(npu_awvalid),
        .m_axi_awready_i(npu_awready),
        .m_axi_wdata_o(npu_wdata),
        .m_axi_wstrb_o(npu_wstrb),
        .m_axi_wlast_o(npu_wlast),
        .m_axi_wvalid_o(npu_wvalid),
        .m_axi_wready_i(npu_wready),
        .m_axi_bid_i(npu_bid),
        .m_axi_bresp_i(npu_bresp),
        .m_axi_bvalid_i(npu_bvalid),
        .m_axi_bready_o(npu_bready)
    );

    npu_single_core_top #(
        .L1_BYTES(NPU_L1_BYTES),
        .MATRIX_SCALAR_ENABLE(NPU_MATRIX_SCALAR_ENABLE),
        .MATRIX_W4A8_ONLY(NPU_MATRIX_W4A8_ONLY),
        .MATRIX_MQR1_REQUANT_ENABLE(NPU_MATRIX_MQR1_REQUANT_ENABLE),
        .COMPLEX_GENERIC_SUM_STREAMS(NPU_COMPLEX_GENERIC_SUM_STREAMS),
        .COMPLEX_GENERIC_SOFTMAX_STAT(NPU_COMPLEX_GENERIC_SOFTMAX_STAT),
        .COMPLEX_FP16_MIXED_PIPELINE(NPU_COMPLEX_FP16_MIXED_PIPELINE),
        .COMPLEX_MIXED_FMA_STREAM(NPU_COMPLEX_MIXED_FMA_STREAM),
        .COMPLEX_LEGACY_SLOW_CONTROLLER(
            NPU_COMPLEX_LEGACY_SLOW_CONTROLLER),
        .COMPLEX_QWEN_NORM_ONLY_CONTROLLER(
            NPU_COMPLEX_QWEN_NORM_ONLY_CONTROLLER),
        .COMPLEX_RMS_A8_CACHE_DEPTH(
            NPU_COMPLEX_RMS_A8_CACHE_DEPTH),
        .DESC_CACHE_ENTRIES(NPU_DESC_CACHE_ENTRIES),
        .DESC_CONTEXT_W(NPU_DESC_CONTEXT_W),
        .VECTOR_ENABLE(NPU_VECTOR_ENABLE),
        .MIF_READ_OUTSTANDING(NPU_MIF_READ_OUTSTANDING),
        .MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS(
            NPU_MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS)
    ) u_npu (
        .core_clk_i(clk_i),
        .noc_clk_i(clk_i),
        .reset_n(reset_n_i),
        .s_axis_eth_rx_tdata_i(eth_dma_axis_tdata),
        .s_axis_eth_rx_tkeep_i(eth_dma_axis_tkeep),
        .s_axis_eth_rx_tlast_i(eth_dma_axis_tlast),
        .s_axis_eth_rx_tvalid_i(eth_dma_axis_tvalid),
        .s_axis_eth_rx_tready_o(eth_dma_axis_tready),
        .external_axis_dma_start_i(eth_dma_start),
        .external_axis_dma_dst_addr_i(eth_dma_dst_addr),
        .external_axis_dma_byte_count_i(eth_dma_byte_count),
        .external_axis_dma_ready_o(eth_dma_ready),
        .external_axis_dma_active_o(eth_dma_active),
        .external_axis_dma_done_o(eth_dma_done),
        .external_axis_dma_protocol_error_o(eth_dma_protocol_error),
        .external_axis_dma_bus_error_o(eth_dma_bus_error),
        .external_axis_dma_bus_error_status_o(eth_dma_bus_error_status),
        .external_axis_dma_fault_addr_o(eth_dma_fault_addr),
        .dvfs_prepare_req_i(1'b0),
        .dvfs_prepare_ack_o(unused_dvfs_prepare_ack),
        .soft_reset_req_i(1'b0),
        .soft_reset_done_o(unused_soft_reset_done),
        .power_down_req_i(1'b0),
        .power_down_ack_o(unused_power_down_ack),
        .accept_new_cmd_o(npu_accept_new_cmd_o),
        .core_idle_o(npu_core_idle_o),
        .module_clk_active_o(unused_module_clk_active),
        .wdt_reset_req_o(npu_wdt_reset_req_o),
        .irq_done_o(npu_irq_done),
        .irq_exception_o(npu_irq_exception),
        .irq_error_o(npu_irq_error),
        .matrix_compute_window_cycles_o(npu_matrix_compute_window_cycles),
        .matrix_active_step_cycles_o(npu_matrix_active_step_cycles),
        .matrix_active_pe_slots_o(npu_matrix_active_pe_slots),
        .matrix_available_pe_slots_o(npu_matrix_available_pe_slots),

        .s_axi_awid_i(npu_awid),
        .s_axi_awaddr_i(npu_awaddr[23:0]),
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
        .s_axi_arid_i(ctrl_arid),
        .s_axi_araddr_i(ctrl_araddr[23:0]),
        .s_axi_arlen_i(ctrl_arlen),
        .s_axi_arsize_i(ctrl_arsize),
        .s_axi_arburst_i(ctrl_arburst),
        .s_axi_arlock_i(ctrl_arlock),
        .s_axi_arcache_i(ctrl_arcache),
        .s_axi_arprot_i(ctrl_arprot),
        .s_axi_arqos_i(ctrl_arqos),
        .s_axi_arvalid_i(ctrl_arvalid),
        .s_axi_arready_o(ctrl_arready),
        .s_axi_rid_o(ctrl_rid),
        .s_axi_rdata_o(ctrl_rdata),
        .s_axi_rresp_o(ctrl_rresp),
        .s_axi_rlast_o(ctrl_rlast),
        .s_axi_rvalid_o(ctrl_rvalid),
        .s_axi_rready_i(ctrl_rready),

        .m_axi_awid_o(dma_awid),
        .m_axi_awaddr_o(dma_awaddr),
        .m_axi_awlen_o(dma_awlen),
        .m_axi_awsize_o(dma_awsize),
        .m_axi_awburst_o(dma_awburst),
        .m_axi_awlock_o(dma_awlock),
        .m_axi_awcache_o(dma_awcache),
        .m_axi_awprot_o(dma_awprot),
        .m_axi_awqos_o(dma_awqos),
        .m_axi_awvalid_o(dma_awvalid),
        .m_axi_awready_i(dma_awready),
        .m_axi_wdata_o(dma_wdata),
        .m_axi_wstrb_o(dma_wstrb),
        .m_axi_wlast_o(dma_wlast),
        .m_axi_wvalid_o(dma_wvalid),
        .m_axi_wready_i(dma_wready),
        .m_axi_bid_i(dma_bid),
        .m_axi_bresp_i(dma_bresp),
        .m_axi_bvalid_i(dma_bvalid),
        .m_axi_bready_o(dma_bready),
        .m_axi_arid_o(dma_arid),
        .m_axi_araddr_o(dma_araddr),
        .m_axi_arlen_o(dma_arlen),
        .m_axi_arsize_o(dma_arsize),
        .m_axi_arburst_o(dma_arburst),
        .m_axi_arlock_o(dma_arlock),
        .m_axi_arcache_o(dma_arcache),
        .m_axi_arprot_o(dma_arprot),
        .m_axi_arqos_o(dma_arqos),
        .m_axi_arvalid_o(dma_arvalid),
        .m_axi_arready_i(dma_arready),
        .m_axi_rid_i(dma_rid),
        .m_axi_rdata_i(dma_rdata),
        .m_axi_rresp_i(dma_rresp),
        .m_axi_rlast_i(dma_rlast),
        .m_axi_rvalid_i(dma_rvalid),
        .m_axi_rready_o(dma_rready)
    );

endmodule
