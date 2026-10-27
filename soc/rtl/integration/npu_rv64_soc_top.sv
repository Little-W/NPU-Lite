`timescale 1ns/1ps

// Alkaid RV64 SoC shell integrated with the repository's canonical NPU top.
// A write-only adapter preserves ordinary NPU transactions and converts the
// command alias registers into the FIXED2 burst required by CMD_DATA.
module npu_rv64_soc_top #(
  // VU13P 统一共享阵列：128 个 PE；窄配置仍可由实例参数显式选择。
  parameter int unsigned NPU_MATRIX_PHYSICAL_PE_COUNT = 128,
  parameter int unsigned NPU_MATRIX_L1_DATA_W = 4096,
  parameter int unsigned NPU_L1_BANKS = 64,
  parameter int unsigned NPU_AXI_DATA_WIDTH = 256,
  parameter int unsigned SYSTEM_AXI_DATA_WIDTH = 256,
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
    parameter logic [63:0] DDR_SIZE_BYTES = 64'd16 * 1024 * 1024 * 1024,
    parameter bit DDR_SIM_ENABLE_TIMING = 1'b1,
    parameter int unsigned DDR_SIM_T_CCD = 1,
    parameter bit INIT_ITCM = 1'b0,
    parameter string ITCM_INIT_FILE = "main_itcm.mem",
    parameter bit INIT_DTCM = 1'b0,
    parameter string DTCM_INIT_FILE = "main_dtcm.mem",
    // VU13P：2 MiB、16 bank，512 个 RAMB36；存储数组不使用 LUTRAM。
    parameter int unsigned NPU_L1_BYTES = 2 * 1024 * 1024,
    // Expose the NPU MIF read ring at the SoC boundary.  The default keeps
    // the legacy eight-burst implementation; DDR-tuned simulations may
    // increase it to hide longer first-beat latency.
    parameter int unsigned NPU_MIF_READ_OUTSTANDING = 8,
    parameter int unsigned NPU_MIF_DMA_WINDOW_WHILE_PROGRAM_WAITS = 4,
    // The Qwen/LLM SoC profile emits Direct Array and MQR4 matrix work. Keep
    // the generic scalar GEMM fallback selectable for other models, but omit
    // it from the FPGA-oriented default to save fabric area.
    parameter bit NPU_MATRIX_SCALAR_ENABLE = 1'b0,
    // Matrix 也承担通用 INT16 widening 等计算，不能只看主 GEMM 的 W4A8 精度。
    parameter bit NPU_MATRIX_W4A8_ONLY = 1'b0,
    // The current Qwen image still has Direct GEMM commands with MQR1/MQR2/MQR3
    // epilogues alongside its MQR4 graph, so retain this datapath by default.
    // It may be disabled only for packages proven to contain no such command.
    parameter bit NPU_MATRIX_MQR1_REQUANT_ENABLE = 1'b1,
    // 高精度参考使用 FP32_SUM 的配对/八路交错归约，不能裁掉该通路。
    parameter int NPU_COMPLEX_ONLINE_LANES=8,
    parameter bit NPU_COMPLEX_GENERIC_SUM_STREAMS = 1'b1,
    // VU13P 默认保留通用 Complex 指令能力；不能根据某个模型的 opcode 名称裁剪。
    parameter bit NPU_COMPLEX_GENERIC_SOFTMAX_STAT = 1'b1,
    parameter bit NPU_COMPLEX_FP16_MIXED_PIPELINE = 1'b1,
    // I2F/F2I 也复用 mixed stream；即使程序没有显式 MIXED_FMA，转换指令仍需要它。
    parameter bit NPU_COMPLEX_MIXED_FMA_STREAM = 1'b1,
    // FP32 分片 RMSNorm 与 raw SiLU 使用共享数学 sequencer。
    // 默认保留通用精度合同；裁剪配置必须由部署包证明这些指令不可达。
    parameter bit NPU_COMPLEX_LEGACY_SLOW_CONTROLLER = 1'b1,
    parameter bit NPU_COMPLEX_QWEN_NORM_ONLY_CONTROLLER = 1'b0,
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
    output logic [9-1:0]  ddr_axi_awid_o,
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
    output logic [SYSTEM_AXI_DATA_WIDTH-1:0] ddr_axi_wdata_o,
    output logic [SYSTEM_AXI_DATA_WIDTH/8-1:0]  ddr_axi_wstrb_o,
    output logic        ddr_axi_wlast_o,
    output logic        ddr_axi_wvalid_o,
    input  logic        ddr_axi_wready_i,
    input  logic [9-1:0]  ddr_axi_bid_i,
    input  logic [1:0]  ddr_axi_bresp_i,
    input  logic        ddr_axi_bvalid_i,
    output logic        ddr_axi_bready_o,
    output logic [9-1:0]  ddr_axi_arid_o,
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
    input  logic [9-1:0]  ddr_axi_rid_i,
    input  logic [SYSTEM_AXI_DATA_WIDTH-1:0] ddr_axi_rdata_i,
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
    logic [NPU_AXI_DATA_WIDTH-1:0] dma_wdata;
    logic [NPU_AXI_DATA_WIDTH/8-1:0]  dma_wstrb;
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
    logic [NPU_AXI_DATA_WIDTH-1:0] dma_rdata;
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

    logic [2-1:0] cpu_ddr_awid;
    logic [64-1:0] cpu_ddr_awaddr;
    logic [8-1:0] cpu_ddr_awlen;
    logic [3-1:0] cpu_ddr_awsize;
    logic [2-1:0] cpu_ddr_awburst;
    logic [1-1:0] cpu_ddr_awlock;
    logic [4-1:0] cpu_ddr_awcache;
    logic [3-1:0] cpu_ddr_awprot;
    logic [4-1:0] cpu_ddr_awqos;
    logic [1-1:0] cpu_ddr_awvalid;
    logic [1-1:0] cpu_ddr_awready;
    logic [64-1:0] cpu_ddr_wdata;
    logic [64/8-1:0] cpu_ddr_wstrb;
    logic [1-1:0] cpu_ddr_wlast;
    logic [1-1:0] cpu_ddr_wvalid;
    logic [1-1:0] cpu_ddr_wready;
    logic [2-1:0] cpu_ddr_bid;
    logic [2-1:0] cpu_ddr_bresp;
    logic [1-1:0] cpu_ddr_bvalid;
    logic [1-1:0] cpu_ddr_bready;
    logic [2-1:0] cpu_ddr_arid;
    logic [64-1:0] cpu_ddr_araddr;
    logic [8-1:0] cpu_ddr_arlen;
    logic [3-1:0] cpu_ddr_arsize;
    logic [2-1:0] cpu_ddr_arburst;
    logic [1-1:0] cpu_ddr_arlock;
    logic [4-1:0] cpu_ddr_arcache;
    logic [3-1:0] cpu_ddr_arprot;
    logic [4-1:0] cpu_ddr_arqos;
    logic [1-1:0] cpu_ddr_arvalid;
    logic [1-1:0] cpu_ddr_arready;
    logic [2-1:0] cpu_ddr_rid;
    logic [64-1:0] cpu_ddr_rdata;
    logic [2-1:0] cpu_ddr_rresp;
    logic [1-1:0] cpu_ddr_rlast;
    logic [1-1:0] cpu_ddr_rvalid;
    logic [1-1:0] cpu_ddr_rready;
    logic [8-1:0] compat_awid;
    logic [64-1:0] compat_awaddr;
    logic [8-1:0] compat_awlen;
    logic [3-1:0] compat_awsize;
    logic [2-1:0] compat_awburst;
    logic [1-1:0] compat_awlock;
    logic [4-1:0] compat_awcache;
    logic [3-1:0] compat_awprot;
    logic [4-1:0] compat_awqos;
    logic [1-1:0] compat_awvalid;
    logic [1-1:0] compat_awready;
    logic [64-1:0] compat_wdata;
    logic [64/8-1:0] compat_wstrb;
    logic [1-1:0] compat_wlast;
    logic [1-1:0] compat_wvalid;
    logic [1-1:0] compat_wready;
    logic [8-1:0] compat_bid;
    logic [2-1:0] compat_bresp;
    logic [1-1:0] compat_bvalid;
    logic [1-1:0] compat_bready;
    logic [8-1:0] compat_arid;
    logic [64-1:0] compat_araddr;
    logic [8-1:0] compat_arlen;
    logic [3-1:0] compat_arsize;
    logic [2-1:0] compat_arburst;
    logic [1-1:0] compat_arlock;
    logic [4-1:0] compat_arcache;
    logic [3-1:0] compat_arprot;
    logic [4-1:0] compat_arqos;
    logic [1-1:0] compat_arvalid;
    logic [1-1:0] compat_arready;
    logic [8-1:0] compat_rid;
    logic [64-1:0] compat_rdata;
    logic [2-1:0] compat_rresp;
    logic [1-1:0] compat_rlast;
    logic [1-1:0] compat_rvalid;
    logic [1-1:0] compat_rready;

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
        .ENABLE_DDR_SIM(1'b0),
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
        .ENABLE_EXTERNAL_DDR(ENABLE_DDR_SIM || ENABLE_EXTERNAL_DDR),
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

        .DDR_AXI_AWID(cpu_ddr_awid),
        .DDR_AXI_AWADDR(cpu_ddr_awaddr),
        .DDR_AXI_AWLEN(cpu_ddr_awlen),
        .DDR_AXI_AWSIZE(cpu_ddr_awsize),
        .DDR_AXI_AWBURST(cpu_ddr_awburst),
        .DDR_AXI_AWLOCK(cpu_ddr_awlock),
        .DDR_AXI_AWCACHE(cpu_ddr_awcache),
        .DDR_AXI_AWPROT(cpu_ddr_awprot),
        .DDR_AXI_AWQOS(cpu_ddr_awqos),
        .DDR_AXI_AWVALID(cpu_ddr_awvalid),
        .DDR_AXI_AWREADY(cpu_ddr_awready),
        .DDR_AXI_WDATA(cpu_ddr_wdata),
        .DDR_AXI_WSTRB(cpu_ddr_wstrb),
        .DDR_AXI_WLAST(cpu_ddr_wlast),
        .DDR_AXI_WVALID(cpu_ddr_wvalid),
        .DDR_AXI_WREADY(cpu_ddr_wready),
        .DDR_AXI_BID(cpu_ddr_bid),
        .DDR_AXI_BRESP(cpu_ddr_bresp),
        .DDR_AXI_BVALID(cpu_ddr_bvalid),
        .DDR_AXI_BREADY(cpu_ddr_bready),
        .DDR_AXI_ARID(cpu_ddr_arid),
        .DDR_AXI_ARADDR(cpu_ddr_araddr),
        .DDR_AXI_ARLEN(cpu_ddr_arlen),
        .DDR_AXI_ARSIZE(cpu_ddr_arsize),
        .DDR_AXI_ARBURST(cpu_ddr_arburst),
        .DDR_AXI_ARLOCK(cpu_ddr_arlock),
        .DDR_AXI_ARCACHE(cpu_ddr_arcache),
        .DDR_AXI_ARPROT(cpu_ddr_arprot),
        .DDR_AXI_ARQOS(cpu_ddr_arqos),
        .DDR_AXI_ARVALID(cpu_ddr_arvalid),
        .DDR_AXI_ARREADY(cpu_ddr_arready),
        .DDR_AXI_RID(cpu_ddr_rid),
        .DDR_AXI_RDATA(cpu_ddr_rdata),
        .DDR_AXI_RRESP(cpu_ddr_rresp),
        .DDR_AXI_RLAST(cpu_ddr_rlast),
        .DDR_AXI_RVALID(cpu_ddr_rvalid),
        .DDR_AXI_RREADY(cpu_ddr_rready),

        .NPU_DMA_AXI_AWID(compat_awid),
        .NPU_DMA_AXI_AWADDR(compat_awaddr),
        .NPU_DMA_AXI_AWLEN(compat_awlen),
        .NPU_DMA_AXI_AWSIZE(compat_awsize),
        .NPU_DMA_AXI_AWBURST(compat_awburst),
        .NPU_DMA_AXI_AWLOCK(compat_awlock),
        .NPU_DMA_AXI_AWCACHE(compat_awcache),
        .NPU_DMA_AXI_AWPROT(compat_awprot),
        .NPU_DMA_AXI_AWQOS(compat_awqos),
        .NPU_DMA_AXI_AWVALID(compat_awvalid),
        .NPU_DMA_AXI_AWREADY(compat_awready),
        .NPU_DMA_AXI_WDATA(compat_wdata),
        .NPU_DMA_AXI_WSTRB(compat_wstrb),
        .NPU_DMA_AXI_WLAST(compat_wlast),
        .NPU_DMA_AXI_WVALID(compat_wvalid),
        .NPU_DMA_AXI_WREADY(compat_wready),
        .NPU_DMA_AXI_BID(compat_bid),
        .NPU_DMA_AXI_BRESP(compat_bresp),
        .NPU_DMA_AXI_BVALID(compat_bvalid),
        .NPU_DMA_AXI_BREADY(compat_bready),
        .NPU_DMA_AXI_ARID(compat_arid),
        .NPU_DMA_AXI_ARADDR(compat_araddr),
        .NPU_DMA_AXI_ARLEN(compat_arlen),
        .NPU_DMA_AXI_ARSIZE(compat_arsize),
        .NPU_DMA_AXI_ARBURST(compat_arburst),
        .NPU_DMA_AXI_ARLOCK(compat_arlock),
        .NPU_DMA_AXI_ARCACHE(compat_arcache),
        .NPU_DMA_AXI_ARPROT(compat_arprot),
        .NPU_DMA_AXI_ARQOS(compat_arqos),
        .NPU_DMA_AXI_ARVALID(compat_arvalid),
        .NPU_DMA_AXI_ARREADY(compat_arready),
        .NPU_DMA_AXI_RID(compat_rid),
        .NPU_DMA_AXI_RDATA(compat_rdata),
        .NPU_DMA_AXI_RRESP(compat_rresp),
        .NPU_DMA_AXI_RLAST(compat_rlast),
        .NPU_DMA_AXI_RVALID(compat_rvalid),
        .NPU_DMA_AXI_RREADY(compat_rready),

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
        .AXI_M_DATA_W(NPU_AXI_DATA_WIDTH),
    .MATRIX_PHYSICAL_PE_COUNT(NPU_MATRIX_PHYSICAL_PE_COUNT),
    .MATRIX_L1_DATA_W(NPU_MATRIX_L1_DATA_W),.L1_BANKS(NPU_L1_BANKS),
        .L1_BYTES(NPU_L1_BYTES),
        .MATRIX_SCALAR_ENABLE(NPU_MATRIX_SCALAR_ENABLE),
        .MATRIX_W4A8_ONLY(NPU_MATRIX_W4A8_ONLY),
        .MATRIX_MQR1_REQUANT_ENABLE(NPU_MATRIX_MQR1_REQUANT_ENABLE),
        .COMPLEX_ONLINE_LANES(NPU_COMPLEX_ONLINE_LANES),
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

    npu_soc_memory_fabric #(
      .NPU_DATA_W(NPU_AXI_DATA_WIDTH),.SYSTEM_DATA_W(SYSTEM_AXI_DATA_WIDTH),
      .ENABLE_DDR_SIM(ENABLE_DDR_SIM),.ENABLE_EXTERNAL_DDR(ENABLE_EXTERNAL_DDR),
      .DDR_BASE_ADDR(DDR_BASE_ADDR),.DDR_SIZE_BYTES(DDR_SIZE_BYTES),
      .DDR_SIM_ENABLE_TIMING(DDR_SIM_ENABLE_TIMING),.DDR_SIM_T_CCD(DDR_SIM_T_CCD)
    ) u_memory_fabric(.clk_i,.reset_n(reset_n_i),
      .npu_awid(dma_awid),
      .npu_awaddr({24'd0, dma_awaddr}),
      .npu_awlen(dma_awlen),
      .npu_awsize(dma_awsize),
      .npu_awburst(dma_awburst),
      .npu_awlock(dma_awlock),
      .npu_awcache(dma_awcache),
      .npu_awprot(dma_awprot),
      .npu_awqos(dma_awqos),
      .npu_awvalid(dma_awvalid),
      .npu_awready(dma_awready),
      .npu_wdata(dma_wdata),
      .npu_wstrb(dma_wstrb),
      .npu_wlast(dma_wlast),
      .npu_wvalid(dma_wvalid),
      .npu_wready(dma_wready),
      .npu_bid(dma_bid),
      .npu_bresp(dma_bresp),
      .npu_bvalid(dma_bvalid),
      .npu_bready(dma_bready),
      .npu_arid(dma_arid),
      .npu_araddr({24'd0, dma_araddr}),
      .npu_arlen(dma_arlen),
      .npu_arsize(dma_arsize),
      .npu_arburst(dma_arburst),
      .npu_arlock(dma_arlock),
      .npu_arcache(dma_arcache),
      .npu_arprot(dma_arprot),
      .npu_arqos(dma_arqos),
      .npu_arvalid(dma_arvalid),
      .npu_arready(dma_arready),
      .npu_rid(dma_rid),
      .npu_rdata(dma_rdata),
      .npu_rresp(dma_rresp),
      .npu_rlast(dma_rlast),
      .npu_rvalid(dma_rvalid),
      .npu_rready(dma_rready),
      .cpu_awid(cpu_ddr_awid),
      .cpu_awaddr(cpu_ddr_awaddr),
      .cpu_awlen(cpu_ddr_awlen),
      .cpu_awsize(cpu_ddr_awsize),
      .cpu_awburst(cpu_ddr_awburst),
      .cpu_awlock(cpu_ddr_awlock),
      .cpu_awcache(cpu_ddr_awcache),
      .cpu_awprot(cpu_ddr_awprot),
      .cpu_awqos(cpu_ddr_awqos),
      .cpu_awvalid(cpu_ddr_awvalid),
      .cpu_awready(cpu_ddr_awready),
      .cpu_wdata(cpu_ddr_wdata),
      .cpu_wstrb(cpu_ddr_wstrb),
      .cpu_wlast(cpu_ddr_wlast),
      .cpu_wvalid(cpu_ddr_wvalid),
      .cpu_wready(cpu_ddr_wready),
      .cpu_bid(cpu_ddr_bid),
      .cpu_bresp(cpu_ddr_bresp),
      .cpu_bvalid(cpu_ddr_bvalid),
      .cpu_bready(cpu_ddr_bready),
      .cpu_arid(cpu_ddr_arid),
      .cpu_araddr(cpu_ddr_araddr),
      .cpu_arlen(cpu_ddr_arlen),
      .cpu_arsize(cpu_ddr_arsize),
      .cpu_arburst(cpu_ddr_arburst),
      .cpu_arlock(cpu_ddr_arlock),
      .cpu_arcache(cpu_ddr_arcache),
      .cpu_arprot(cpu_ddr_arprot),
      .cpu_arqos(cpu_ddr_arqos),
      .cpu_arvalid(cpu_ddr_arvalid),
      .cpu_arready(cpu_ddr_arready),
      .cpu_rid(cpu_ddr_rid),
      .cpu_rdata(cpu_ddr_rdata),
      .cpu_rresp(cpu_ddr_rresp),
      .cpu_rlast(cpu_ddr_rlast),
      .cpu_rvalid(cpu_ddr_rvalid),
      .cpu_rready(cpu_ddr_rready),
      .compat_awid(compat_awid),
      .compat_awaddr(compat_awaddr),
      .compat_awlen(compat_awlen),
      .compat_awsize(compat_awsize),
      .compat_awburst(compat_awburst),
      .compat_awlock(compat_awlock),
      .compat_awcache(compat_awcache),
      .compat_awprot(compat_awprot),
      .compat_awqos(compat_awqos),
      .compat_awvalid(compat_awvalid),
      .compat_awready(compat_awready),
      .compat_wdata(compat_wdata),
      .compat_wstrb(compat_wstrb),
      .compat_wlast(compat_wlast),
      .compat_wvalid(compat_wvalid),
      .compat_wready(compat_wready),
      .compat_bid(compat_bid),
      .compat_bresp(compat_bresp),
      .compat_bvalid(compat_bvalid),
      .compat_bready(compat_bready),
      .compat_arid(compat_arid),
      .compat_araddr(compat_araddr),
      .compat_arlen(compat_arlen),
      .compat_arsize(compat_arsize),
      .compat_arburst(compat_arburst),
      .compat_arlock(compat_arlock),
      .compat_arcache(compat_arcache),
      .compat_arprot(compat_arprot),
      .compat_arqos(compat_arqos),
      .compat_arvalid(compat_arvalid),
      .compat_arready(compat_arready),
      .compat_rid(compat_rid),
      .compat_rdata(compat_rdata),
      .compat_rresp(compat_rresp),
      .compat_rlast(compat_rlast),
      .compat_rvalid(compat_rvalid),
      .compat_rready(compat_rready),
      .ddr_awid(ddr_axi_awid_o),
      .ddr_awaddr(ddr_axi_awaddr_o),
      .ddr_awlen(ddr_axi_awlen_o),
      .ddr_awsize(ddr_axi_awsize_o),
      .ddr_awburst(ddr_axi_awburst_o),
      .ddr_awlock(ddr_axi_awlock_o),
      .ddr_awcache(ddr_axi_awcache_o),
      .ddr_awprot(ddr_axi_awprot_o),
      .ddr_awqos(ddr_axi_awqos_o),
      .ddr_awvalid(ddr_axi_awvalid_o),
      .ddr_awready(ddr_axi_awready_i),
      .ddr_wdata(ddr_axi_wdata_o),
      .ddr_wstrb(ddr_axi_wstrb_o),
      .ddr_wlast(ddr_axi_wlast_o),
      .ddr_wvalid(ddr_axi_wvalid_o),
      .ddr_wready(ddr_axi_wready_i),
      .ddr_bid(ddr_axi_bid_i),
      .ddr_bresp(ddr_axi_bresp_i),
      .ddr_bvalid(ddr_axi_bvalid_i),
      .ddr_bready(ddr_axi_bready_o),
      .ddr_arid(ddr_axi_arid_o),
      .ddr_araddr(ddr_axi_araddr_o),
      .ddr_arlen(ddr_axi_arlen_o),
      .ddr_arsize(ddr_axi_arsize_o),
      .ddr_arburst(ddr_axi_arburst_o),
      .ddr_arlock(ddr_axi_arlock_o),
      .ddr_arcache(ddr_axi_arcache_o),
      .ddr_arprot(ddr_axi_arprot_o),
      .ddr_arqos(ddr_axi_arqos_o),
      .ddr_arvalid(ddr_axi_arvalid_o),
      .ddr_arready(ddr_axi_arready_i),
      .ddr_rid(ddr_axi_rid_i),
      .ddr_rdata(ddr_axi_rdata_i),
      .ddr_rresp(ddr_axi_rresp_i),
      .ddr_rlast(ddr_axi_rlast_i),
      .ddr_rvalid(ddr_axi_rvalid_i),
      .ddr_rready(ddr_axi_rready_o)
    );

endmodule
