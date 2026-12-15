/*
 The MIT License (MIT)

 Copyright © 2025 Yusen Wang @yusen.w@qq.com

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
 */

`include "defines.svh"

// Alkaid 片上系统顶层
//
// 本模块将处理器核、片上存储、AXI-Lite 互连、APB 外设和中断控制器组合为一个单时钟域系统
// 外部缓存和乒乓缓冲由参数控制；RV64 NPU 默认配置启用两级缓存和一级边界缓冲。
// 缓存和缓冲只位于处理器核外部。
module alkaid_soc_top #(
    parameter bit ENABLE_RV64            = `IS_RV64,
    parameter int PIPELINE_STAGES        = `PIPELINE_STAGES,
    parameter bit ENABLE_ZBA             = `HAS_ZBA,
    parameter bit ENABLE_ZBB             = `HAS_ZBB,
    parameter bit ENABLE_ZBS             = `HAS_ZBS,
    parameter bit ENABLE_ZBC             = `HAS_ZBC,
    parameter bit ENABLE_C               = `HAS_C,
    parameter bit ENABLE_A               = `HAS_A,
    parameter bit ENABLE_MISALIGNED_DATA = `HAS_MISALIGNED_DATA,
    parameter bit ENABLE_LSU_HOT_CACHE   = `ENABLE_LSU_HOT_CACHE,
    parameter int LSU_HOT_CACHE_DEPTH    = `LSU_HOT_CACHE_DEPTH,
    parameter int LSU_HOT_CACHE_WAYS     = `LSU_HOT_CACHE_WAYS,
    // 在 crossbar 两侧插入完整 AXI4-Full FIFO；0 保持直通。
    parameter int AXI_PINGPONG_MASTER_STAGES = `AXI_PINGPONG_MASTER_STAGES,
    parameter int AXI_PINGPONG_SLAVE_STAGES  = `AXI_PINGPONG_SLAVE_STAGES,
    parameter bit ENABLE_NPU_AXI = `ENABLE_NPU_AXI,
    parameter logic [63:0] NPU_BASE_ADDR = 64'h0000_0000_9000_0000,
    parameter int unsigned NPU_ADDR_WIDTH = 24,
    // Sparse simulated external DDR occupies a high RV64 physical-address
    // window.  Its default 2 GiB aperture can be enlarged to 16 GiB without
    // allocating host memory; only written words are stored by the simulator.
    // The default starts at 64 GiB, leaving the complete 64--80 GiB maximum
    // range outside the existing low-address TCM/MMIO/NPU windows.
    parameter bit ENABLE_DDR_SIM = 1'b0,
    parameter logic [63:0] DDR_SIM_BASE_ADDR = 64'h0000_0010_0000_0000,
    parameter logic [63:0] DDR_SIM_SIZE_BYTES = 64'd2 * 1024 * 1024 * 1024,
    parameter bit DDR_SIM_ENABLE_TIMING = 1'b1,
    parameter int unsigned DDR_SIM_BANK_COUNT = 8,
    parameter int unsigned DDR_SIM_ROW_BYTES = 8192,
    parameter int unsigned DDR_SIM_T_RCD = 6,
    parameter int unsigned DDR_SIM_T_CL = 6,
    parameter int unsigned DDR_SIM_T_RP = 6,
    parameter int unsigned DDR_SIM_T_CCD = 2,
    parameter bit ENABLE_ICACHE          = `ENABLE_ICACHE,
    parameter int ICACHE_ENTRIES         = `ICACHE_ENTRIES,
    parameter int ICACHE_WAYS            = `ICACHE_WAYS,
    parameter int ICACHE_OUTSTANDING_DEPTH = `ICACHE_OUTSTANDING_DEPTH,
    parameter bit ICACHE_PREFETCH         = `ICACHE_PREFETCH,
    parameter bit ENABLE_DCACHE          = `ENABLE_DCACHE,
    parameter int DCACHE_ENTRIES         = `DCACHE_ENTRIES,
    parameter int DCACHE_WAYS            = `DCACHE_WAYS,
    parameter int DCACHE_OUTSTANDING_DEPTH = `DCACHE_OUTSTANDING_DEPTH,
    parameter bit DCACHE_PREFETCH        = `DCACHE_PREFETCH,
    parameter bit INIT_ITCM              = `INIT_ITCM,
    parameter string ITCM_INIT_FILE      = `ITCM_INIT_FILE,
    parameter bit INIT_DTCM              = `INIT_DTCM,
    parameter string DTCM_INIT_FILE      = `DTCM_INIT_FILE,
    parameter bit DTCM_REGISTER_RDATA    = `DTCM_REGISTER_RDATA,
    parameter int BPU_BHT_ENTRIES        = `BPU_BHT_ENTRIES,
    parameter bit ENABLE_BPU_LOOP_PRED   = `ENABLE_BPU_LOOP_PRED,
    parameter int BPU_LOOP_ENTRIES       = `BPU_LOOP_ENTRIES,
    parameter int BPU_LOOP_TAG_WIDTH     = `BPU_LOOP_TAG_WIDTH,
    parameter int BPU_LOOP_COUNT_WIDTH   = `BPU_LOOP_COUNT_WIDTH,
    parameter bit ENABLE_BPU_CORR_PRED   = `ENABLE_BPU_CORR_PRED,
    parameter int BPU_CORR_HISTORY_ENTRIES = `BPU_CORR_HISTORY_ENTRIES,
    parameter int BPU_CORR_HISTORY_BITS  = `BPU_CORR_HISTORY_BITS,
    parameter int BPU_CORR_PHT_ENTRIES   = `BPU_CORR_PHT_ENTRIES,
    parameter int BPU_JALR_ENTRIES       = `BPU_JALR_ENTRIES,
    parameter int BPU_RAS_DEPTH          = `BPU_RAS_DEPTH,
    parameter bit ENABLE_BPU_ENHANCED    = `ENABLE_BPU_ENHANCED,
    parameter bit ENABLE_BPU_TAGE        = `ENABLE_BPU_TAGE,
    parameter int BPU_BTB_SETS           = `BPU_BTB_SETS,
    parameter int BPU_GSHARE_ENTRIES     = `BPU_GSHARE_ENTRIES,
    parameter int BPU_GHR_BITS           = `BPU_GHR_BITS,
    parameter int BPU_ENH_RAS_DEPTH      = `BPU_ENH_RAS_DEPTH,
    parameter int BPU_TAGE_TABLES        = `BPU_TAGE_TABLES,
    parameter int BPU_TAGE_ENTRIES       = `BPU_TAGE_ENTRIES,
    parameter int BPU_TAGE_TAG_WIDTH     = `BPU_TAGE_TAG_WIDTH,
    parameter int BPU_TAGE_HIST0         = `BPU_TAGE_HIST0,
    parameter int BPU_TAGE_HIST1         = `BPU_TAGE_HIST1,
    parameter int BPU_TAGE_HIST2         = `BPU_TAGE_HIST2,
    parameter int BPU_TAGE_HIST3         = `BPU_TAGE_HIST3,
    parameter bit ENABLE_PERIP_TIMER     = `ENABLE_PERIP_TIMER,
    parameter bit ENABLE_PERIP_SPI       = `ENABLE_PERIP_SPI,
    parameter bit ENABLE_PERIP_I2C0      = `ENABLE_PERIP_I2C0,
    parameter bit ENABLE_PERIP_I2C1      = `ENABLE_PERIP_I2C1,
    parameter bit ENABLE_PERIP_UART0     = `ENABLE_PERIP_UART0,
    parameter bit ENABLE_PERIP_UART1     = `ENABLE_PERIP_UART1,
    parameter bit ENABLE_PERIP_GPIO0     = `ENABLE_PERIP_GPIO0,
    parameter bit ENABLE_PERIP_GPIO1     = `ENABLE_PERIP_GPIO1,
    // The general DMA occupies APB slot 8 and connects directly to fabric M3.
    parameter bit ENABLE_SOC_DMA         = 1'b0,
    // Export the decoded DDR window to a board-side MIG when set.
    parameter bit ENABLE_EXTERNAL_DDR    = 1'b0
) (
    input wire clk,
    input wire rst_n,

    // External NPU attachment.  Both interfaces carry 64-bit physical
    // addresses/data and 8-bit IDs; ENABLE_NPU_AXI requires an RV64 fabric.
    input  wire [7:0] NPU_DMA_AXI_AWID,
    input  wire [63:0] NPU_DMA_AXI_AWADDR,
    input  wire [7:0] NPU_DMA_AXI_AWLEN,
    input  wire [2:0] NPU_DMA_AXI_AWSIZE,
    input  wire [1:0] NPU_DMA_AXI_AWBURST,
    input  wire NPU_DMA_AXI_AWLOCK,
    input  wire [3:0] NPU_DMA_AXI_AWCACHE,
    input  wire [2:0] NPU_DMA_AXI_AWPROT,
    input  wire [3:0] NPU_DMA_AXI_AWQOS,
    input  wire NPU_DMA_AXI_AWVALID,
    output wire NPU_DMA_AXI_AWREADY,
    input  wire [63:0] NPU_DMA_AXI_WDATA,
    input  wire [7:0] NPU_DMA_AXI_WSTRB,
    input  wire NPU_DMA_AXI_WLAST,
    input  wire NPU_DMA_AXI_WVALID,
    output wire NPU_DMA_AXI_WREADY,
    output wire [7:0] NPU_DMA_AXI_BID,
    output wire [1:0] NPU_DMA_AXI_BRESP,
    output wire NPU_DMA_AXI_BVALID,
    input  wire NPU_DMA_AXI_BREADY,
    input  wire [7:0] NPU_DMA_AXI_ARID,
    input  wire [63:0] NPU_DMA_AXI_ARADDR,
    input  wire [7:0] NPU_DMA_AXI_ARLEN,
    input  wire [2:0] NPU_DMA_AXI_ARSIZE,
    input  wire [1:0] NPU_DMA_AXI_ARBURST,
    input  wire NPU_DMA_AXI_ARLOCK,
    input  wire [3:0] NPU_DMA_AXI_ARCACHE,
    input  wire [2:0] NPU_DMA_AXI_ARPROT,
    input  wire [3:0] NPU_DMA_AXI_ARQOS,
    input  wire NPU_DMA_AXI_ARVALID,
    output wire NPU_DMA_AXI_ARREADY,
    output wire [7:0] NPU_DMA_AXI_RID,
    output wire [63:0] NPU_DMA_AXI_RDATA,
    output wire [1:0] NPU_DMA_AXI_RRESP,
    output wire NPU_DMA_AXI_RLAST,
    output wire NPU_DMA_AXI_RVALID,
    input  wire NPU_DMA_AXI_RREADY,
    output wire [7:0] NPU_CTRL_AXI_AWID,
    output wire [63:0] NPU_CTRL_AXI_AWADDR,
    output wire [7:0] NPU_CTRL_AXI_AWLEN,
    output wire [2:0] NPU_CTRL_AXI_AWSIZE,
    output wire [1:0] NPU_CTRL_AXI_AWBURST,
    output wire NPU_CTRL_AXI_AWLOCK,
    output wire [3:0] NPU_CTRL_AXI_AWCACHE,
    output wire [2:0] NPU_CTRL_AXI_AWPROT,
    output wire [3:0] NPU_CTRL_AXI_AWQOS,
    output wire NPU_CTRL_AXI_AWVALID,
    input  wire NPU_CTRL_AXI_AWREADY,
    output wire [63:0] NPU_CTRL_AXI_WDATA,
    output wire [7:0] NPU_CTRL_AXI_WSTRB,
    output wire NPU_CTRL_AXI_WLAST,
    output wire NPU_CTRL_AXI_WVALID,
    input  wire NPU_CTRL_AXI_WREADY,
    input  wire [7:0] NPU_CTRL_AXI_BID,
    input  wire [1:0] NPU_CTRL_AXI_BRESP,
    input  wire NPU_CTRL_AXI_BVALID,
    output wire NPU_CTRL_AXI_BREADY,
    output wire [7:0] NPU_CTRL_AXI_ARID,
    output wire [63:0] NPU_CTRL_AXI_ARADDR,
    output wire [7:0] NPU_CTRL_AXI_ARLEN,
    output wire [2:0] NPU_CTRL_AXI_ARSIZE,
    output wire [1:0] NPU_CTRL_AXI_ARBURST,
    output wire NPU_CTRL_AXI_ARLOCK,
    output wire [3:0] NPU_CTRL_AXI_ARCACHE,
    output wire [2:0] NPU_CTRL_AXI_ARPROT,
    output wire [3:0] NPU_CTRL_AXI_ARQOS,
    output wire NPU_CTRL_AXI_ARVALID,
    input  wire NPU_CTRL_AXI_ARREADY,
    input  wire [7:0] NPU_CTRL_AXI_RID,
    input  wire [63:0] NPU_CTRL_AXI_RDATA,
    input  wire [1:0] NPU_CTRL_AXI_RRESP,
    input  wire NPU_CTRL_AXI_RLAST,
    input  wire NPU_CTRL_AXI_RVALID,
    output wire NPU_CTRL_AXI_RREADY,

    // Optional external DDR AXI4-Full slave, normally driven by a Vivado MIG.
    output wire [`BUS_ID_WIDTH-1:0] DDR_AXI_AWID,
    output wire [63:0] DDR_AXI_AWADDR,
    output wire [7:0] DDR_AXI_AWLEN,
    output wire [2:0] DDR_AXI_AWSIZE,
    output wire [1:0] DDR_AXI_AWBURST,
    output wire DDR_AXI_AWLOCK,
    output wire [3:0] DDR_AXI_AWCACHE,
    output wire [2:0] DDR_AXI_AWPROT,
    output wire [3:0] DDR_AXI_AWQOS,
    output wire DDR_AXI_AWVALID,
    input wire DDR_AXI_AWREADY,
    output wire [63:0] DDR_AXI_WDATA,
    output wire [7:0] DDR_AXI_WSTRB,
    output wire DDR_AXI_WLAST,
    output wire DDR_AXI_WVALID,
    input wire DDR_AXI_WREADY,
    input wire [`BUS_ID_WIDTH-1:0] DDR_AXI_BID,
    input wire [1:0] DDR_AXI_BRESP,
    input wire DDR_AXI_BVALID,
    output wire DDR_AXI_BREADY,
    output wire [`BUS_ID_WIDTH-1:0] DDR_AXI_ARID,
    output wire [63:0] DDR_AXI_ARADDR,
    output wire [7:0] DDR_AXI_ARLEN,
    output wire [2:0] DDR_AXI_ARSIZE,
    output wire [1:0] DDR_AXI_ARBURST,
    output wire DDR_AXI_ARLOCK,
    output wire [3:0] DDR_AXI_ARCACHE,
    output wire [2:0] DDR_AXI_ARPROT,
    output wire [3:0] DDR_AXI_ARQOS,
    output wire DDR_AXI_ARVALID,
    input wire DDR_AXI_ARREADY,
    input wire [`BUS_ID_WIDTH-1:0] DDR_AXI_RID,
    input wire [63:0] DDR_AXI_RDATA,
    input wire [1:0] DDR_AXI_RRESP,
    input wire DDR_AXI_RLAST,
    input wire DDR_AXI_RVALID,
    output wire DDR_AXI_RREADY,

    // UART0 使用独立接收和发送引脚，不经过 GPIO 复用选择
    input  wire uart0_rxd_i,
    output wire uart0_txd_o,

    // GPIO0 提供软件可编程输出、方向控制及专用外设复用引脚
    input  wire [31:0] gpio0_in_i,
    output wire [31:0] gpio0_out_o,
    output wire [31:0] gpio0_dir_o,
    // GPIO1 提供第二组独立的软件可编程输出和方向控制引脚
    input  wire [31:0] gpio1_in_i,
    output wire [31:0] gpio1_out_o,
    output wire [31:0] gpio1_dir_o,

    // NPU interrupt causes remain in the NPU IRQ_STATUS register.  The PLIC
    // therefore needs only one level-sensitive source.
    input wire npu_irq_i,

    // low_speed_clk_i 作为外设定时器的可选低速时钟输入
    input wire low_speed_clk_i
);

    wire [`BUS_ID_WIDTH-1:0] npu_dma_AWID;
    wire [63:0] npu_dma_AWADDR;
    wire [7:0] npu_dma_AWLEN;
    wire [2:0] npu_dma_AWSIZE;
    wire [1:0] npu_dma_AWBURST;
    wire npu_dma_AWLOCK;
    wire [3:0] npu_dma_AWCACHE;
    wire [2:0] npu_dma_AWPROT;
    wire [3:0] npu_dma_AWQOS;
    wire npu_dma_AWVALID;
    wire npu_dma_AWREADY;
    wire [63:0] npu_dma_WDATA;
    wire [7:0] npu_dma_WSTRB;
    wire npu_dma_WLAST;
    wire npu_dma_WVALID;
    wire npu_dma_WREADY;
    wire [`BUS_ID_WIDTH-1:0] npu_dma_BID;
    wire [1:0] npu_dma_BRESP;
    wire npu_dma_BVALID;
    wire npu_dma_BREADY;
    wire [`BUS_ID_WIDTH-1:0] npu_dma_ARID;
    wire [63:0] npu_dma_ARADDR;
    wire [7:0] npu_dma_ARLEN;
    wire [2:0] npu_dma_ARSIZE;
    wire [1:0] npu_dma_ARBURST;
    wire npu_dma_ARLOCK;
    wire [3:0] npu_dma_ARCACHE;
    wire [2:0] npu_dma_ARPROT;
    wire [3:0] npu_dma_ARQOS;
    wire npu_dma_ARVALID;
    wire npu_dma_ARREADY;
    wire [`BUS_ID_WIDTH-1:0] npu_dma_RID;
    wire [63:0] npu_dma_RDATA;
    wire [1:0] npu_dma_RRESP;
    wire npu_dma_RLAST;
    wire npu_dma_RVALID;
    wire npu_dma_RREADY;
    wire [`BUS_ID_WIDTH-1:0] soc_dma_AWID;
    wire [63:0] soc_dma_AWADDR;
    wire [7:0] soc_dma_AWLEN;
    wire [2:0] soc_dma_AWSIZE;
    wire [1:0] soc_dma_AWBURST;
    wire soc_dma_AWLOCK;
    wire [3:0] soc_dma_AWCACHE;
    wire [2:0] soc_dma_AWPROT;
    wire [3:0] soc_dma_AWQOS;
    wire soc_dma_AWVALID;
    wire soc_dma_AWREADY;
    wire [63:0] soc_dma_WDATA;
    wire [7:0] soc_dma_WSTRB;
    wire soc_dma_WLAST;
    wire soc_dma_WVALID;
    wire soc_dma_WREADY;
    wire [`BUS_ID_WIDTH-1:0] soc_dma_BID;
    wire [1:0] soc_dma_BRESP;
    wire soc_dma_BVALID;
    wire soc_dma_BREADY;
    wire [`BUS_ID_WIDTH-1:0] soc_dma_ARID;
    wire [63:0] soc_dma_ARADDR;
    wire [7:0] soc_dma_ARLEN;
    wire [2:0] soc_dma_ARSIZE;
    wire [1:0] soc_dma_ARBURST;
    wire soc_dma_ARLOCK;
    wire [3:0] soc_dma_ARCACHE;
    wire [2:0] soc_dma_ARPROT;
    wire [3:0] soc_dma_ARQOS;
    wire soc_dma_ARVALID;
    wire soc_dma_ARREADY;
    wire [`BUS_ID_WIDTH-1:0] soc_dma_RID;
    wire [63:0] soc_dma_RDATA;
    wire [1:0] soc_dma_RRESP;
    wire soc_dma_RLAST;
    wire soc_dma_RVALID;
    wire soc_dma_RREADY;
    wire [`BUS_ID_WIDTH-1:0] npu_ctrl_AWID, npu_ctrl_ARID;
    assign NPU_CTRL_AXI_AWID = 8'(npu_ctrl_AWID);
    assign NPU_CTRL_AXI_ARID = 8'(npu_ctrl_ARID);

    // Keep NPU DMA traffic outside the CPU DCache.  This attachment is
    // noncoherent: software must synchronize shared DDR/DTCM buffers before
    // changing ownership. DTCM and the configured DDR aperture are routed.
    // M2 grants only one read and one write at a time.  Retain each native
    // NPU ID until the last R beat / B response; the narrow CPU fabric sees
    // ID zero, and no NPU ID bits are discarded at the external boundary.
    generate
        if (ENABLE_NPU_AXI) begin : gen_npu_axi
            if (`BUS_ADDR_WIDTH != 64 || `BUS_DATA_WIDTH != 64) begin : gen_width_error
                initial $fatal(1, "ENABLE_NPU_AXI requires 64-bit data and physical addresses");
            end
            npu_axi_master_boundary #(
                .FABRIC_ID_WIDTH(`BUS_ID_WIDTH),
                .STAGES(AXI_PINGPONG_MASTER_STAGES)
            ) u_npu_dma_boundary (
                .clk(clk), .rst_n(rst_n),
                .S_AXI_AWID(NPU_DMA_AXI_AWID),
                .M_AXI_AWID(npu_dma_AWID),
                .S_AXI_AWADDR(NPU_DMA_AXI_AWADDR),
                .M_AXI_AWADDR(npu_dma_AWADDR),
                .S_AXI_AWLEN(NPU_DMA_AXI_AWLEN),
                .M_AXI_AWLEN(npu_dma_AWLEN),
                .S_AXI_AWSIZE(NPU_DMA_AXI_AWSIZE),
                .M_AXI_AWSIZE(npu_dma_AWSIZE),
                .S_AXI_AWBURST(NPU_DMA_AXI_AWBURST),
                .M_AXI_AWBURST(npu_dma_AWBURST),
                .S_AXI_AWLOCK(NPU_DMA_AXI_AWLOCK),
                .M_AXI_AWLOCK(npu_dma_AWLOCK),
                .S_AXI_AWCACHE(NPU_DMA_AXI_AWCACHE),
                .M_AXI_AWCACHE(npu_dma_AWCACHE),
                .S_AXI_AWPROT(NPU_DMA_AXI_AWPROT),
                .M_AXI_AWPROT(npu_dma_AWPROT),
                .S_AXI_AWQOS(NPU_DMA_AXI_AWQOS),
                .M_AXI_AWQOS(npu_dma_AWQOS),
                .S_AXI_AWVALID(NPU_DMA_AXI_AWVALID),
                .M_AXI_AWVALID(npu_dma_AWVALID),
                .S_AXI_AWREADY(NPU_DMA_AXI_AWREADY),
                .M_AXI_AWREADY(npu_dma_AWREADY),
                .S_AXI_WDATA(NPU_DMA_AXI_WDATA),
                .M_AXI_WDATA(npu_dma_WDATA),
                .S_AXI_WSTRB(NPU_DMA_AXI_WSTRB),
                .M_AXI_WSTRB(npu_dma_WSTRB),
                .S_AXI_WLAST(NPU_DMA_AXI_WLAST),
                .M_AXI_WLAST(npu_dma_WLAST),
                .S_AXI_WVALID(NPU_DMA_AXI_WVALID),
                .M_AXI_WVALID(npu_dma_WVALID),
                .S_AXI_WREADY(NPU_DMA_AXI_WREADY),
                .M_AXI_WREADY(npu_dma_WREADY),
                .S_AXI_BID(NPU_DMA_AXI_BID),
                .M_AXI_BID(npu_dma_BID),
                .S_AXI_BRESP(NPU_DMA_AXI_BRESP),
                .M_AXI_BRESP(npu_dma_BRESP),
                .S_AXI_BVALID(NPU_DMA_AXI_BVALID),
                .M_AXI_BVALID(npu_dma_BVALID),
                .S_AXI_BREADY(NPU_DMA_AXI_BREADY),
                .M_AXI_BREADY(npu_dma_BREADY),
                .S_AXI_ARID(NPU_DMA_AXI_ARID),
                .M_AXI_ARID(npu_dma_ARID),
                .S_AXI_ARADDR(NPU_DMA_AXI_ARADDR),
                .M_AXI_ARADDR(npu_dma_ARADDR),
                .S_AXI_ARLEN(NPU_DMA_AXI_ARLEN),
                .M_AXI_ARLEN(npu_dma_ARLEN),
                .S_AXI_ARSIZE(NPU_DMA_AXI_ARSIZE),
                .M_AXI_ARSIZE(npu_dma_ARSIZE),
                .S_AXI_ARBURST(NPU_DMA_AXI_ARBURST),
                .M_AXI_ARBURST(npu_dma_ARBURST),
                .S_AXI_ARLOCK(NPU_DMA_AXI_ARLOCK),
                .M_AXI_ARLOCK(npu_dma_ARLOCK),
                .S_AXI_ARCACHE(NPU_DMA_AXI_ARCACHE),
                .M_AXI_ARCACHE(npu_dma_ARCACHE),
                .S_AXI_ARPROT(NPU_DMA_AXI_ARPROT),
                .M_AXI_ARPROT(npu_dma_ARPROT),
                .S_AXI_ARQOS(NPU_DMA_AXI_ARQOS),
                .M_AXI_ARQOS(npu_dma_ARQOS),
                .S_AXI_ARVALID(NPU_DMA_AXI_ARVALID),
                .M_AXI_ARVALID(npu_dma_ARVALID),
                .S_AXI_ARREADY(NPU_DMA_AXI_ARREADY),
                .M_AXI_ARREADY(npu_dma_ARREADY),
                .S_AXI_RID(NPU_DMA_AXI_RID),
                .M_AXI_RID(npu_dma_RID),
                .S_AXI_RDATA(NPU_DMA_AXI_RDATA),
                .M_AXI_RDATA(npu_dma_RDATA),
                .S_AXI_RRESP(NPU_DMA_AXI_RRESP),
                .M_AXI_RRESP(npu_dma_RRESP),
                .S_AXI_RLAST(NPU_DMA_AXI_RLAST),
                .M_AXI_RLAST(npu_dma_RLAST),
                .S_AXI_RVALID(NPU_DMA_AXI_RVALID),
                .M_AXI_RVALID(npu_dma_RVALID),
                .S_AXI_RREADY(NPU_DMA_AXI_RREADY),
                .M_AXI_RREADY(npu_dma_RREADY)
            );
        end else begin : gen_no_npu_axi
            assign npu_dma_AWID = '0;
            assign npu_dma_AWADDR = '0;
            assign npu_dma_AWLEN = '0;
            assign npu_dma_AWSIZE = '0;
            assign npu_dma_AWBURST = '0;
            assign npu_dma_AWLOCK = '0;
            assign npu_dma_AWCACHE = '0;
            assign npu_dma_AWPROT = '0;
            assign npu_dma_AWQOS = '0;
            assign npu_dma_AWVALID = '0;
            assign NPU_DMA_AXI_AWREADY = '0;
            assign npu_dma_WDATA = '0;
            assign npu_dma_WSTRB = '0;
            assign npu_dma_WLAST = '0;
            assign npu_dma_WVALID = '0;
            assign NPU_DMA_AXI_WREADY = '0;
            assign NPU_DMA_AXI_BID = '0;
            assign NPU_DMA_AXI_BRESP = '0;
            assign NPU_DMA_AXI_BVALID = '0;
            assign npu_dma_BREADY = '0;
            assign npu_dma_ARID = '0;
            assign npu_dma_ARADDR = '0;
            assign npu_dma_ARLEN = '0;
            assign npu_dma_ARSIZE = '0;
            assign npu_dma_ARBURST = '0;
            assign npu_dma_ARLOCK = '0;
            assign npu_dma_ARCACHE = '0;
            assign npu_dma_ARPROT = '0;
            assign npu_dma_ARQOS = '0;
            assign npu_dma_ARVALID = '0;
            assign NPU_DMA_AXI_ARREADY = '0;
            assign NPU_DMA_AXI_RID = '0;
            assign NPU_DMA_AXI_RDATA = '0;
            assign NPU_DMA_AXI_RRESP = '0;
            assign NPU_DMA_AXI_RLAST = '0;
            assign NPU_DMA_AXI_RVALID = '0;
            assign npu_dma_RREADY = '0;
        end
    endgenerate

    // AXI2APB 桥与外设槽位信号：APB 时钟与复位由系统时钟直接派生
    wire                           S_AXI_ACLK;
    wire                           S_AXI_ARESETN;
    wire [     `APB_DEV_COUNT-1:0] PSEL;
    wire                           PENABLE;
    wire [    `APB_ADDR_WIDTH-1:0] PADDR;
    wire                           PWRITE;
    wire [                  31:0] PWDATA;
    wire [                  31:0] PRDATA        [`APB_DEV_COUNT];
    wire [     `APB_DEV_COUNT-1:0] PREADY;
    wire [     `APB_DEV_COUNT-1:0] PSLVERR;
    wire [31:0] soc_dma_prdata;
    wire soc_dma_pready;
    wire soc_dma_pslverr;

    // S_AXI_* 连接 AXI2APB 桥，是互连访问 APB 外设窗口时使用的 AXI4-Full 从端接口
    wire [`BUS_ID_WIDTH-1:0] S_AXI_AWID;
    wire [    `BUS_ADDR_WIDTH-1:0] S_AXI_AWADDR;
    wire [7:0] S_AXI_AWLEN;
    wire [2:0] S_AXI_AWSIZE;
    wire [1:0] S_AXI_AWBURST;
    wire S_AXI_AWLOCK;
    wire [3:0] S_AXI_AWCACHE;
    wire [                    2:0] S_AXI_AWPROT;
    wire [3:0] S_AXI_AWQOS;
    wire                           S_AXI_AWVALID;
    wire                           S_AXI_AWREADY;
    wire [    `BUS_DATA_WIDTH-1:0] S_AXI_WDATA;
    wire [(`BUS_DATA_WIDTH/8)-1:0] S_AXI_WSTRB;
    wire S_AXI_WLAST;
    wire                           S_AXI_WVALID;
    wire                           S_AXI_WREADY;
    wire [`BUS_ID_WIDTH-1:0] S_AXI_BID;
    wire [                    1:0] S_AXI_BRESP;
    wire                           S_AXI_BVALID;
    wire                           S_AXI_BREADY;
    wire [`BUS_ID_WIDTH-1:0] S_AXI_ARID;
    wire [    `BUS_ADDR_WIDTH-1:0] S_AXI_ARADDR;
    wire [7:0] S_AXI_ARLEN;
    wire [2:0] S_AXI_ARSIZE;
    wire [1:0] S_AXI_ARBURST;
    wire S_AXI_ARLOCK;
    wire [3:0] S_AXI_ARCACHE;
    wire [                    2:0] S_AXI_ARPROT;
    wire [3:0] S_AXI_ARQOS;
    wire                           S_AXI_ARVALID;
    wire                           S_AXI_ARREADY;
    wire [`BUS_ID_WIDTH-1:0] S_AXI_RID;
    wire [    `BUS_DATA_WIDTH-1:0] S_AXI_RDATA;
    wire [                    1:0] S_AXI_RRESP;
    wire S_AXI_RLAST;
    wire                           S_AXI_RVALID;
    wire                           S_AXI_RREADY;

    // PCLK 与 PRESETn 由 AXI2APB 桥从系统时钟和复位直接产生，供所有 APB 外设使用
    wire                           PCLK;
    wire                           PRESETn;

    // 以下信号收集各外设的事件和中断请求，再按固定槽位组成 irq_vec
    wire uart0_event, uart1_event;
    wire spi_events;
    wire i2c0_interrupt, i2c1_interrupt;
    wire gpio0_interrupt, gpio1_interrupt;
    wire soc_dma_interrupt;
    wire [ 3:0] timer_events;

    // 中断向量按固定槽位送入 CLINT/PLIC；外设关闭时对应位由 perip_top 置零
    wire [12:0] irq_vec;
    assign irq_vec = {
        npu_irq_i,            // [12]
        ENABLE_SOC_DMA && soc_dma_interrupt,  // [11]
        gpio1_interrupt,  // [10]
        gpio0_interrupt,  // [9]
        uart1_event,  // [8]
        uart0_event,  // [7]
        i2c1_interrupt,  // [6]
        i2c0_interrupt,  // [5]
        spi_events,  // [4]
        timer_events  // [3:0]
    };

    // M0_AXI_* services IFU fetches and M1_AXI_* serves EXU data accesses.
    // Both are native AXI4-Full channels.
    wire [`BUS_ID_WIDTH-1:0] M0_AXI_ARID;
    wire [`INST_ADDR_WIDTH-1:0] M0_AXI_ARADDR;
    wire [7:0] M0_AXI_ARLEN;
    wire [2:0] M0_AXI_ARSIZE;
    wire [1:0] M0_AXI_ARBURST;
    wire M0_AXI_ARLOCK;
    wire [3:0] M0_AXI_ARCACHE;
    wire [                 2:0] M0_AXI_ARPROT;
    wire [3:0] M0_AXI_ARQOS;
    wire                        M0_AXI_ARVALID;
    wire                        M0_AXI_ARREADY;
    wire [`BUS_ID_WIDTH-1:0] M0_AXI_RID;
    wire [`BUS_DATA_WIDTH-1:0]  M0_AXI_RDATA;
    wire [                 1:0] M0_AXI_RRESP;
    wire                        M0_AXI_RLAST;
    wire                        M0_AXI_RVALID;
    wire                        M0_AXI_RREADY;

    wire [`BUS_ID_WIDTH-1:0] M1_AXI_AWID;
    wire [    `BUS_ADDR_WIDTH-1:0] M1_AXI_AWADDR;
    wire [7:0] M1_AXI_AWLEN;
    wire [2:0] M1_AXI_AWSIZE;
    wire [1:0] M1_AXI_AWBURST;
    wire M1_AXI_AWLOCK;
    wire [3:0] M1_AXI_AWCACHE;
    wire [                 2:0] M1_AXI_AWPROT;
    wire [3:0] M1_AXI_AWQOS;
    wire                        M1_AXI_AWVALID;
    wire                        M1_AXI_AWREADY;
    wire [    `BUS_DATA_WIDTH-1:0] M1_AXI_WDATA;
    wire [(`BUS_DATA_WIDTH/8)-1:0] M1_AXI_WSTRB;
    wire                        M1_AXI_WLAST;
    wire                        M1_AXI_WVALID;
    wire                        M1_AXI_WREADY;
    wire [`BUS_ID_WIDTH-1:0] M1_AXI_BID;
    wire [                 1:0] M1_AXI_BRESP;
    wire                        M1_AXI_BVALID;
    wire                        M1_AXI_BREADY;
    wire [`BUS_ID_WIDTH-1:0] M1_AXI_ARID;
    wire [    `BUS_ADDR_WIDTH-1:0] M1_AXI_ARADDR;
    wire [7:0] M1_AXI_ARLEN;
    wire [2:0] M1_AXI_ARSIZE;
    wire [1:0] M1_AXI_ARBURST;
    wire M1_AXI_ARLOCK;
    wire [3:0] M1_AXI_ARCACHE;
    wire [                 2:0] M1_AXI_ARPROT;
    wire [3:0] M1_AXI_ARQOS;
    wire                        M1_AXI_ARVALID;
    wire                        M1_AXI_ARREADY;
    wire [`BUS_ID_WIDTH-1:0] M1_AXI_RID;
    wire [    `BUS_DATA_WIDTH-1:0] M1_AXI_RDATA;
    wire [                 1:0] M1_AXI_RRESP;
    wire                        M1_AXI_RLAST;
    wire                        M1_AXI_RVALID;
    wire                        M1_AXI_RREADY;

    // IMEM 和 DMEM 均为原生 AXI4-Full RAM 从端。
    wire [`BUS_ID_WIDTH-1:0] IMEM_AXI_AWID;
    wire [    `BUS_ADDR_WIDTH-1:0] IMEM_AXI_AWADDR;
    wire [7:0] IMEM_AXI_AWLEN;
    wire [2:0] IMEM_AXI_AWSIZE;
    wire [1:0] IMEM_AXI_AWBURST;
    wire IMEM_AXI_AWLOCK;
    wire [3:0] IMEM_AXI_AWCACHE;
    wire [                 2:0] IMEM_AXI_AWPROT;
    wire [3:0] IMEM_AXI_AWQOS;
    wire                        IMEM_AXI_AWVALID;
    wire                        IMEM_AXI_AWREADY;
    wire [    `BUS_DATA_WIDTH-1:0] IMEM_AXI_WDATA;
    wire [(`BUS_DATA_WIDTH/8)-1:0] IMEM_AXI_WSTRB;
    wire IMEM_AXI_WLAST;
    wire                        IMEM_AXI_WVALID;
    wire                        IMEM_AXI_WREADY;
    wire [`BUS_ID_WIDTH-1:0] IMEM_AXI_BID;
    wire [                 1:0] IMEM_AXI_BRESP;
    wire                        IMEM_AXI_BVALID;
    wire                        IMEM_AXI_BREADY;
    wire [`BUS_ID_WIDTH-1:0] IMEM_AXI_ARID;
    wire [    `BUS_ADDR_WIDTH-1:0] IMEM_AXI_ARADDR;
    wire [7:0] IMEM_AXI_ARLEN;
    wire [2:0] IMEM_AXI_ARSIZE;
    wire [1:0] IMEM_AXI_ARBURST;
    wire IMEM_AXI_ARLOCK;
    wire [3:0] IMEM_AXI_ARCACHE;
    wire [                 2:0] IMEM_AXI_ARPROT;
    wire [3:0] IMEM_AXI_ARQOS;
    wire                        IMEM_AXI_ARVALID;
    wire                        IMEM_AXI_ARREADY;
    wire [`BUS_ID_WIDTH-1:0] IMEM_AXI_RID;
    wire [    `BUS_DATA_WIDTH-1:0] IMEM_AXI_RDATA;
    wire [                 1:0] IMEM_AXI_RRESP;
    wire IMEM_AXI_RLAST;
    wire                        IMEM_AXI_RVALID;
    wire                        IMEM_AXI_RREADY;

    wire [`BUS_ID_WIDTH-1:0] DMEM_AXI_AWID;
    wire [    `BUS_ADDR_WIDTH-1:0] DMEM_AXI_AWADDR;
    wire [7:0] DMEM_AXI_AWLEN;
    wire [2:0] DMEM_AXI_AWSIZE;
    wire [1:0] DMEM_AXI_AWBURST;
    wire DMEM_AXI_AWLOCK;
    wire [3:0] DMEM_AXI_AWCACHE;
    wire [                 2:0] DMEM_AXI_AWPROT;
    wire [3:0] DMEM_AXI_AWQOS;
    wire                        DMEM_AXI_AWVALID;
    wire                        DMEM_AXI_AWREADY;
    wire [    `BUS_DATA_WIDTH-1:0] DMEM_AXI_WDATA;
    wire [(`BUS_DATA_WIDTH/8)-1:0] DMEM_AXI_WSTRB;
    wire DMEM_AXI_WLAST;
    wire                        DMEM_AXI_WVALID;
    wire                        DMEM_AXI_WREADY;
    wire [`BUS_ID_WIDTH-1:0] DMEM_AXI_BID;
    wire [                 1:0] DMEM_AXI_BRESP;
    wire                        DMEM_AXI_BVALID;
    wire                        DMEM_AXI_BREADY;
    wire [`BUS_ID_WIDTH-1:0] DMEM_AXI_ARID;
    wire [    `BUS_ADDR_WIDTH-1:0] DMEM_AXI_ARADDR;
    wire [7:0] DMEM_AXI_ARLEN;
    wire [2:0] DMEM_AXI_ARSIZE;
    wire [1:0] DMEM_AXI_ARBURST;
    wire DMEM_AXI_ARLOCK;
    wire [3:0] DMEM_AXI_ARCACHE;
    wire [                 2:0] DMEM_AXI_ARPROT;
    wire [3:0] DMEM_AXI_ARQOS;
    wire                        DMEM_AXI_ARVALID;
    wire                        DMEM_AXI_ARREADY;
    wire [`BUS_ID_WIDTH-1:0] DMEM_AXI_RID;
    wire [    `BUS_DATA_WIDTH-1:0] DMEM_AXI_RDATA;
    wire [                 1:0] DMEM_AXI_RRESP;
    wire DMEM_AXI_RLAST;
    wire                        DMEM_AXI_RVALID;
    wire                        DMEM_AXI_RREADY;
    // 两个存储端口都完整连接 RAM 控制器的读数据辅助输出
    // LSU 当前不使用数据侧副本，但省略具名连接会使 IP 包装器报告 RTL 告警

    // OM1_AXI_* 连接 CLINT 的 AXI4-Full 从端。
    wire                           OM1_AXI_ACLK;
    wire                           OM1_AXI_ARESETN;
    wire [`BUS_ID_WIDTH-1:0] OM1_AXI_AWID;
    wire [    `BUS_ADDR_WIDTH-1:0] OM1_AXI_AWADDR;
    wire [7:0] OM1_AXI_AWLEN;
    wire [2:0] OM1_AXI_AWSIZE;
    wire [1:0] OM1_AXI_AWBURST;
    wire OM1_AXI_AWLOCK;
    wire [3:0] OM1_AXI_AWCACHE;
    wire [                    2:0] OM1_AXI_AWPROT;
    wire [3:0] OM1_AXI_AWQOS;
    wire                           OM1_AXI_AWVALID;
    wire                           OM1_AXI_AWREADY;
    wire [    `BUS_DATA_WIDTH-1:0] OM1_AXI_WDATA;
    wire [(`BUS_DATA_WIDTH/8)-1:0] OM1_AXI_WSTRB;
    wire OM1_AXI_WLAST;
    wire                           OM1_AXI_WVALID;
    wire                           OM1_AXI_WREADY;
    wire [`BUS_ID_WIDTH-1:0] OM1_AXI_BID;
    wire [                    1:0] OM1_AXI_BRESP;
    wire                           OM1_AXI_BVALID;
    wire                           OM1_AXI_BREADY;
    wire [`BUS_ID_WIDTH-1:0] OM1_AXI_ARID;
    wire [    `BUS_ADDR_WIDTH-1:0] OM1_AXI_ARADDR;
    wire [7:0] OM1_AXI_ARLEN;
    wire [2:0] OM1_AXI_ARSIZE;
    wire [1:0] OM1_AXI_ARBURST;
    wire OM1_AXI_ARLOCK;
    wire [3:0] OM1_AXI_ARCACHE;
    wire [                    2:0] OM1_AXI_ARPROT;
    wire [3:0] OM1_AXI_ARQOS;
    wire                           OM1_AXI_ARVALID;
    wire                           OM1_AXI_ARREADY;
    wire [`BUS_ID_WIDTH-1:0] OM1_AXI_RID;
    wire [    `BUS_DATA_WIDTH-1:0] OM1_AXI_RDATA;
    wire [                    1:0] OM1_AXI_RRESP;
    wire OM1_AXI_RLAST;
    wire                           OM1_AXI_RVALID;
    wire                           OM1_AXI_RREADY;

    // OM2_AXI_* 连接 PLIC 的 AXI4-Full 从端。
    wire                           OM2_AXI_ACLK;
    wire                           OM2_AXI_ARESETN;
    wire [`BUS_ID_WIDTH-1:0] OM2_AXI_AWID;
    wire [    `BUS_ADDR_WIDTH-1:0] OM2_AXI_AWADDR;
    wire [7:0] OM2_AXI_AWLEN;
    wire [2:0] OM2_AXI_AWSIZE;
    wire [1:0] OM2_AXI_AWBURST;
    wire OM2_AXI_AWLOCK;
    wire [3:0] OM2_AXI_AWCACHE;
    wire [                    2:0] OM2_AXI_AWPROT;
    wire [3:0] OM2_AXI_AWQOS;
    wire                           OM2_AXI_AWVALID;
    wire                           OM2_AXI_AWREADY;
    wire [    `BUS_DATA_WIDTH-1:0] OM2_AXI_WDATA;
    wire [(`BUS_DATA_WIDTH/8)-1:0] OM2_AXI_WSTRB;
    wire OM2_AXI_WLAST;
    wire                           OM2_AXI_WVALID;
    wire                           OM2_AXI_WREADY;
    wire [`BUS_ID_WIDTH-1:0] OM2_AXI_BID;
    wire [                    1:0] OM2_AXI_BRESP;
    wire                           OM2_AXI_BVALID;
    wire                           OM2_AXI_BREADY;
    wire [`BUS_ID_WIDTH-1:0] OM2_AXI_ARID;
    wire [    `BUS_ADDR_WIDTH-1:0] OM2_AXI_ARADDR;
    wire [7:0] OM2_AXI_ARLEN;
    wire [2:0] OM2_AXI_ARSIZE;
    wire [1:0] OM2_AXI_ARBURST;
    wire OM2_AXI_ARLOCK;
    wire [3:0] OM2_AXI_ARCACHE;
    wire [                    2:0] OM2_AXI_ARPROT;
    wire [3:0] OM2_AXI_ARQOS;
    wire                           OM2_AXI_ARVALID;
    wire                           OM2_AXI_ARREADY;
    wire [`BUS_ID_WIDTH-1:0] OM2_AXI_RID;
    wire [    `BUS_DATA_WIDTH-1:0] OM2_AXI_RDATA;
    wire [                    1:0] OM2_AXI_RRESP;
    wire OM2_AXI_RLAST;
    wire                           OM2_AXI_RVALID;
    wire                           OM2_AXI_RREADY;

    // gpio*_dir 在内部使用“高电平表示输出”的定义，文件末尾再转换为板级端口电平
    wire [31:0] gpio0_dir;
    wire [31:0] gpio1_dir;

    // clint_* 在处理器核与 CLINT 之间传递异常、返回跳转、CSR、存储访问和中断控制信息
    wire [`INST_ADDR_WIDTH-1:0] clint_int_addr_i;
    wire                        clint_int_jump_i;
    wire                        clint_int_assert_i;
    wire [`INST_ADDR_WIDTH-1:0] clint_inst_addr_o;
    wire [`INST_DATA_WIDTH-1:0] clint_inst_data_o;
    wire                        clint_inst_valid_o;
    wire                        clint_inst_len_2_o;
    wire                        clint_jump_flag_o;
    wire [`INST_ADDR_WIDTH-1:0] clint_jump_addr_o;
    wire [`CU_BUS_WIDTH-1:0]    clint_stall_flag_o;
    wire                        clint_atom_opt_busy_o;
    wire                        clint_sys_op_ecall_o;
    wire                        clint_sys_op_ebreak_o;
    wire                        clint_sys_op_mret_o;
    wire                        clint_illegal_inst_o;
    wire                        clint_misaligned_load_o;
    wire                        clint_misaligned_store_o;
    wire                        clint_misaligned_fetch_o;
    wire                        clint_exu_stall_o;
    wire                        clint_we_i;
    wire [`BUS_ADDR_WIDTH-1:0]  clint_waddr_i;
    wire [`BUS_ADDR_WIDTH-1:0]  clint_raddr_i;
    wire [`REG_DATA_WIDTH-1:0]  clint_data_i;
    wire [`REG_DATA_WIDTH-1:0]  clint_data_o;
    wire [`REG_DATA_WIDTH-1:0]  clint_csr_mtvec_o;
    wire [`REG_DATA_WIDTH-1:0]  clint_csr_mepc_o;
    wire [`REG_DATA_WIDTH-1:0]  clint_csr_mstatus_o;
    wire [`REG_DATA_WIDTH-1:0]  clint_csr_mie_o;
    wire                        clint_ext_int_req;

    // 默认短流水配置启用 USE_LEGACY_BPU，因为把循环分支全部延后到 EXU 判定会降低指令吞吐
    // 浅流水的跳转地址修正开销不足以抵消该损失，性能配置通过 ENABLE_BPU_ENHANCED 显式选择增强预测器
    localparam bit USE_LEGACY_BPU =
        (ENABLE_LSU_HOT_CACHE || !ENABLE_BPU_ENHANCED);
    // 取指和数据访问使用 TCM 本地端口，DMA 继续通过 AXI 访问同一存储体。
    wire itcm_req, itcm_gnt, itcm_rvalid;
    wire [`ITCM_ADDR_WIDTH-1:0] itcm_addr;
    wire [`BUS_DATA_WIDTH-1:0] itcm_rdata;
    wire dtcm_re, dtcm_rvalid, dtcm_we, dtcm_gnt, dtcm_axi_rd_busy;
    wire [`DTCM_ADDR_WIDTH-1:0] dtcm_raddr, dtcm_waddr;
    wire [`BUS_DATA_WIDTH-1:0] dtcm_rdata, dtcm_wdata;
    wire [(`BUS_DATA_WIDTH/8)-1:0] dtcm_wstrb;

    core_top #(
        .PIPELINE_STAGES       (PIPELINE_STAGES),
        .ENABLE_RV64           (ENABLE_RV64),
        .ENABLE_ZBA            (ENABLE_ZBA),
        .ENABLE_ZBB            (ENABLE_ZBB),
        .ENABLE_ZBS            (ENABLE_ZBS),
        .ENABLE_ZBC            (ENABLE_ZBC),
        .ENABLE_C              (ENABLE_C),
        .ENABLE_A              (ENABLE_A),
        .ENABLE_MISALIGNED_DATA(ENABLE_MISALIGNED_DATA),
        .ENABLE_LSU_HOT_CACHE  (ENABLE_LSU_HOT_CACHE),
        .ENABLE_DTCM_LOAD_LOOKAHEAD(1'b1),
        .ENABLE_JTAG_DM       (1'b0),
        .ENABLE_BPU_LEGACY     (USE_LEGACY_BPU),
        .LSU_HOT_CACHE_DEPTH   (LSU_HOT_CACHE_DEPTH),
        .LSU_HOT_CACHE_WAYS    (LSU_HOT_CACHE_WAYS),
        .BPU_BHT_ENTRIES       (BPU_BHT_ENTRIES),
        .ENABLE_BPU_LOOP_PRED  (ENABLE_BPU_LOOP_PRED),
        .BPU_LOOP_ENTRIES      (BPU_LOOP_ENTRIES),
        .BPU_LOOP_TAG_WIDTH    (BPU_LOOP_TAG_WIDTH),
        .BPU_LOOP_COUNT_WIDTH  (BPU_LOOP_COUNT_WIDTH),
        .ENABLE_BPU_CORR_PRED  (ENABLE_BPU_CORR_PRED),
        .BPU_CORR_HISTORY_ENTRIES(BPU_CORR_HISTORY_ENTRIES),
        .BPU_CORR_HISTORY_BITS (BPU_CORR_HISTORY_BITS),
        .BPU_CORR_PHT_ENTRIES  (BPU_CORR_PHT_ENTRIES),
        .BPU_JALR_ENTRIES      (BPU_JALR_ENTRIES),
        .BPU_RAS_DEPTH         (BPU_RAS_DEPTH),
        .ENABLE_BPU_ENHANCED   (ENABLE_BPU_ENHANCED),
        .ENABLE_BPU_TAGE       (ENABLE_BPU_TAGE),
        .BPU_BTB_SETS          (BPU_BTB_SETS),
        .BPU_GSHARE_ENTRIES    (BPU_GSHARE_ENTRIES),
        .BPU_GHR_BITS          (BPU_GHR_BITS),
        .BPU_ENH_RAS_DEPTH     (BPU_ENH_RAS_DEPTH),
        .BPU_TAGE_TABLES       (BPU_TAGE_TABLES),
        .BPU_TAGE_ENTRIES      (BPU_TAGE_ENTRIES),
        .BPU_TAGE_TAG_WIDTH    (BPU_TAGE_TAG_WIDTH),
        .BPU_TAGE_HIST0        (BPU_TAGE_HIST0),
        .BPU_TAGE_HIST1        (BPU_TAGE_HIST1),
        .BPU_TAGE_HIST2        (BPU_TAGE_HIST2),
        .BPU_TAGE_HIST3        (BPU_TAGE_HIST3)
    ) u_core (
        .clk        (clk),
        .rst_n      (rst_n),
        .boot_sel_i (1'b0),
        .irq_sources(irq_vec[7:0]), // 中断向量输入
        .itcm_req_o(itcm_req),
        .itcm_addr_o(itcm_addr),
        .itcm_gnt_i(itcm_gnt),
        .itcm_rdata_i(itcm_rdata),
        .itcm_rvalid_i(itcm_rvalid),
        .dtcm_re_o(dtcm_re),
        .dtcm_raddr_o(dtcm_raddr),
        .dtcm_rdata_i(dtcm_rdata),
        .dtcm_rvalid_i(dtcm_rvalid),
        .dtcm_we_o(dtcm_we),
        .dtcm_wstrb_o(dtcm_wstrb),
        .dtcm_waddr_o(dtcm_waddr),
        .dtcm_wdata_o(dtcm_wdata),
        .dtcm_gnt_i(dtcm_gnt),
        .dtcm_axi_rd_busy_i(dtcm_axi_rd_busy),
        .dbg_halt_req_i(1'b0),
        .dbg_resume_req_i(1'b0),
        .dbg_resethaltreq_i(1'b0),
        .dbg_halted_o(),
        .dbg_resume_ack_o(),
        .dbg_gpr_we_i(1'b0),
        .dbg_gpr_addr_i(5'b0),
        .dbg_gpr_wdata_i(32'b0),
        .dbg_gpr_rdata_o(),
        .dbg_csr_we_i(1'b0),
        .dbg_csr_addr_i(12'b0),
        .dbg_csr_wdata_i(32'b0),
        .dbg_csr_rdata_o(),
        .dbg_progbuf_run_i(1'b0),
        .dbg_progbuf_done_o(),
        .dbg_progbuf0_i(32'b0),
        .dbg_progbuf1_i(32'b0),
        .dbg_progbuf2_i(32'b0),
        .dbg_progbuf3_i(32'b0),
        .clint_int_addr_i      (clint_int_addr_i),
        .clint_int_jump_i      (clint_int_jump_i),
        .clint_int_assert_i    (clint_int_assert_i),
        .clint_inst_addr_o     (clint_inst_addr_o),
        .clint_inst_data_o     (clint_inst_data_o),
        .clint_inst_valid_o    (clint_inst_valid_o),
        .clint_inst_len_2_o    (clint_inst_len_2_o),
        .clint_jump_flag_o     (clint_jump_flag_o),
        .clint_jump_addr_o     (clint_jump_addr_o),
        .clint_stall_flag_o    (clint_stall_flag_o),
        .clint_atom_opt_busy_o (clint_atom_opt_busy_o),
        .clint_sys_op_ecall_o  (clint_sys_op_ecall_o),
        .clint_sys_op_ebreak_o (clint_sys_op_ebreak_o),
        .clint_sys_op_mret_o   (clint_sys_op_mret_o),
        .clint_illegal_inst_o  (clint_illegal_inst_o),
        .clint_misaligned_load_o(clint_misaligned_load_o),
        .clint_misaligned_store_o(clint_misaligned_store_o),
        .clint_misaligned_fetch_o(clint_misaligned_fetch_o),
        .clint_exu_stall_o     (clint_exu_stall_o),
        .clint_we_i            (clint_we_i),
        .clint_waddr_i         (clint_waddr_i),
        .clint_raddr_i         (clint_raddr_i),
        .clint_data_i          (clint_data_i),
        .clint_data_o          (clint_data_o),
        .clint_csr_mtvec_o     (clint_csr_mtvec_o),
        .clint_csr_mepc_o      (clint_csr_mepc_o),
        .clint_csr_mstatus_o   (clint_csr_mstatus_o),
        .clint_csr_mie_o       (clint_csr_mie_o),

        // M0_AXI_* carries native AXI4-Full instruction reads.
        .M0_AXI_ARID   (M0_AXI_ARID),
        .M0_AXI_ARADDR (M0_AXI_ARADDR),
        .M0_AXI_ARLEN  (M0_AXI_ARLEN),
        .M0_AXI_ARSIZE (M0_AXI_ARSIZE),
        .M0_AXI_ARBURST(M0_AXI_ARBURST),
        .M0_AXI_ARLOCK (M0_AXI_ARLOCK),
        .M0_AXI_ARCACHE(M0_AXI_ARCACHE),
        .M0_AXI_ARPROT (M0_AXI_ARPROT),
        .M0_AXI_ARQOS  (M0_AXI_ARQOS),
        .M0_AXI_ARVALID(M0_AXI_ARVALID),
        .M0_AXI_ARREADY(M0_AXI_ARREADY),
        .M0_AXI_RID    (M0_AXI_RID),
        .M0_AXI_RDATA  (M0_AXI_RDATA),
        .M0_AXI_RRESP  (M0_AXI_RRESP),
        .M0_AXI_RLAST  (M0_AXI_RLAST),
        .M0_AXI_RVALID (M0_AXI_RVALID),
        .M0_AXI_RREADY (M0_AXI_RREADY),

        // M1_AXI_* carries native AXI4-Full data reads and writes.
        .M1_AXI_AWID   (M1_AXI_AWID),
        .M1_AXI_AWADDR (M1_AXI_AWADDR),
        .M1_AXI_AWLEN  (M1_AXI_AWLEN),
        .M1_AXI_AWSIZE (M1_AXI_AWSIZE),
        .M1_AXI_AWBURST(M1_AXI_AWBURST),
        .M1_AXI_AWLOCK (M1_AXI_AWLOCK),
        .M1_AXI_AWCACHE(M1_AXI_AWCACHE),
        .M1_AXI_AWPROT (M1_AXI_AWPROT),
        .M1_AXI_AWQOS  (M1_AXI_AWQOS),
        .M1_AXI_AWVALID(M1_AXI_AWVALID),
        .M1_AXI_AWREADY(M1_AXI_AWREADY),
        .M1_AXI_WDATA  (M1_AXI_WDATA),
        .M1_AXI_WSTRB  (M1_AXI_WSTRB),
        .M1_AXI_WLAST  (M1_AXI_WLAST),
        .M1_AXI_WVALID (M1_AXI_WVALID),
        .M1_AXI_WREADY (M1_AXI_WREADY),
        .M1_AXI_BID    (M1_AXI_BID),
        .M1_AXI_BRESP  (M1_AXI_BRESP),
        .M1_AXI_BVALID (M1_AXI_BVALID),
        .M1_AXI_BREADY (M1_AXI_BREADY),
        .M1_AXI_ARID   (M1_AXI_ARID),
        .M1_AXI_ARADDR (M1_AXI_ARADDR),
        .M1_AXI_ARLEN  (M1_AXI_ARLEN),
        .M1_AXI_ARSIZE (M1_AXI_ARSIZE),
        .M1_AXI_ARBURST(M1_AXI_ARBURST),
        .M1_AXI_ARLOCK (M1_AXI_ARLOCK),
        .M1_AXI_ARCACHE(M1_AXI_ARCACHE),
        .M1_AXI_ARPROT (M1_AXI_ARPROT),
        .M1_AXI_ARQOS  (M1_AXI_ARQOS),
        .M1_AXI_ARVALID(M1_AXI_ARVALID),
        .M1_AXI_ARREADY(M1_AXI_ARREADY),
        .M1_AXI_RID    (M1_AXI_RID),
        .M1_AXI_RDATA  (M1_AXI_RDATA),
        .M1_AXI_RRESP  (M1_AXI_RRESP),
        .M1_AXI_RLAST  (M1_AXI_RLAST),
        .M1_AXI_RVALID (M1_AXI_RVALID),
        .M1_AXI_RREADY (M1_AXI_RREADY)
    );

    // CLINT 同时处理异常、软件/定时中断和其 AXI-Lite 配置寄存器
    clint #(
        .PIPELINE_STAGES(PIPELINE_STAGES)
    ) u_clint (
        .clk               (clk),
        .rst_n             (rst_n),
        .inst_addr_i       (clint_inst_addr_o),
        .inst_data_i       (clint_inst_data_o),
        .inst_valid_i      (clint_inst_valid_o),
        .inst_len_2_i      (clint_inst_len_2_o),
        .jump_flag_i       (clint_jump_flag_o),
        .jump_addr_i       (clint_jump_addr_o),
        .stall_flag_i      (clint_stall_flag_o),
        .atom_opt_busy_i   (clint_atom_opt_busy_o),
        .sys_op_ecall_i    (clint_sys_op_ecall_o),
        .sys_op_ebreak_i   (clint_sys_op_ebreak_o),
        .sys_op_mret_i     (clint_sys_op_mret_o),
        .illegal_inst_i    (clint_illegal_inst_o),
        .misaligned_load_i (clint_misaligned_load_o),
        .misaligned_store_i(clint_misaligned_store_o),
        .misaligned_fetch_i(clint_misaligned_fetch_o),
        .exu_stall_i       (clint_exu_stall_o),
        .data_i            (clint_data_o),
        .csr_mtvec         (clint_csr_mtvec_o),
        .csr_mepc          (clint_csr_mepc_o),
        .csr_mstatus       (clint_csr_mstatus_o),
        .csr_mie           (clint_csr_mie_o),
        .we_o              (clint_we_i),
        .waddr_o           (clint_waddr_i),
        .raddr_o           (clint_raddr_i),
        .data_o            (clint_data_i),
        .int_addr_o        (clint_int_addr_i),
        .int_jump_o        (clint_int_jump_i),
        .int_assert_o      (clint_int_assert_i),
        .ext_int_req_i     (clint_ext_int_req),
        .S_AXI_ACLK        (OM1_AXI_ACLK),
        .S_AXI_ARESETN     (OM1_AXI_ARESETN),
        .S_AXI_AWID        (OM1_AXI_AWID),
        .S_AXI_AWADDR      (OM1_AXI_AWADDR[`CLINT_AXI_ADDR_WIDTH-1:0]),
        .S_AXI_AWLEN       (OM1_AXI_AWLEN),
        .S_AXI_AWSIZE      (OM1_AXI_AWSIZE),
        .S_AXI_AWBURST     (OM1_AXI_AWBURST),
        .S_AXI_AWLOCK      (OM1_AXI_AWLOCK),
        .S_AXI_AWCACHE     (OM1_AXI_AWCACHE),
        .S_AXI_AWPROT      (OM1_AXI_AWPROT),
        .S_AXI_AWQOS       (OM1_AXI_AWQOS),
        .S_AXI_AWVALID     (OM1_AXI_AWVALID),
        .S_AXI_AWREADY     (OM1_AXI_AWREADY),
        .S_AXI_WDATA       (OM1_AXI_WDATA),
        .S_AXI_WSTRB       (OM1_AXI_WSTRB),
        .S_AXI_WLAST       (OM1_AXI_WLAST),
        .S_AXI_WVALID      (OM1_AXI_WVALID),
        .S_AXI_WREADY      (OM1_AXI_WREADY),
        .S_AXI_BID         (OM1_AXI_BID),
        .S_AXI_BRESP       (OM1_AXI_BRESP),
        .S_AXI_BVALID      (OM1_AXI_BVALID),
        .S_AXI_BREADY      (OM1_AXI_BREADY),
        .S_AXI_ARID        (OM1_AXI_ARID),
        .S_AXI_ARADDR      (OM1_AXI_ARADDR[`CLINT_AXI_ADDR_WIDTH-1:0]),
        .S_AXI_ARLEN       (OM1_AXI_ARLEN),
        .S_AXI_ARSIZE      (OM1_AXI_ARSIZE),
        .S_AXI_ARBURST     (OM1_AXI_ARBURST),
        .S_AXI_ARLOCK      (OM1_AXI_ARLOCK),
        .S_AXI_ARCACHE     (OM1_AXI_ARCACHE),
        .S_AXI_ARPROT      (OM1_AXI_ARPROT),
        .S_AXI_ARQOS       (OM1_AXI_ARQOS),
        .S_AXI_ARVALID     (OM1_AXI_ARVALID),
        .S_AXI_ARREADY     (OM1_AXI_ARREADY),
        .S_AXI_RID         (OM1_AXI_RID),
        .S_AXI_RDATA       (OM1_AXI_RDATA),
        .S_AXI_RRESP       (OM1_AXI_RRESP),
        .S_AXI_RLAST       (OM1_AXI_RLAST),
        .S_AXI_RVALID      (OM1_AXI_RVALID),
        .S_AXI_RREADY      (OM1_AXI_RREADY)
    );

    // PLIC 汇聚外设中断，优先级寄存器通过独立 AXI-Lite 从端访问
    plic_top #(
        .C_S_AXI_ID_WIDTH  (`BUS_ID_WIDTH),
        .C_S_AXI_DATA_WIDTH(`BUS_DATA_WIDTH),
        .C_S_AXI_ADDR_WIDTH(`PLIC_ADDR_WIDTH)
    ) u_plic (
        .S_AXI_ACLK   (OM2_AXI_ACLK),
        .S_AXI_ARESETN(OM2_AXI_ARESETN),
        .S_AXI_AWID   (OM2_AXI_AWID),
        .S_AXI_AWADDR (OM2_AXI_AWADDR[`PLIC_ADDR_WIDTH-1:0]),
        .S_AXI_AWLEN  (OM2_AXI_AWLEN),
        .S_AXI_AWSIZE (OM2_AXI_AWSIZE),
        .S_AXI_AWBURST(OM2_AXI_AWBURST),
        .S_AXI_AWLOCK (OM2_AXI_AWLOCK),
        .S_AXI_AWCACHE(OM2_AXI_AWCACHE),
        .S_AXI_AWPROT (OM2_AXI_AWPROT),
        .S_AXI_AWQOS  (OM2_AXI_AWQOS),
        .S_AXI_AWVALID(OM2_AXI_AWVALID),
        .S_AXI_AWREADY(OM2_AXI_AWREADY),
        .S_AXI_WDATA  (OM2_AXI_WDATA),
        .S_AXI_WSTRB  (OM2_AXI_WSTRB),
        .S_AXI_WLAST  (OM2_AXI_WLAST),
        .S_AXI_WVALID (OM2_AXI_WVALID),
        .S_AXI_WREADY (OM2_AXI_WREADY),
        .S_AXI_BID    (OM2_AXI_BID),
        .S_AXI_BRESP  (OM2_AXI_BRESP),
        .S_AXI_BVALID (OM2_AXI_BVALID),
        .S_AXI_BREADY (OM2_AXI_BREADY),
        .S_AXI_ARID   (OM2_AXI_ARID),
        .S_AXI_ARADDR (OM2_AXI_ARADDR[`PLIC_ADDR_WIDTH-1:0]),
        .S_AXI_ARLEN  (OM2_AXI_ARLEN),
        .S_AXI_ARSIZE (OM2_AXI_ARSIZE),
        .S_AXI_ARBURST(OM2_AXI_ARBURST),
        .S_AXI_ARLOCK (OM2_AXI_ARLOCK),
        .S_AXI_ARCACHE(OM2_AXI_ARCACHE),
        .S_AXI_ARPROT (OM2_AXI_ARPROT),
        .S_AXI_ARQOS  (OM2_AXI_ARQOS),
        .S_AXI_ARVALID(OM2_AXI_ARVALID),
        .S_AXI_ARREADY(OM2_AXI_ARREADY),
        .S_AXI_RID    (OM2_AXI_RID),
        .S_AXI_RDATA  (OM2_AXI_RDATA),
        .S_AXI_RRESP  (OM2_AXI_RRESP),
        .S_AXI_RLAST  (OM2_AXI_RLAST),
        .S_AXI_RVALID (OM2_AXI_RVALID),
        .S_AXI_RREADY (OM2_AXI_RREADY),
        .irq_sources  (irq_vec),
        .irq_valid    (clint_ext_int_req)
    );

    // u_axi2apb 将互连提供的 AXI-Lite 读写请求转换为 APB 两拍访问，并把外设响应返回互连
    axi2apb #(
        .C_S_AXI_ID_WIDTH  (`BUS_ID_WIDTH),
        .C_S_AXI_DATA_WIDTH(`BUS_DATA_WIDTH),
        .C_S_AXI_ADDR_WIDTH(`APB_ADDR_WIDTH),
        .C_APB_ADDR_WIDTH  (`APB_SLAVE_ADDR_WIDTH)
    ) u_axi2apb (
        .S_AXI_ACLK   (S_AXI_ACLK),
        .S_AXI_ARESETN(S_AXI_ARESETN),
        .S_AXI_AWID   (S_AXI_AWID),
        .S_AXI_AWADDR (S_AXI_AWADDR[`APB_ADDR_WIDTH-1:0]),
        .S_AXI_AWLEN  (S_AXI_AWLEN),
        .S_AXI_AWSIZE (S_AXI_AWSIZE),
        .S_AXI_AWBURST(S_AXI_AWBURST),
        .S_AXI_AWLOCK (S_AXI_AWLOCK),
        .S_AXI_AWCACHE(S_AXI_AWCACHE),
        .S_AXI_AWPROT (S_AXI_AWPROT),
        .S_AXI_AWQOS  (S_AXI_AWQOS),
        .S_AXI_AWVALID(S_AXI_AWVALID),
        .S_AXI_AWREADY(S_AXI_AWREADY),
        .S_AXI_WDATA  (S_AXI_WDATA),
        .S_AXI_WSTRB  (S_AXI_WSTRB),
        .S_AXI_WLAST  (S_AXI_WLAST),
        .S_AXI_WVALID (S_AXI_WVALID),
        .S_AXI_WREADY (S_AXI_WREADY),
        .S_AXI_BID    (S_AXI_BID),
        .S_AXI_BRESP  (S_AXI_BRESP),
        .S_AXI_BVALID (S_AXI_BVALID),
        .S_AXI_BREADY (S_AXI_BREADY),
        .S_AXI_ARID   (S_AXI_ARID),
        .S_AXI_ARADDR (S_AXI_ARADDR[`APB_ADDR_WIDTH-1:0]),
        .S_AXI_ARLEN  (S_AXI_ARLEN),
        .S_AXI_ARSIZE (S_AXI_ARSIZE),
        .S_AXI_ARBURST(S_AXI_ARBURST),
        .S_AXI_ARLOCK (S_AXI_ARLOCK),
        .S_AXI_ARCACHE(S_AXI_ARCACHE),
        .S_AXI_ARPROT (S_AXI_ARPROT),
        .S_AXI_ARQOS  (S_AXI_ARQOS),
        .S_AXI_ARVALID(S_AXI_ARVALID),
        .S_AXI_ARREADY(S_AXI_ARREADY),
        .S_AXI_RID    (S_AXI_RID),
        .S_AXI_RDATA  (S_AXI_RDATA),
        .S_AXI_RRESP  (S_AXI_RRESP),
        .S_AXI_RLAST  (S_AXI_RLAST),
        .S_AXI_RVALID (S_AXI_RVALID),
        .S_AXI_RREADY (S_AXI_RREADY),
        .PSEL         (PSEL),
        .PENABLE      (PENABLE),
        .PADDR        (PADDR),
        .PWRITE       (PWRITE),
        .PWDATA       (PWDATA),
        .PRDATA       (PRDATA),
        .PREADY       (PREADY),
        .PSLVERR      (PSLVERR),
        .PCLK         (PCLK),
        .PRESETn      (PRESETn)
    );

`ifdef JYD_PLATFORM
    wire soc_dma_apb_select = 1'b0;
`else
    wire soc_dma_apb_select = ENABLE_SOC_DMA && PSEL[8];
`endif

    apb_soc_dma #(
        .ADDR_WIDTH(64),
        .ID_WIDTH(`BUS_ID_WIDTH)
    ) u_soc_dma (
        .clk_i(PCLK),
        .reset_n_i(PRESETn),
        .paddr_i(PADDR[11:0]),
        .pwdata_i(PWDATA),
        .pwrite_i(PWRITE),
        .psel_i(soc_dma_apb_select),
        .penable_i(PENABLE),
        .prdata_o(soc_dma_prdata),
        .pready_o(soc_dma_pready),
        .pslverr_o(soc_dma_pslverr),
        .irq_o(soc_dma_interrupt),
        .m_axi_awid_o(soc_dma_AWID),
        .m_axi_awaddr_o(soc_dma_AWADDR),
        .m_axi_awlen_o(soc_dma_AWLEN),
        .m_axi_awsize_o(soc_dma_AWSIZE),
        .m_axi_awburst_o(soc_dma_AWBURST),
        .m_axi_awlock_o(soc_dma_AWLOCK),
        .m_axi_awcache_o(soc_dma_AWCACHE),
        .m_axi_awprot_o(soc_dma_AWPROT),
        .m_axi_awqos_o(soc_dma_AWQOS),
        .m_axi_awvalid_o(soc_dma_AWVALID),
        .m_axi_awready_i(soc_dma_AWREADY),
        .m_axi_wdata_o(soc_dma_WDATA),
        .m_axi_wstrb_o(soc_dma_WSTRB),
        .m_axi_wlast_o(soc_dma_WLAST),
        .m_axi_wvalid_o(soc_dma_WVALID),
        .m_axi_wready_i(soc_dma_WREADY),
        .m_axi_bid_i(soc_dma_BID),
        .m_axi_bresp_i(soc_dma_BRESP),
        .m_axi_bvalid_i(soc_dma_BVALID),
        .m_axi_bready_o(soc_dma_BREADY),
        .m_axi_arid_o(soc_dma_ARID),
        .m_axi_araddr_o(soc_dma_ARADDR),
        .m_axi_arlen_o(soc_dma_ARLEN),
        .m_axi_arsize_o(soc_dma_ARSIZE),
        .m_axi_arburst_o(soc_dma_ARBURST),
        .m_axi_arlock_o(soc_dma_ARLOCK),
        .m_axi_arcache_o(soc_dma_ARCACHE),
        .m_axi_arprot_o(soc_dma_ARPROT),
        .m_axi_arqos_o(soc_dma_ARQOS),
        .m_axi_arvalid_o(soc_dma_ARVALID),
        .m_axi_arready_i(soc_dma_ARREADY),
        .m_axi_rid_i(soc_dma_RID),
        .m_axi_rdata_i(soc_dma_RDATA),
        .m_axi_rresp_i(soc_dma_RRESP),
        .m_axi_rlast_i(soc_dma_RLAST),
        .m_axi_rvalid_i(soc_dma_RVALID),
        .m_axi_rready_o(soc_dma_RREADY)
    );

`ifdef JYD_PLATFORM
    wire [39:0] jyd_virtual_seg;
    wire [31:0] jyd_seg_raw;
    wire [31:0] jyd_counter_ms;

    // JYD 竞赛 MMIO 外设位于 0x8020_0000
    jyd_perip_apb u_jyd_perip (
        .HCLK              (PCLK),
        .HRESETn           (PRESETn),
        .CNTCLK            (PCLK),
        .PADDR             (PADDR),
        .PWDATA            (PWDATA),
        .PWRITE            (PWRITE),
        .PSEL              (PSEL),
        .PENABLE           (PENABLE),
        .PRDATA            (PRDATA),
        .PREADY            (PREADY),
        .PSLVERR           (PSLVERR),
        .virtual_sw_input  ({gpio1_in_i, gpio0_in_i}),
        .virtual_key_input (gpio0_in_i[7:0]),
        .virtual_seg_output(jyd_virtual_seg),
        .virtual_seg_raw_output(jyd_seg_raw),
        .virtual_counter_ms_output(jyd_counter_ms),
        .virtual_led_output(gpio0_out_o)
    );

    assign gpio1_out_o = jyd_virtual_seg[31:0];
    assign gpio0_dir = 32'hffff_ffff;
    assign gpio1_dir = 32'hffff_ffff;
    assign uart0_txd_o = 1'b1;
    assign uart0_event = 1'b0;
    assign uart1_event = 1'b0;
    assign spi_events = 1'b0;
    assign i2c0_interrupt = 1'b0;
    assign i2c1_interrupt = 1'b0;
    assign gpio0_interrupt = 1'b0;
    assign gpio1_interrupt = 1'b0;
    assign timer_events = 4'b0;
`else
    // u_perip_top 依据各 ENABLE_PERIP_* 参数生成 APB 外设；关闭的槽位仍立即返回空闲响应
    perip_top #(
        .APB_DEV_COUNT       (`APB_DEV_COUNT),
        .APB_SLAVE_ADDR_WIDTH(`APB_SLAVE_ADDR_WIDTH),
        .BUS_DATA_WIDTH      (`BUS_DATA_WIDTH),
        .ENABLE_PERIP_TIMER  (ENABLE_PERIP_TIMER),
        .ENABLE_PERIP_SPI    (ENABLE_PERIP_SPI),
        .ENABLE_PERIP_I2C0   (ENABLE_PERIP_I2C0),
        .ENABLE_PERIP_I2C1   (ENABLE_PERIP_I2C1),
        .ENABLE_PERIP_UART0  (ENABLE_PERIP_UART0),
        .ENABLE_PERIP_UART1  (ENABLE_PERIP_UART1),
        .ENABLE_PERIP_GPIO0  (ENABLE_PERIP_GPIO0),
        .ENABLE_PERIP_GPIO1  (ENABLE_PERIP_GPIO1)
    ) u_perip_top (
        .HCLK             (PCLK),
        .HRESETn          (PRESETn),
        .PADDR            (PADDR),
        .PWDATA           (PWDATA),
        .PWRITE           (PWRITE),
        .PSEL             (PSEL),
        .PENABLE          (PENABLE),
        .PRDATA           (PRDATA),
        .PREADY           (PREADY),
        .PSLVERR          (PSLVERR),
        .external_slot8_prdata_i(soc_dma_prdata),
        .external_slot8_pready_i(soc_dma_pready),
        .external_slot8_pslverr_i(soc_dma_pslverr),
        // UART0 使用顶层的专用收发引脚和事件信号
        .uart0_rxd_i      (uart0_rxd_i),
        .uart0_txd_o      (uart0_txd_o),
        .uart0_event_o    (uart0_event),
        // 其余外设事件在此返回，以便上方 irq_vec 形成固定中断位序
        .uart1_event_o    (uart1_event),
        .spi_events_o     (spi_events),
        .i2c0_interrupt_o (i2c0_interrupt),
        .i2c1_interrupt_o (i2c1_interrupt),
        // GPIO0 同时提供普通引脚与专用外设复用引脚
        .gpio0_in_i       (gpio0_in_i),
        .gpio0_out_o      (gpio0_out_o),
        .gpio0_dir_o      (gpio0_dir),
        .gpio0_interrupt_o(gpio0_interrupt),
        // GPIO1 提供独立普通引脚，不参与专用外设复用
        .gpio1_in_i       (gpio1_in_i),
        .gpio1_out_o      (gpio1_out_o),
        .gpio1_dir_o      (gpio1_dir),
        .gpio1_interrupt_o(gpio1_interrupt),
        // 定时器使用低速时钟输入，并将四路事件返回 irq_vec
        .dft_cg_enable_i  (1'b0),
        .low_speed_clk_i  (low_speed_clk_i),
        .timer_events_o   (timer_events)
    );
`endif

    // GPIO 顶层方向端口连接 Xilinx TRI_T：取值一表示输入或高阻，而 APB GPIO
    // PADDIR 寄存器以取值一表示输出
    assign gpio0_dir_o = ~gpio0_dir;
    assign gpio1_dir_o = ~gpio1_dir;

    // u_axi_interconnect 对 CPU、NPU DMA 和通用 DMA 请求进行地址选择和目标级仲裁。
    axi_interconnect #(
        .C_AXI_ID_WIDTH  (`BUS_ID_WIDTH),
        .ENABLE_NPU_AXI(ENABLE_NPU_AXI),
        .ENABLE_SOC_DMA(ENABLE_SOC_DMA),
        .NPU_BASE_ADDR(NPU_BASE_ADDR), .NPU_ADDR_WIDTH(NPU_ADDR_WIDTH),
        .ENABLE_DDR_SIM(ENABLE_DDR_SIM),
        .DDR_SIM_BASE_ADDR(DDR_SIM_BASE_ADDR),
        .DDR_SIM_SIZE_BYTES(DDR_SIM_SIZE_BYTES),
        .DDR_SIM_ENABLE_TIMING(DDR_SIM_ENABLE_TIMING),
        .DDR_SIM_BANK_COUNT(DDR_SIM_BANK_COUNT),
        .DDR_SIM_ROW_BYTES(DDR_SIM_ROW_BYTES),
        .DDR_SIM_T_RCD(DDR_SIM_T_RCD), .DDR_SIM_T_CL(DDR_SIM_T_CL),
        .DDR_SIM_T_RP(DDR_SIM_T_RP), .DDR_SIM_T_CCD(DDR_SIM_T_CCD),
        .ENABLE_EXTERNAL_DDR(ENABLE_EXTERNAL_DDR),
        .C_AXI_DATA_WIDTH(`BUS_DATA_WIDTH),
        .C_AXI_ADDR_WIDTH(`BUS_ADDR_WIDTH),
        .AXI_PINGPONG_MASTER_STAGES(AXI_PINGPONG_MASTER_STAGES),
        .AXI_PINGPONG_SLAVE_STAGES (AXI_PINGPONG_SLAVE_STAGES),
        .ENABLE_ICACHE          (ENABLE_ICACHE),
        .ICACHE_ENTRIES         (ICACHE_ENTRIES),
        .ICACHE_WAYS            (ICACHE_WAYS),
        .ICACHE_OUTSTANDING_DEPTH(ICACHE_OUTSTANDING_DEPTH),
        .ICACHE_PREFETCH        (ICACHE_PREFETCH),
        .ENABLE_DCACHE          (ENABLE_DCACHE),
        .DCACHE_ENTRIES         (DCACHE_ENTRIES),
        .DCACHE_WAYS            (DCACHE_WAYS),
        .DCACHE_OUTSTANDING_DEPTH(DCACHE_OUTSTANDING_DEPTH),
        .DCACHE_PREFETCH        (DCACHE_PREFETCH)
    ) u_axi_interconnect (
        .clk  (clk),
        .rst_n(rst_n),
        .OM3_AXI_ACLK(),
        .OM3_AXI_ARESETN(),

        // M0 AXI4-Full instruction-read channel
        .M2_AXI_AWID(npu_dma_AWID),
        .M2_AXI_AWADDR(npu_dma_AWADDR),
        .M2_AXI_AWLEN(npu_dma_AWLEN),
        .M2_AXI_AWSIZE(npu_dma_AWSIZE),
        .M2_AXI_AWBURST(npu_dma_AWBURST),
        .M2_AXI_AWLOCK(npu_dma_AWLOCK),
        .M2_AXI_AWCACHE(npu_dma_AWCACHE),
        .M2_AXI_AWPROT(npu_dma_AWPROT),
        .M2_AXI_AWQOS(npu_dma_AWQOS),
        .M2_AXI_AWVALID(npu_dma_AWVALID),
        .M2_AXI_AWREADY(npu_dma_AWREADY),
        .M2_AXI_WDATA(npu_dma_WDATA),
        .M2_AXI_WSTRB(npu_dma_WSTRB),
        .M2_AXI_WLAST(npu_dma_WLAST),
        .M2_AXI_WVALID(npu_dma_WVALID),
        .M2_AXI_WREADY(npu_dma_WREADY),
        .M2_AXI_BID(npu_dma_BID),
        .M2_AXI_BRESP(npu_dma_BRESP),
        .M2_AXI_BVALID(npu_dma_BVALID),
        .M2_AXI_BREADY(npu_dma_BREADY),
        .M2_AXI_ARID(npu_dma_ARID),
        .M2_AXI_ARADDR(npu_dma_ARADDR),
        .M2_AXI_ARLEN(npu_dma_ARLEN),
        .M2_AXI_ARSIZE(npu_dma_ARSIZE),
        .M2_AXI_ARBURST(npu_dma_ARBURST),
        .M2_AXI_ARLOCK(npu_dma_ARLOCK),
        .M2_AXI_ARCACHE(npu_dma_ARCACHE),
        .M2_AXI_ARPROT(npu_dma_ARPROT),
        .M2_AXI_ARQOS(npu_dma_ARQOS),
        .M2_AXI_ARVALID(npu_dma_ARVALID),
        .M2_AXI_ARREADY(npu_dma_ARREADY),
        .M2_AXI_RID(npu_dma_RID),
        .M2_AXI_RDATA(npu_dma_RDATA),
        .M2_AXI_RRESP(npu_dma_RRESP),
        .M2_AXI_RLAST(npu_dma_RLAST),
        .M2_AXI_RVALID(npu_dma_RVALID),
        .M2_AXI_RREADY(npu_dma_RREADY),
        .M3_AXI_AWID(soc_dma_AWID),
        .M3_AXI_AWADDR(soc_dma_AWADDR),
        .M3_AXI_AWLEN(soc_dma_AWLEN),
        .M3_AXI_AWSIZE(soc_dma_AWSIZE),
        .M3_AXI_AWBURST(soc_dma_AWBURST),
        .M3_AXI_AWLOCK(soc_dma_AWLOCK),
        .M3_AXI_AWCACHE(soc_dma_AWCACHE),
        .M3_AXI_AWPROT(soc_dma_AWPROT),
        .M3_AXI_AWQOS(soc_dma_AWQOS),
        .M3_AXI_AWVALID(soc_dma_AWVALID),
        .M3_AXI_AWREADY(soc_dma_AWREADY),
        .M3_AXI_WDATA(soc_dma_WDATA),
        .M3_AXI_WSTRB(soc_dma_WSTRB),
        .M3_AXI_WLAST(soc_dma_WLAST),
        .M3_AXI_WVALID(soc_dma_WVALID),
        .M3_AXI_WREADY(soc_dma_WREADY),
        .M3_AXI_BID(soc_dma_BID),
        .M3_AXI_BRESP(soc_dma_BRESP),
        .M3_AXI_BVALID(soc_dma_BVALID),
        .M3_AXI_BREADY(soc_dma_BREADY),
        .M3_AXI_ARID(soc_dma_ARID),
        .M3_AXI_ARADDR(soc_dma_ARADDR),
        .M3_AXI_ARLEN(soc_dma_ARLEN),
        .M3_AXI_ARSIZE(soc_dma_ARSIZE),
        .M3_AXI_ARBURST(soc_dma_ARBURST),
        .M3_AXI_ARLOCK(soc_dma_ARLOCK),
        .M3_AXI_ARCACHE(soc_dma_ARCACHE),
        .M3_AXI_ARPROT(soc_dma_ARPROT),
        .M3_AXI_ARQOS(soc_dma_ARQOS),
        .M3_AXI_ARVALID(soc_dma_ARVALID),
        .M3_AXI_ARREADY(soc_dma_ARREADY),
        .M3_AXI_RID(soc_dma_RID),
        .M3_AXI_RDATA(soc_dma_RDATA),
        .M3_AXI_RRESP(soc_dma_RRESP),
        .M3_AXI_RLAST(soc_dma_RLAST),
        .M3_AXI_RVALID(soc_dma_RVALID),
        .M3_AXI_RREADY(soc_dma_RREADY),
        .OM3_AXI_AWID(npu_ctrl_AWID),
        .OM3_AXI_AWADDR(NPU_CTRL_AXI_AWADDR),
        .OM3_AXI_AWLEN(NPU_CTRL_AXI_AWLEN),
        .OM3_AXI_AWSIZE(NPU_CTRL_AXI_AWSIZE),
        .OM3_AXI_AWBURST(NPU_CTRL_AXI_AWBURST),
        .OM3_AXI_AWLOCK(NPU_CTRL_AXI_AWLOCK),
        .OM3_AXI_AWCACHE(NPU_CTRL_AXI_AWCACHE),
        .OM3_AXI_AWPROT(NPU_CTRL_AXI_AWPROT),
        .OM3_AXI_AWQOS(NPU_CTRL_AXI_AWQOS),
        .OM3_AXI_AWVALID(NPU_CTRL_AXI_AWVALID),
        .OM3_AXI_AWREADY(NPU_CTRL_AXI_AWREADY),
        .OM3_AXI_WDATA(NPU_CTRL_AXI_WDATA),
        .OM3_AXI_WSTRB(NPU_CTRL_AXI_WSTRB),
        .OM3_AXI_WLAST(NPU_CTRL_AXI_WLAST),
        .OM3_AXI_WVALID(NPU_CTRL_AXI_WVALID),
        .OM3_AXI_WREADY(NPU_CTRL_AXI_WREADY),
        .OM3_AXI_BID(NPU_CTRL_AXI_BID[`BUS_ID_WIDTH-1:0]),
        .OM3_AXI_BRESP(NPU_CTRL_AXI_BRESP),
        .OM3_AXI_BVALID(NPU_CTRL_AXI_BVALID),
        .OM3_AXI_BREADY(NPU_CTRL_AXI_BREADY),
        .OM3_AXI_ARID(npu_ctrl_ARID),
        .OM3_AXI_ARADDR(NPU_CTRL_AXI_ARADDR),
        .OM3_AXI_ARLEN(NPU_CTRL_AXI_ARLEN),
        .OM3_AXI_ARSIZE(NPU_CTRL_AXI_ARSIZE),
        .OM3_AXI_ARBURST(NPU_CTRL_AXI_ARBURST),
        .OM3_AXI_ARLOCK(NPU_CTRL_AXI_ARLOCK),
        .OM3_AXI_ARCACHE(NPU_CTRL_AXI_ARCACHE),
        .OM3_AXI_ARPROT(NPU_CTRL_AXI_ARPROT),
        .OM3_AXI_ARQOS(NPU_CTRL_AXI_ARQOS),
        .OM3_AXI_ARVALID(NPU_CTRL_AXI_ARVALID),
        .OM3_AXI_ARREADY(NPU_CTRL_AXI_ARREADY),
        .OM3_AXI_RID(NPU_CTRL_AXI_RID[`BUS_ID_WIDTH-1:0]),
        .OM3_AXI_RDATA(NPU_CTRL_AXI_RDATA),
        .OM3_AXI_RRESP(NPU_CTRL_AXI_RRESP),
        .OM3_AXI_RLAST(NPU_CTRL_AXI_RLAST),
        .OM3_AXI_RVALID(NPU_CTRL_AXI_RVALID),
        .OM3_AXI_RREADY(NPU_CTRL_AXI_RREADY),

        // Board-side DDR target (MIG) shares the external DDR address window.
        .DDR_AXI_AWID   (DDR_AXI_AWID),
        .DDR_AXI_AWADDR (DDR_AXI_AWADDR),
        .DDR_AXI_AWLEN  (DDR_AXI_AWLEN),
        .DDR_AXI_AWSIZE (DDR_AXI_AWSIZE),
        .DDR_AXI_AWBURST(DDR_AXI_AWBURST),
        .DDR_AXI_AWLOCK (DDR_AXI_AWLOCK),
        .DDR_AXI_AWCACHE(DDR_AXI_AWCACHE),
        .DDR_AXI_AWPROT (DDR_AXI_AWPROT),
        .DDR_AXI_AWQOS  (DDR_AXI_AWQOS),
        .DDR_AXI_AWVALID(DDR_AXI_AWVALID),
        .DDR_AXI_AWREADY(DDR_AXI_AWREADY),
        .DDR_AXI_WDATA  (DDR_AXI_WDATA),
        .DDR_AXI_WSTRB  (DDR_AXI_WSTRB),
        .DDR_AXI_WLAST  (DDR_AXI_WLAST),
        .DDR_AXI_WVALID (DDR_AXI_WVALID),
        .DDR_AXI_WREADY (DDR_AXI_WREADY),
        .DDR_AXI_BID    (DDR_AXI_BID),
        .DDR_AXI_BRESP  (DDR_AXI_BRESP),
        .DDR_AXI_BVALID (DDR_AXI_BVALID),
        .DDR_AXI_BREADY (DDR_AXI_BREADY),
        .DDR_AXI_ARID   (DDR_AXI_ARID),
        .DDR_AXI_ARADDR (DDR_AXI_ARADDR),
        .DDR_AXI_ARLEN  (DDR_AXI_ARLEN),
        .DDR_AXI_ARSIZE (DDR_AXI_ARSIZE),
        .DDR_AXI_ARBURST(DDR_AXI_ARBURST),
        .DDR_AXI_ARLOCK (DDR_AXI_ARLOCK),
        .DDR_AXI_ARCACHE(DDR_AXI_ARCACHE),
        .DDR_AXI_ARPROT (DDR_AXI_ARPROT),
        .DDR_AXI_ARQOS  (DDR_AXI_ARQOS),
        .DDR_AXI_ARVALID(DDR_AXI_ARVALID),
        .DDR_AXI_ARREADY(DDR_AXI_ARREADY),
        .DDR_AXI_RID    (DDR_AXI_RID),
        .DDR_AXI_RDATA  (DDR_AXI_RDATA),
        .DDR_AXI_RRESP  (DDR_AXI_RRESP),
        .DDR_AXI_RLAST  (DDR_AXI_RLAST),
        .DDR_AXI_RVALID (DDR_AXI_RVALID),
        .DDR_AXI_RREADY (DDR_AXI_RREADY),

        .M0_AXI_ARID   (M0_AXI_ARID),
        .M0_AXI_ARADDR (M0_AXI_ARADDR),
        .M0_AXI_ARLEN  (M0_AXI_ARLEN),
        .M0_AXI_ARSIZE (M0_AXI_ARSIZE),
        .M0_AXI_ARBURST(M0_AXI_ARBURST),
        .M0_AXI_ARLOCK (M0_AXI_ARLOCK),
        .M0_AXI_ARCACHE(M0_AXI_ARCACHE),
        .M0_AXI_ARPROT (M0_AXI_ARPROT),
        .M0_AXI_ARQOS  (M0_AXI_ARQOS),
        .M0_AXI_ARVALID(M0_AXI_ARVALID),
        .M0_AXI_ARREADY(M0_AXI_ARREADY),
        .M0_AXI_RID    (M0_AXI_RID),
        .M0_AXI_RDATA  (M0_AXI_RDATA),
        .M0_AXI_RRESP  (M0_AXI_RRESP),
        .M0_AXI_RLAST  (M0_AXI_RLAST),
        .M0_AXI_RVALID (M0_AXI_RVALID),
        .M0_AXI_RREADY (M0_AXI_RREADY),

        // M1 AXI4-Full data channel
        .M1_AXI_AWID   (M1_AXI_AWID),
        .M1_AXI_AWADDR (M1_AXI_AWADDR),
        .M1_AXI_AWLEN  (M1_AXI_AWLEN),
        .M1_AXI_AWSIZE (M1_AXI_AWSIZE),
        .M1_AXI_AWBURST(M1_AXI_AWBURST),
        .M1_AXI_AWLOCK (M1_AXI_AWLOCK),
        .M1_AXI_AWCACHE(M1_AXI_AWCACHE),
        .M1_AXI_AWPROT (M1_AXI_AWPROT),
        .M1_AXI_AWQOS  (M1_AXI_AWQOS),
        .M1_AXI_AWVALID(M1_AXI_AWVALID),
        .M1_AXI_AWREADY(M1_AXI_AWREADY),
        .M1_AXI_WDATA  (M1_AXI_WDATA),
        .M1_AXI_WSTRB  (M1_AXI_WSTRB),
        .M1_AXI_WLAST  (M1_AXI_WLAST),
        .M1_AXI_WVALID (M1_AXI_WVALID),
        .M1_AXI_WREADY (M1_AXI_WREADY),
        .M1_AXI_BID    (M1_AXI_BID),
        .M1_AXI_BRESP  (M1_AXI_BRESP),
        .M1_AXI_BVALID (M1_AXI_BVALID),
        .M1_AXI_BREADY (M1_AXI_BREADY),
        .M1_AXI_ARID   (M1_AXI_ARID),
        .M1_AXI_ARADDR (M1_AXI_ARADDR),
        .M1_AXI_ARLEN  (M1_AXI_ARLEN),
        .M1_AXI_ARSIZE (M1_AXI_ARSIZE),
        .M1_AXI_ARBURST(M1_AXI_ARBURST),
        .M1_AXI_ARLOCK (M1_AXI_ARLOCK),
        .M1_AXI_ARCACHE(M1_AXI_ARCACHE),
        .M1_AXI_ARPROT (M1_AXI_ARPROT),
        .M1_AXI_ARQOS  (M1_AXI_ARQOS),
        .M1_AXI_ARVALID(M1_AXI_ARVALID),
        .M1_AXI_ARREADY(M1_AXI_ARREADY),
        .M1_AXI_RID    (M1_AXI_RID),
        .M1_AXI_RDATA  (M1_AXI_RDATA),
        .M1_AXI_RRESP  (M1_AXI_RRESP),
        .M1_AXI_RLAST  (M1_AXI_RLAST),
        .M1_AXI_RVALID (M1_AXI_RVALID),
        .M1_AXI_RREADY (M1_AXI_RREADY),

        // IMEM_AXI_* 原生 AXI4-Full 指令存储器端口
        .IMEM_AXI_AWID   (IMEM_AXI_AWID),
        .IMEM_AXI_AWADDR (IMEM_AXI_AWADDR),
        .IMEM_AXI_AWLEN  (IMEM_AXI_AWLEN),
        .IMEM_AXI_AWSIZE (IMEM_AXI_AWSIZE),
        .IMEM_AXI_AWBURST(IMEM_AXI_AWBURST),
        .IMEM_AXI_AWLOCK (IMEM_AXI_AWLOCK),
        .IMEM_AXI_AWCACHE(IMEM_AXI_AWCACHE),
        .IMEM_AXI_AWPROT (IMEM_AXI_AWPROT),
        .IMEM_AXI_AWQOS  (IMEM_AXI_AWQOS),
        .IMEM_AXI_AWVALID(IMEM_AXI_AWVALID),
        .IMEM_AXI_AWREADY(IMEM_AXI_AWREADY),
        .IMEM_AXI_WDATA  (IMEM_AXI_WDATA),
        .IMEM_AXI_WSTRB  (IMEM_AXI_WSTRB),
        .IMEM_AXI_WLAST  (IMEM_AXI_WLAST),
        .IMEM_AXI_WVALID (IMEM_AXI_WVALID),
        .IMEM_AXI_WREADY (IMEM_AXI_WREADY),
        .IMEM_AXI_BID    (IMEM_AXI_BID),
        .IMEM_AXI_BRESP  (IMEM_AXI_BRESP),
        .IMEM_AXI_BVALID (IMEM_AXI_BVALID),
        .IMEM_AXI_BREADY (IMEM_AXI_BREADY),
        .IMEM_AXI_ARID   (IMEM_AXI_ARID),
        .IMEM_AXI_ARADDR (IMEM_AXI_ARADDR),
        .IMEM_AXI_ARLEN  (IMEM_AXI_ARLEN),
        .IMEM_AXI_ARSIZE (IMEM_AXI_ARSIZE),
        .IMEM_AXI_ARBURST(IMEM_AXI_ARBURST),
        .IMEM_AXI_ARLOCK (IMEM_AXI_ARLOCK),
        .IMEM_AXI_ARCACHE(IMEM_AXI_ARCACHE),
        .IMEM_AXI_ARPROT (IMEM_AXI_ARPROT),
        .IMEM_AXI_ARQOS  (IMEM_AXI_ARQOS),
        .IMEM_AXI_ARVALID(IMEM_AXI_ARVALID),
        .IMEM_AXI_ARREADY(IMEM_AXI_ARREADY),
        .IMEM_AXI_RID    (IMEM_AXI_RID),
        .IMEM_AXI_RDATA  (IMEM_AXI_RDATA),
        .IMEM_AXI_RRESP  (IMEM_AXI_RRESP),
        .IMEM_AXI_RLAST  (IMEM_AXI_RLAST),
        .IMEM_AXI_RVALID (IMEM_AXI_RVALID),
        .IMEM_AXI_RREADY (IMEM_AXI_RREADY),
        .IMEM_AXI_RDATA_RAW          (IMEM_AXI_RDATA),
        .IMEM_AXI_RDATA_FIFO_HEAD    ('0),
        .IMEM_AXI_RDATA_FIFO_NONEMPTY(1'b0),

        // DMEM_AXI_* 原生 AXI4-Full 数据存储器端口
        .DMEM_AXI_AWID   (DMEM_AXI_AWID),
        .DMEM_AXI_AWADDR (DMEM_AXI_AWADDR),
        .DMEM_AXI_AWLEN  (DMEM_AXI_AWLEN),
        .DMEM_AXI_AWSIZE (DMEM_AXI_AWSIZE),
        .DMEM_AXI_AWBURST(DMEM_AXI_AWBURST),
        .DMEM_AXI_AWLOCK (DMEM_AXI_AWLOCK),
        .DMEM_AXI_AWCACHE(DMEM_AXI_AWCACHE),
        .DMEM_AXI_AWPROT (DMEM_AXI_AWPROT),
        .DMEM_AXI_AWQOS  (DMEM_AXI_AWQOS),
        .DMEM_AXI_AWVALID(DMEM_AXI_AWVALID),
        .DMEM_AXI_AWREADY(DMEM_AXI_AWREADY),
        .DMEM_AXI_WDATA  (DMEM_AXI_WDATA),
        .DMEM_AXI_WSTRB  (DMEM_AXI_WSTRB),
        .DMEM_AXI_WLAST  (DMEM_AXI_WLAST),
        .DMEM_AXI_WVALID (DMEM_AXI_WVALID),
        .DMEM_AXI_WREADY (DMEM_AXI_WREADY),
        .DMEM_AXI_BID    (DMEM_AXI_BID),
        .DMEM_AXI_BRESP  (DMEM_AXI_BRESP),
        .DMEM_AXI_BVALID (DMEM_AXI_BVALID),
        .DMEM_AXI_BREADY (DMEM_AXI_BREADY),
        .DMEM_AXI_ARID   (DMEM_AXI_ARID),
        .DMEM_AXI_ARADDR (DMEM_AXI_ARADDR),
        .DMEM_AXI_ARLEN  (DMEM_AXI_ARLEN),
        .DMEM_AXI_ARSIZE (DMEM_AXI_ARSIZE),
        .DMEM_AXI_ARBURST(DMEM_AXI_ARBURST),
        .DMEM_AXI_ARLOCK (DMEM_AXI_ARLOCK),
        .DMEM_AXI_ARCACHE(DMEM_AXI_ARCACHE),
        .DMEM_AXI_ARPROT (DMEM_AXI_ARPROT),
        .DMEM_AXI_ARQOS  (DMEM_AXI_ARQOS),
        .DMEM_AXI_ARVALID(DMEM_AXI_ARVALID),
        .DMEM_AXI_ARREADY(DMEM_AXI_ARREADY),
        .DMEM_AXI_RID    (DMEM_AXI_RID),
        .DMEM_AXI_RDATA  (DMEM_AXI_RDATA),
        .DMEM_AXI_RRESP  (DMEM_AXI_RRESP),
        .DMEM_AXI_RLAST  (DMEM_AXI_RLAST),
        .DMEM_AXI_RVALID (DMEM_AXI_RVALID),
        .DMEM_AXI_RREADY (DMEM_AXI_RREADY),

        // OM0_AXI_* 连接 AXI2APB 桥，承载软件对 APB 外设窗口的读写访问
        .OM0_AXI_ACLK   (S_AXI_ACLK),
        .OM0_AXI_ARESETN(S_AXI_ARESETN),
        .OM0_AXI_AWID   (S_AXI_AWID),
        .OM0_AXI_AWADDR (S_AXI_AWADDR),
        .OM0_AXI_AWLEN  (S_AXI_AWLEN),
        .OM0_AXI_AWSIZE (S_AXI_AWSIZE),
        .OM0_AXI_AWBURST(S_AXI_AWBURST),
        .OM0_AXI_AWLOCK (S_AXI_AWLOCK),
        .OM0_AXI_AWCACHE(S_AXI_AWCACHE),
        .OM0_AXI_AWPROT (S_AXI_AWPROT),
        .OM0_AXI_AWQOS  (S_AXI_AWQOS),
        .OM0_AXI_AWVALID(S_AXI_AWVALID),
        .OM0_AXI_AWREADY(S_AXI_AWREADY),
        .OM0_AXI_WDATA  (S_AXI_WDATA),
        .OM0_AXI_WSTRB  (S_AXI_WSTRB),
        .OM0_AXI_WLAST  (S_AXI_WLAST),
        .OM0_AXI_WVALID (S_AXI_WVALID),
        .OM0_AXI_WREADY (S_AXI_WREADY),
        .OM0_AXI_BID    (S_AXI_BID),
        .OM0_AXI_BRESP  (S_AXI_BRESP),
        .OM0_AXI_BVALID (S_AXI_BVALID),
        .OM0_AXI_BREADY (S_AXI_BREADY),
        .OM0_AXI_ARID   (S_AXI_ARID),
        .OM0_AXI_ARADDR (S_AXI_ARADDR),
        .OM0_AXI_ARLEN  (S_AXI_ARLEN),
        .OM0_AXI_ARSIZE (S_AXI_ARSIZE),
        .OM0_AXI_ARBURST(S_AXI_ARBURST),
        .OM0_AXI_ARLOCK (S_AXI_ARLOCK),
        .OM0_AXI_ARCACHE(S_AXI_ARCACHE),
        .OM0_AXI_ARPROT (S_AXI_ARPROT),
        .OM0_AXI_ARQOS  (S_AXI_ARQOS),
        .OM0_AXI_ARVALID(S_AXI_ARVALID),
        .OM0_AXI_ARREADY(S_AXI_ARREADY),
        .OM0_AXI_RID    (S_AXI_RID),
        .OM0_AXI_RDATA  (S_AXI_RDATA),
        .OM0_AXI_RRESP  (S_AXI_RRESP),
        .OM0_AXI_RLAST  (S_AXI_RLAST),
        .OM0_AXI_RVALID (S_AXI_RVALID),
        .OM0_AXI_RREADY (S_AXI_RREADY),

        // OM1_AXI_* 连接 CLINT，从而允许软件读写本地中断和定时器寄存器
        .OM1_AXI_ACLK   (OM1_AXI_ACLK),
        .OM1_AXI_ARESETN(OM1_AXI_ARESETN),
        .OM1_AXI_AWID   (OM1_AXI_AWID),
        .OM1_AXI_AWADDR (OM1_AXI_AWADDR),
        .OM1_AXI_AWLEN  (OM1_AXI_AWLEN),
        .OM1_AXI_AWSIZE (OM1_AXI_AWSIZE),
        .OM1_AXI_AWBURST(OM1_AXI_AWBURST),
        .OM1_AXI_AWLOCK (OM1_AXI_AWLOCK),
        .OM1_AXI_AWCACHE(OM1_AXI_AWCACHE),
        .OM1_AXI_AWPROT (OM1_AXI_AWPROT),
        .OM1_AXI_AWQOS  (OM1_AXI_AWQOS),
        .OM1_AXI_AWVALID(OM1_AXI_AWVALID),
        .OM1_AXI_AWREADY(OM1_AXI_AWREADY),
        .OM1_AXI_WDATA  (OM1_AXI_WDATA),
        .OM1_AXI_WSTRB  (OM1_AXI_WSTRB),
        .OM1_AXI_WLAST  (OM1_AXI_WLAST),
        .OM1_AXI_WVALID (OM1_AXI_WVALID),
        .OM1_AXI_WREADY (OM1_AXI_WREADY),
        .OM1_AXI_BID    (OM1_AXI_BID),
        .OM1_AXI_BRESP  (OM1_AXI_BRESP),
        .OM1_AXI_BVALID (OM1_AXI_BVALID),
        .OM1_AXI_BREADY (OM1_AXI_BREADY),
        .OM1_AXI_ARID   (OM1_AXI_ARID),
        .OM1_AXI_ARADDR (OM1_AXI_ARADDR),
        .OM1_AXI_ARLEN  (OM1_AXI_ARLEN),
        .OM1_AXI_ARSIZE (OM1_AXI_ARSIZE),
        .OM1_AXI_ARBURST(OM1_AXI_ARBURST),
        .OM1_AXI_ARLOCK (OM1_AXI_ARLOCK),
        .OM1_AXI_ARCACHE(OM1_AXI_ARCACHE),
        .OM1_AXI_ARPROT (OM1_AXI_ARPROT),
        .OM1_AXI_ARQOS  (OM1_AXI_ARQOS),
        .OM1_AXI_ARVALID(OM1_AXI_ARVALID),
        .OM1_AXI_ARREADY(OM1_AXI_ARREADY),
        .OM1_AXI_RID    (OM1_AXI_RID),
        .OM1_AXI_RDATA  (OM1_AXI_RDATA),
        .OM1_AXI_RRESP  (OM1_AXI_RRESP),
        .OM1_AXI_RLAST  (OM1_AXI_RLAST),
        .OM1_AXI_RVALID (OM1_AXI_RVALID),
        .OM1_AXI_RREADY (OM1_AXI_RREADY),

        // OM2_AXI_* 连接 PLIC，从而允许软件读写外部中断控制寄存器
        .OM2_AXI_ACLK   (OM2_AXI_ACLK),
        .OM2_AXI_ARESETN(OM2_AXI_ARESETN),
        .OM2_AXI_AWID   (OM2_AXI_AWID),
        .OM2_AXI_AWADDR (OM2_AXI_AWADDR),
        .OM2_AXI_AWLEN  (OM2_AXI_AWLEN),
        .OM2_AXI_AWSIZE (OM2_AXI_AWSIZE),
        .OM2_AXI_AWBURST(OM2_AXI_AWBURST),
        .OM2_AXI_AWLOCK (OM2_AXI_AWLOCK),
        .OM2_AXI_AWCACHE(OM2_AXI_AWCACHE),
        .OM2_AXI_AWPROT (OM2_AXI_AWPROT),
        .OM2_AXI_AWQOS  (OM2_AXI_AWQOS),
        .OM2_AXI_AWVALID(OM2_AXI_AWVALID),
        .OM2_AXI_AWREADY(OM2_AXI_AWREADY),
        .OM2_AXI_WDATA  (OM2_AXI_WDATA),
        .OM2_AXI_WSTRB  (OM2_AXI_WSTRB),
        .OM2_AXI_WLAST  (OM2_AXI_WLAST),
        .OM2_AXI_WVALID (OM2_AXI_WVALID),
        .OM2_AXI_WREADY (OM2_AXI_WREADY),
        .OM2_AXI_BID    (OM2_AXI_BID),
        .OM2_AXI_BRESP  (OM2_AXI_BRESP),
        .OM2_AXI_BVALID (OM2_AXI_BVALID),
        .OM2_AXI_BREADY (OM2_AXI_BREADY),
        .OM2_AXI_ARID   (OM2_AXI_ARID),
        .OM2_AXI_ARADDR (OM2_AXI_ARADDR),
        .OM2_AXI_ARLEN  (OM2_AXI_ARLEN),
        .OM2_AXI_ARSIZE (OM2_AXI_ARSIZE),
        .OM2_AXI_ARBURST(OM2_AXI_ARBURST),
        .OM2_AXI_ARLOCK (OM2_AXI_ARLOCK),
        .OM2_AXI_ARCACHE(OM2_AXI_ARCACHE),
        .OM2_AXI_ARPROT (OM2_AXI_ARPROT),
        .OM2_AXI_ARQOS  (OM2_AXI_ARQOS),
        .OM2_AXI_ARVALID(OM2_AXI_ARVALID),
        .OM2_AXI_ARREADY(OM2_AXI_ARREADY),
        .OM2_AXI_RID    (OM2_AXI_RID),
        .OM2_AXI_RDATA  (OM2_AXI_RDATA),
        .OM2_AXI_RRESP  (OM2_AXI_RRESP),
        .OM2_AXI_RLAST  (OM2_AXI_RLAST),
        .OM2_AXI_RVALID (OM2_AXI_RVALID),
        .OM2_AXI_RREADY (OM2_AXI_RREADY),

    // 此片上系统变体没有调试模块 AXI-Lite 从端，所有调试从端到主端的输入都绑定为确定且不接收的值
    // 互连地址译码不能留下 Z 或 X，也不能接收指向无法返回响应的调试窗口 AR 请求
        .DM_AXI_AWID   (),
        .DM_AXI_AWADDR (),
        .DM_AXI_AWLEN  (),
        .DM_AXI_AWSIZE (),
        .DM_AXI_AWBURST(),
        .DM_AXI_AWLOCK (),
        .DM_AXI_AWCACHE(),
        .DM_AXI_AWPROT (),
        .DM_AXI_AWQOS  (),
        .DM_AXI_AWVALID(),
        .DM_AXI_AWREADY(1'b0),
        .DM_AXI_WDATA  (),
        .DM_AXI_WSTRB  (),
        .DM_AXI_WLAST  (),
        .DM_AXI_WVALID (),
        .DM_AXI_WREADY (1'b0),
        .DM_AXI_BID    ('0),
        .DM_AXI_BRESP  (2'b00),
        .DM_AXI_BVALID (1'b0),
        .DM_AXI_BREADY (),
        .DM_AXI_ARID   (),
        .DM_AXI_ARADDR (),
        .DM_AXI_ARLEN  (),
        .DM_AXI_ARSIZE (),
        .DM_AXI_ARBURST(),
        .DM_AXI_ARLOCK (),
        .DM_AXI_ARCACHE(),
        .DM_AXI_ARPROT (),
        .DM_AXI_ARQOS  (),
        .DM_AXI_ARVALID(),
        .DM_AXI_ARREADY(1'b0),
        .DM_AXI_RID    ('0),
        .DM_AXI_RDATA  ('0),
        .DM_AXI_RRESP  (2'b00),
        .DM_AXI_RLAST  (1'b1),
        .DM_AXI_RVALID (1'b0),
        .DM_AXI_RREADY ()
    );

    itcm_wrapper #(
        .ADDR_WIDTH        (`ITCM_ADDR_WIDTH),
        .DATA_WIDTH        (`BUS_DATA_WIDTH),
        .C_S_AXI_ID_WIDTH  (`BUS_ID_WIDTH),
        .C_S_AXI_ADDR_WIDTH(`ITCM_ADDR_WIDTH),
        .INIT_MEM          (INIT_ITCM),
        .INIT_FILE         (ITCM_INIT_FILE)
    ) u_imem (
        .clk(clk),
        .rst_n(rst_n),
        .itcm_req_i(itcm_req),
        .itcm_addr_i(itcm_addr),
        .itcm_gnt_o(itcm_gnt),
        .itcm_rdata_o(itcm_rdata),
        .itcm_rvalid_o(itcm_rvalid),
        .S_AXI_AWID   (IMEM_AXI_AWID),
        .S_AXI_AWADDR (IMEM_AXI_AWADDR[`ITCM_ADDR_WIDTH-1:0]),
        .S_AXI_AWLEN  (IMEM_AXI_AWLEN),
        .S_AXI_AWSIZE (IMEM_AXI_AWSIZE),
        .S_AXI_AWBURST(IMEM_AXI_AWBURST),
        .S_AXI_AWVALID(IMEM_AXI_AWVALID),
        .S_AXI_AWREADY(IMEM_AXI_AWREADY),
        .S_AXI_WDATA  (IMEM_AXI_WDATA),
        .S_AXI_WSTRB  (IMEM_AXI_WSTRB),
        .S_AXI_WLAST  (IMEM_AXI_WLAST),
        .S_AXI_WVALID (IMEM_AXI_WVALID),
        .S_AXI_WREADY (IMEM_AXI_WREADY),
        .S_AXI_BID    (IMEM_AXI_BID),
        .S_AXI_BRESP  (IMEM_AXI_BRESP),
        .S_AXI_BVALID (IMEM_AXI_BVALID),
        .S_AXI_BREADY (IMEM_AXI_BREADY),
        .S_AXI_ARID   (IMEM_AXI_ARID),
        .S_AXI_ARADDR (IMEM_AXI_ARADDR[`ITCM_ADDR_WIDTH-1:0]),
        .S_AXI_ARLEN  (IMEM_AXI_ARLEN),
        .S_AXI_ARSIZE (IMEM_AXI_ARSIZE),
        .S_AXI_ARBURST(IMEM_AXI_ARBURST),
        .S_AXI_ARVALID(IMEM_AXI_ARVALID),
        .S_AXI_ARREADY(IMEM_AXI_ARREADY),
        .S_AXI_RID    (IMEM_AXI_RID),
        .S_AXI_RDATA  (IMEM_AXI_RDATA),
        .S_AXI_RRESP  (IMEM_AXI_RRESP),
        .S_AXI_RLAST  (IMEM_AXI_RLAST),
        .S_AXI_RVALID (IMEM_AXI_RVALID),
        .S_AXI_RREADY (IMEM_AXI_RREADY)
    );

    wire [`BUS_ID_WIDTH-1:0] dtcm_axi_rid;
    wire [`BUS_DATA_WIDTH-1:0] dtcm_axi_rdata;
    wire [1:0] dtcm_axi_rresp;
    wire dtcm_axi_rlast, dtcm_axi_rvalid, dtcm_axi_rready;

    // 可选寄存级仅作用于 AXI 读响应，内核本地读端口仍为同步一拍。
    axi_channel_fifo #(
        .DATA_WIDTH(`BUS_ID_WIDTH + `BUS_DATA_WIDTH + 3),
        .STAGES(int'(DTCM_REGISTER_RDATA))
    ) u_dtcm_read_fifo (
        .clk(clk),
        .rst_n(rst_n),
        .in_valid(dtcm_axi_rvalid),
        .in_ready(dtcm_axi_rready),
        .in_data({dtcm_axi_rid, dtcm_axi_rdata, dtcm_axi_rresp, dtcm_axi_rlast}),
        .out_valid(DMEM_AXI_RVALID),
        .out_ready(DMEM_AXI_RREADY),
        .out_data({DMEM_AXI_RID, DMEM_AXI_RDATA, DMEM_AXI_RRESP, DMEM_AXI_RLAST})
    );

    dtcm_wrapper #(
        .ADDR_WIDTH        (`DTCM_ADDR_WIDTH),
        .DATA_WIDTH        (`BUS_DATA_WIDTH),
        .C_S_AXI_ID_WIDTH  (`BUS_ID_WIDTH),
        .C_S_AXI_ADDR_WIDTH(`DTCM_ADDR_WIDTH),
        .INIT_MEM          (INIT_DTCM),
        .INIT_FILE         (DTCM_INIT_FILE)
    ) u_dmem (
        .clk(clk),
        .rst_n(rst_n),
        .dtcm_re_i(dtcm_re),
        .dtcm_raddr_i(dtcm_raddr),
        .dtcm_rdata_o(dtcm_rdata),
        .dtcm_rvalid_o(dtcm_rvalid),
        .dtcm_we_i(dtcm_we),
        .dtcm_wstrb_i(dtcm_wstrb),
        .dtcm_waddr_i(dtcm_waddr),
        .dtcm_wdata_i(dtcm_wdata),
        .dtcm_gnt_o(dtcm_gnt),
        .dtcm_axi_rd_busy_o(dtcm_axi_rd_busy),
        .S_AXI_AWID   (DMEM_AXI_AWID),
        .S_AXI_AWADDR (DMEM_AXI_AWADDR[`DTCM_ADDR_WIDTH-1:0]),
        .S_AXI_AWLEN  (DMEM_AXI_AWLEN),
        .S_AXI_AWSIZE (DMEM_AXI_AWSIZE),
        .S_AXI_AWBURST(DMEM_AXI_AWBURST),
        .S_AXI_AWVALID(DMEM_AXI_AWVALID),
        .S_AXI_AWREADY(DMEM_AXI_AWREADY),
        .S_AXI_WDATA  (DMEM_AXI_WDATA),
        .S_AXI_WSTRB  (DMEM_AXI_WSTRB),
        .S_AXI_WLAST  (DMEM_AXI_WLAST),
        .S_AXI_WVALID (DMEM_AXI_WVALID),
        .S_AXI_WREADY (DMEM_AXI_WREADY),
        .S_AXI_BID    (DMEM_AXI_BID),
        .S_AXI_BRESP  (DMEM_AXI_BRESP),
        .S_AXI_BVALID (DMEM_AXI_BVALID),
        .S_AXI_BREADY (DMEM_AXI_BREADY),
        .S_AXI_ARID   (DMEM_AXI_ARID),
        .S_AXI_ARADDR (DMEM_AXI_ARADDR[`DTCM_ADDR_WIDTH-1:0]),
        .S_AXI_ARLEN  (DMEM_AXI_ARLEN),
        .S_AXI_ARSIZE (DMEM_AXI_ARSIZE),
        .S_AXI_ARBURST(DMEM_AXI_ARBURST),
        .S_AXI_ARVALID(DMEM_AXI_ARVALID),
        .S_AXI_ARREADY(DMEM_AXI_ARREADY),
        .S_AXI_RID    (dtcm_axi_rid),
        .S_AXI_RDATA  (dtcm_axi_rdata),
        .S_AXI_RRESP  (dtcm_axi_rresp),
        .S_AXI_RLAST  (dtcm_axi_rlast),
        .S_AXI_RVALID (dtcm_axi_rvalid),
        .S_AXI_RREADY (dtcm_axi_rready)
    );

endmodule
