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

// -----------------------------------------------------------------------------
// 面向片上存储与外设的原生 AXI4-Full 互连
// -----------------------------------------------------------------------------
// M0 是取指使用的只读主端，M1 是数据和系统访问使用的读写主端
// M2 是 NPU DMA，M3 是 SoC 通用 DMA；M2/M3 只访问 DTCM/DDR
// M0 和 M1 共享 IMEM/ITCM 读端，M1 优先
// M1 还可访问 DMEM、调试模块、APB、CLINT 和 PLIC
// 每个从端保存未完成事务计数和响应选择状态，使 R、W、B 通道在主端 stall 时返回正确主端
// 本模块不实例化 RAM，只将 IMEM 和 DMEM 作为 AXI4-Full 从端口导出
// ICache、DCache 和乒乓缓冲保留为可选性能模块；基础路径不经过协议转换。
// -----------------------------------------------------------------------------
module axi_interconnect #(
    parameter int C_AXI_ID_WIDTH   = 2,
    parameter int C_AXI_DATA_WIDTH = 32,
    parameter int C_AXI_ADDR_WIDTH = 32,
    // 两个设置分别控制 crossbar 的 master/slave 边界；每个边界的
    // AW、W、B、AR、R 五通道都使用相同的准确 FIFO 深度。
    parameter int AXI_PINGPONG_MASTER_STAGES = 0,
    parameter int AXI_PINGPONG_SLAVE_STAGES  = 0,
    // 外部 ICache/DCache 与 LSU 热缓存互不依赖
    // ICache 服务 M0 指令访问，DCache 服务 M1 数据访问
    parameter bit ENABLE_ICACHE = 1'b0,
    parameter int ICACHE_ENTRIES = 64,
    parameter int ICACHE_WAYS = 1,
    parameter int ICACHE_OUTSTANDING_DEPTH = 2,
    parameter bit ICACHE_PREFETCH = 1'b1,
    parameter bit ENABLE_DCACHE = 1'b0,
    parameter int DCACHE_ENTRIES = 64,
    parameter int DCACHE_WAYS = 2,
    parameter int DCACHE_OUTSTANDING_DEPTH = 2,
    parameter bit DCACHE_PREFETCH = 1'b0,
    // M2 is the NPU DMA master, M3 is the SoC general DMA master, and OM3 is
    // the NPU control target.  Defaults keep optional attachments inert.
    parameter bit ENABLE_NPU_AXI = 1'b0,
    parameter bit ENABLE_SOC_DMA = 1'b0,
    parameter logic [C_AXI_ADDR_WIDTH-1:0] NPU_BASE_ADDR = 32'h9000_0000,
    parameter int unsigned NPU_ADDR_WIDTH = 24,
    // Optional sparse behavioural DDR target.  It is deliberately a separate
    // target from OM0..OM3 so external-memory experiments never perturb the
    // APB, interrupt-controller, or NPU-control address paths.  The 64 GiB
    // base keeps even the maximum 16 GiB aperture above those low windows.
    parameter bit ENABLE_DDR_SIM = 1'b0,
    parameter logic [C_AXI_ADDR_WIDTH-1:0] DDR_SIM_BASE_ADDR = 64'h0000_0010_0000_0000,
    parameter logic [63:0] DDR_SIM_SIZE_BYTES = 64'd2 * 1024 * 1024 * 1024,
    parameter bit DDR_SIM_ENABLE_TIMING = 1'b1,
    parameter int unsigned DDR_SIM_BANK_COUNT = 8,
    parameter int unsigned DDR_SIM_ROW_BYTES = 8192,
    parameter int unsigned DDR_SIM_T_RCD = 6,
    parameter int unsigned DDR_SIM_T_CL = 6,
    parameter int unsigned DDR_SIM_T_RP = 6,
    parameter int unsigned DDR_SIM_T_CCD = 2,
    // Export the decoded DDR window to a board-side AXI slave such as MIG.
    // Disabled by default so the existing simulation/OOC integration is
    // unchanged.
    parameter bit ENABLE_EXTERNAL_DDR = 1'b0
) (
    // clk 驱动互连中的所有选择寄存器和计数器；rst_n 为低时清空在途事务状态
    input wire clk,
    input wire rst_n,

    // Master 0: AXI4-Full read interface
    input  wire [C_AXI_ID_WIDTH-1:0]   M0_AXI_ARID,
    input  wire [C_AXI_ADDR_WIDTH-1:0] M0_AXI_ARADDR,
    input  wire [7:0]                  M0_AXI_ARLEN,
    input  wire [2:0]                  M0_AXI_ARSIZE,
    input  wire [1:0]                  M0_AXI_ARBURST,
    input  wire                        M0_AXI_ARLOCK,
    input  wire [3:0]                  M0_AXI_ARCACHE,
    input  wire [                 2:0] M0_AXI_ARPROT,
    input  wire [3:0]                  M0_AXI_ARQOS,
    input  wire                       M0_AXI_ARVALID,
    output wire                       M0_AXI_ARREADY,
    output wire [C_AXI_ID_WIDTH-1:0]  M0_AXI_RID,
    output wire [C_AXI_DATA_WIDTH-1:0] M0_AXI_RDATA,
    output wire [                 1:0] M0_AXI_RRESP,
    output wire                       M0_AXI_RLAST,
    output wire                       M0_AXI_RVALID,
    input  wire                       M0_AXI_RREADY,

    // Master 1: AXI4-Full read/write interface
    input  wire [C_AXI_ID_WIDTH-1:0]       M1_AXI_AWID,
    input  wire [C_AXI_ADDR_WIDTH-1:0]     M1_AXI_AWADDR,
    input  wire [7:0]                      M1_AXI_AWLEN,
    input  wire [2:0]                      M1_AXI_AWSIZE,
    input  wire [1:0]                      M1_AXI_AWBURST,
    input  wire                            M1_AXI_AWLOCK,
    input  wire [3:0]                      M1_AXI_AWCACHE,
    input  wire [                 2:0]     M1_AXI_AWPROT,
    input  wire [3:0]                      M1_AXI_AWQOS,
    input  wire                           M1_AXI_AWVALID,
    output wire                           M1_AXI_AWREADY,
    input  wire [C_AXI_DATA_WIDTH-1:0]     M1_AXI_WDATA,
    input  wire [(C_AXI_DATA_WIDTH/8)-1:0] M1_AXI_WSTRB,
    input  wire                            M1_AXI_WLAST,
    input  wire                           M1_AXI_WVALID,
    output wire                           M1_AXI_WREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       M1_AXI_BID,
    output wire [                 1:0]     M1_AXI_BRESP,
    output wire                           M1_AXI_BVALID,
    input  wire                           M1_AXI_BREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       M1_AXI_ARID,
    input  wire [C_AXI_ADDR_WIDTH-1:0]     M1_AXI_ARADDR,
    input  wire [7:0]                      M1_AXI_ARLEN,
    input  wire [2:0]                      M1_AXI_ARSIZE,
    input  wire [1:0]                      M1_AXI_ARBURST,
    input  wire                            M1_AXI_ARLOCK,
    input  wire [3:0]                      M1_AXI_ARCACHE,
    input  wire [                 2:0]     M1_AXI_ARPROT,
    input  wire [3:0]                      M1_AXI_ARQOS,
    input  wire                           M1_AXI_ARVALID,
    output wire                           M1_AXI_ARREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       M1_AXI_RID,
    output wire [C_AXI_DATA_WIDTH-1:0]     M1_AXI_RDATA,
    output wire [                 1:0]     M1_AXI_RRESP,
    output wire                            M1_AXI_RLAST,
    output wire                           M1_AXI_RVALID,
    input  wire                           M1_AXI_RREADY,

    // Master 2: NPU DMA AXI4-Full read/write interface.  M2 accesses DTCM
    // through an ownership-preserving arbiter with M1.
    input  wire [C_AXI_ID_WIDTH-1:0]       M2_AXI_AWID,
    input  wire [C_AXI_ADDR_WIDTH-1:0]     M2_AXI_AWADDR,
    input  wire [7:0]                      M2_AXI_AWLEN,
    input  wire [2:0]                      M2_AXI_AWSIZE,
    input  wire [1:0]                      M2_AXI_AWBURST,
    input  wire                            M2_AXI_AWLOCK,
    input  wire [3:0]                      M2_AXI_AWCACHE,
    input  wire [2:0]                      M2_AXI_AWPROT,
    input  wire [3:0]                      M2_AXI_AWQOS,
    input  wire                            M2_AXI_AWVALID,
    output wire                            M2_AXI_AWREADY,
    // Transformer_NPU exposes a 64-bit DMA datapath.  Keep this contract
    // independent of the CPU's optional 32-bit configuration rather than
    // silently narrowing NPU stores or load responses.
    input  wire [63:0]                      M2_AXI_WDATA,
    input  wire [7:0]                       M2_AXI_WSTRB,
    input  wire                            M2_AXI_WLAST,
    input  wire                            M2_AXI_WVALID,
    output wire                            M2_AXI_WREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       M2_AXI_BID,
    output wire [1:0]                      M2_AXI_BRESP,
    output wire                            M2_AXI_BVALID,
    input  wire                            M2_AXI_BREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       M2_AXI_ARID,
    input  wire [C_AXI_ADDR_WIDTH-1:0]     M2_AXI_ARADDR,
    input  wire [7:0]                      M2_AXI_ARLEN,
    input  wire [2:0]                      M2_AXI_ARSIZE,
    input  wire [1:0]                      M2_AXI_ARBURST,
    input  wire                            M2_AXI_ARLOCK,
    input  wire [3:0]                      M2_AXI_ARCACHE,
    input  wire [2:0]                      M2_AXI_ARPROT,
    input  wire [3:0]                      M2_AXI_ARQOS,
    input  wire                            M2_AXI_ARVALID,
    output wire                            M2_AXI_ARREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       M2_AXI_RID,
    output wire [63:0]                      M2_AXI_RDATA,
    output wire [1:0]                      M2_AXI_RRESP,
    output wire                            M2_AXI_RLAST,
    output wire                            M2_AXI_RVALID,
    input  wire                            M2_AXI_RREADY,

    // Master 3: SoC general DMA AXI4-Full read/write interface.  M3 shares
    // the native DTCM and DDR targets with M1/M2 through target-level
    // ownership arbitration.
    input  wire [C_AXI_ID_WIDTH-1:0]       M3_AXI_AWID,
    input  wire [C_AXI_ADDR_WIDTH-1:0]     M3_AXI_AWADDR,
    input  wire [7:0]                      M3_AXI_AWLEN,
    input  wire [2:0]                      M3_AXI_AWSIZE,
    input  wire [1:0]                      M3_AXI_AWBURST,
    input  wire                            M3_AXI_AWLOCK,
    input  wire [3:0]                      M3_AXI_AWCACHE,
    input  wire [2:0]                      M3_AXI_AWPROT,
    input  wire [3:0]                      M3_AXI_AWQOS,
    input  wire                            M3_AXI_AWVALID,
    output wire                            M3_AXI_AWREADY,
    input  wire [63:0]                     M3_AXI_WDATA,
    input  wire [7:0]                      M3_AXI_WSTRB,
    input  wire                            M3_AXI_WLAST,
    input  wire                            M3_AXI_WVALID,
    output wire                            M3_AXI_WREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       M3_AXI_BID,
    output wire [1:0]                      M3_AXI_BRESP,
    output wire                            M3_AXI_BVALID,
    input  wire                            M3_AXI_BREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       M3_AXI_ARID,
    input  wire [C_AXI_ADDR_WIDTH-1:0]     M3_AXI_ARADDR,
    input  wire [7:0]                      M3_AXI_ARLEN,
    input  wire [2:0]                      M3_AXI_ARSIZE,
    input  wire [1:0]                      M3_AXI_ARBURST,
    input  wire                            M3_AXI_ARLOCK,
    input  wire [3:0]                      M3_AXI_ARCACHE,
    input  wire [2:0]                      M3_AXI_ARPROT,
    input  wire [3:0]                      M3_AXI_ARQOS,
    input  wire                            M3_AXI_ARVALID,
    output wire                            M3_AXI_ARREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       M3_AXI_RID,
    output wire [63:0]                     M3_AXI_RDATA,
    output wire [1:0]                      M3_AXI_RRESP,
    output wire                            M3_AXI_RLAST,
    output wire                            M3_AXI_RVALID,
    input  wire                            M3_AXI_RREADY,

    // OM0_AXI_* 连接 AXI2APB 桥，承载 M1 对 APB 外设地址窗口的访问
    output wire                                  OM0_AXI_ACLK,
    output wire                                  OM0_AXI_ARESETN,
    output wire [C_AXI_ID_WIDTH-1:0]             OM0_AXI_AWID,
    output wire [    C_AXI_ADDR_WIDTH-1 : 0]     OM0_AXI_AWADDR,
    output wire [7:0]                            OM0_AXI_AWLEN,
    output wire [2:0]                            OM0_AXI_AWSIZE,
    output wire [1:0]                            OM0_AXI_AWBURST,
    output wire                                  OM0_AXI_AWLOCK,
    output wire [3:0]                            OM0_AXI_AWCACHE,
    output wire [                         2 : 0] OM0_AXI_AWPROT,
    output wire [3:0]                            OM0_AXI_AWQOS,
    output wire                                  OM0_AXI_AWVALID,
    input  wire                                  OM0_AXI_AWREADY,
    output wire [    C_AXI_DATA_WIDTH-1 : 0]     OM0_AXI_WDATA,
    output wire [(C_AXI_DATA_WIDTH/8)-1 : 0]     OM0_AXI_WSTRB,
    output wire                                  OM0_AXI_WLAST,
    output wire                                  OM0_AXI_WVALID,
    input  wire                                  OM0_AXI_WREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]             OM0_AXI_BID,
    input  wire [                         1 : 0] OM0_AXI_BRESP,
    input  wire                                  OM0_AXI_BVALID,
    output wire                                  OM0_AXI_BREADY,
    output wire [C_AXI_ID_WIDTH-1:0]             OM0_AXI_ARID,
    output wire [    C_AXI_ADDR_WIDTH-1 : 0]     OM0_AXI_ARADDR,
    output wire [7:0]                            OM0_AXI_ARLEN,
    output wire [2:0]                            OM0_AXI_ARSIZE,
    output wire [1:0]                            OM0_AXI_ARBURST,
    output wire                                  OM0_AXI_ARLOCK,
    output wire [3:0]                            OM0_AXI_ARCACHE,
    output wire [                         2 : 0] OM0_AXI_ARPROT,
    output wire [3:0]                            OM0_AXI_ARQOS,
    output wire                                  OM0_AXI_ARVALID,
    input  wire                                  OM0_AXI_ARREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]             OM0_AXI_RID,
    input  wire [    C_AXI_DATA_WIDTH-1 : 0]     OM0_AXI_RDATA,
    input  wire [                         1 : 0] OM0_AXI_RRESP,
    input  wire                                  OM0_AXI_RLAST,
    input  wire                                  OM0_AXI_RVALID,
    output wire                                  OM0_AXI_RREADY,

    // OM1_AXI_* 连接 CLINT 寄存器从端，承载 M1 对软件和定时中断寄存器的访问
    output wire                                  OM1_AXI_ACLK,
    output wire                                  OM1_AXI_ARESETN,
    output wire [C_AXI_ID_WIDTH-1:0]             OM1_AXI_AWID,
    output wire [    C_AXI_ADDR_WIDTH-1 : 0]     OM1_AXI_AWADDR,
    output wire [7:0]                            OM1_AXI_AWLEN,
    output wire [2:0]                            OM1_AXI_AWSIZE,
    output wire [1:0]                            OM1_AXI_AWBURST,
    output wire                                  OM1_AXI_AWLOCK,
    output wire [3:0]                            OM1_AXI_AWCACHE,
    output wire [                         2 : 0] OM1_AXI_AWPROT,
    output wire [3:0]                            OM1_AXI_AWQOS,
    output wire                                  OM1_AXI_AWVALID,
    input  wire                                  OM1_AXI_AWREADY,
    output wire [    C_AXI_DATA_WIDTH-1 : 0]     OM1_AXI_WDATA,
    output wire [(C_AXI_DATA_WIDTH/8)-1 : 0]     OM1_AXI_WSTRB,
    output wire                                  OM1_AXI_WLAST,
    output wire                                  OM1_AXI_WVALID,
    input  wire                                  OM1_AXI_WREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]             OM1_AXI_BID,
    input  wire [                         1 : 0] OM1_AXI_BRESP,
    input  wire                                  OM1_AXI_BVALID,
    output wire                                  OM1_AXI_BREADY,
    output wire [C_AXI_ID_WIDTH-1:0]             OM1_AXI_ARID,
    output wire [    C_AXI_ADDR_WIDTH-1 : 0]     OM1_AXI_ARADDR,
    output wire [7:0]                            OM1_AXI_ARLEN,
    output wire [2:0]                            OM1_AXI_ARSIZE,
    output wire [1:0]                            OM1_AXI_ARBURST,
    output wire                                  OM1_AXI_ARLOCK,
    output wire [3:0]                            OM1_AXI_ARCACHE,
    output wire [                         2 : 0] OM1_AXI_ARPROT,
    output wire [3:0]                            OM1_AXI_ARQOS,
    output wire                                  OM1_AXI_ARVALID,
    input  wire                                  OM1_AXI_ARREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]             OM1_AXI_RID,
    input  wire [    C_AXI_DATA_WIDTH-1 : 0]     OM1_AXI_RDATA,
    input  wire [                         1 : 0] OM1_AXI_RRESP,
    input  wire                                  OM1_AXI_RLAST,
    input  wire                                  OM1_AXI_RVALID,
    output wire                                  OM1_AXI_RREADY,

    // OM2_AXI_* 连接 PLIC 寄存器从端，承载 M1 对外部中断控制寄存器的访问
    output wire                                  OM2_AXI_ACLK,
    output wire                                  OM2_AXI_ARESETN,
    output wire [C_AXI_ID_WIDTH-1:0]             OM2_AXI_AWID,
    output wire [    C_AXI_ADDR_WIDTH-1 : 0]     OM2_AXI_AWADDR,
    output wire [7:0]                            OM2_AXI_AWLEN,
    output wire [2:0]                            OM2_AXI_AWSIZE,
    output wire [1:0]                            OM2_AXI_AWBURST,
    output wire                                  OM2_AXI_AWLOCK,
    output wire [3:0]                            OM2_AXI_AWCACHE,
    output wire [                         2 : 0] OM2_AXI_AWPROT,
    output wire [3:0]                            OM2_AXI_AWQOS,
    output wire                                  OM2_AXI_AWVALID,
    input  wire                                  OM2_AXI_AWREADY,
    output wire [    C_AXI_DATA_WIDTH-1 : 0]     OM2_AXI_WDATA,
    output wire [(C_AXI_DATA_WIDTH/8)-1 : 0]     OM2_AXI_WSTRB,
    output wire                                  OM2_AXI_WLAST,
    output wire                                  OM2_AXI_WVALID,
    input  wire                                  OM2_AXI_WREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]             OM2_AXI_BID,
    input  wire [                         1 : 0] OM2_AXI_BRESP,
    input  wire                                  OM2_AXI_BVALID,
    output wire                                  OM2_AXI_BREADY,
    output wire [C_AXI_ID_WIDTH-1:0]             OM2_AXI_ARID,
    output wire [    C_AXI_ADDR_WIDTH-1 : 0]     OM2_AXI_ARADDR,
    output wire [7:0]                            OM2_AXI_ARLEN,
    output wire [2:0]                            OM2_AXI_ARSIZE,
    output wire [1:0]                            OM2_AXI_ARBURST,
    output wire                                  OM2_AXI_ARLOCK,
    output wire [3:0]                            OM2_AXI_ARCACHE,
    output wire [                         2 : 0] OM2_AXI_ARPROT,
    output wire [3:0]                            OM2_AXI_ARQOS,
    output wire                                  OM2_AXI_ARVALID,
    input  wire                                  OM2_AXI_ARREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]             OM2_AXI_RID,
    input  wire [    C_AXI_DATA_WIDTH-1 : 0]     OM2_AXI_RDATA,
    input  wire [                         1 : 0] OM2_AXI_RRESP,
    input  wire                                  OM2_AXI_RLAST,
    input  wire                                  OM2_AXI_RVALID,
    output wire                                  OM2_AXI_RREADY,

    // OM3_AXI_* connects the optional NPU control slave.  This stays a full
    // AXI4-Full target so it shares the same five-channel FIFO boundary as
    // every other routed peripheral.
    output wire                                  OM3_AXI_ACLK,
    output wire                                  OM3_AXI_ARESETN,
    output wire [C_AXI_ID_WIDTH-1:0]             OM3_AXI_AWID,
    output wire [C_AXI_ADDR_WIDTH-1:0]           OM3_AXI_AWADDR,
    output wire [7:0]                            OM3_AXI_AWLEN,
    output wire [2:0]                            OM3_AXI_AWSIZE,
    output wire [1:0]                            OM3_AXI_AWBURST,
    output wire                                  OM3_AXI_AWLOCK,
    output wire [3:0]                            OM3_AXI_AWCACHE,
    output wire [2:0]                            OM3_AXI_AWPROT,
    output wire [3:0]                            OM3_AXI_AWQOS,
    output wire                                  OM3_AXI_AWVALID,
    input  wire                                  OM3_AXI_AWREADY,
    // NPU control uses the same native 64-bit data width as its DMA master.
    output wire [63:0]                            OM3_AXI_WDATA,
    output wire [7:0]                             OM3_AXI_WSTRB,
    output wire                                  OM3_AXI_WLAST,
    output wire                                  OM3_AXI_WVALID,
    input  wire                                  OM3_AXI_WREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]             OM3_AXI_BID,
    input  wire [1:0]                            OM3_AXI_BRESP,
    input  wire                                  OM3_AXI_BVALID,
    output wire                                  OM3_AXI_BREADY,
    output wire [C_AXI_ID_WIDTH-1:0]             OM3_AXI_ARID,
    output wire [C_AXI_ADDR_WIDTH-1:0]           OM3_AXI_ARADDR,
    output wire [7:0]                            OM3_AXI_ARLEN,
    output wire [2:0]                            OM3_AXI_ARSIZE,
    output wire [1:0]                            OM3_AXI_ARBURST,
    output wire                                  OM3_AXI_ARLOCK,
    output wire [3:0]                            OM3_AXI_ARCACHE,
    output wire [2:0]                            OM3_AXI_ARPROT,
    output wire [3:0]                            OM3_AXI_ARQOS,
    output wire                                  OM3_AXI_ARVALID,
    input  wire                                  OM3_AXI_ARREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]             OM3_AXI_RID,
    input  wire [63:0]                            OM3_AXI_RDATA,
    input  wire [1:0]                            OM3_AXI_RRESP,
    input  wire                                  OM3_AXI_RLAST,
    input  wire                                  OM3_AXI_RVALID,
    output wire                                  OM3_AXI_RREADY,

    // IMEM_AXI_* 连接指令存储器从端；M0 和 M1 的读请求会在该端口前进行仲裁
    output wire [C_AXI_ID_WIDTH-1:0]       IMEM_AXI_AWID,
    output wire [C_AXI_ADDR_WIDTH-1:0]     IMEM_AXI_AWADDR,
    output wire [7:0]                      IMEM_AXI_AWLEN,
    output wire [2:0]                      IMEM_AXI_AWSIZE,
    output wire [1:0]                      IMEM_AXI_AWBURST,
    output wire                            IMEM_AXI_AWLOCK,
    output wire [3:0]                      IMEM_AXI_AWCACHE,
    output wire [                 2:0]     IMEM_AXI_AWPROT,
    output wire [3:0]                      IMEM_AXI_AWQOS,
    output wire                           IMEM_AXI_AWVALID,
    input  wire                           IMEM_AXI_AWREADY,
    output wire [C_AXI_DATA_WIDTH-1:0]     IMEM_AXI_WDATA,
    output wire [(C_AXI_DATA_WIDTH/8)-1:0] IMEM_AXI_WSTRB,
    output wire                            IMEM_AXI_WLAST,
    output wire                           IMEM_AXI_WVALID,
    input  wire                           IMEM_AXI_WREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       IMEM_AXI_BID,
    input  wire [                 1:0]     IMEM_AXI_BRESP,
    input  wire                           IMEM_AXI_BVALID,
    output wire                           IMEM_AXI_BREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       IMEM_AXI_ARID,
    output wire [C_AXI_ADDR_WIDTH-1:0]     IMEM_AXI_ARADDR,
    output wire [7:0]                      IMEM_AXI_ARLEN,
    output wire [2:0]                      IMEM_AXI_ARSIZE,
    output wire [1:0]                      IMEM_AXI_ARBURST,
    output wire                            IMEM_AXI_ARLOCK,
    output wire [3:0]                      IMEM_AXI_ARCACHE,
    output wire [                 2:0]     IMEM_AXI_ARPROT,
    output wire [3:0]                      IMEM_AXI_ARQOS,
    output wire                           IMEM_AXI_ARVALID,
    input  wire                           IMEM_AXI_ARREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       IMEM_AXI_RID,
    input  wire [C_AXI_DATA_WIDTH-1:0]     IMEM_AXI_RDATA,
    input  wire [                 1:0]     IMEM_AXI_RRESP,
    input  wire                            IMEM_AXI_RLAST,
    input  wire                           IMEM_AXI_RVALID,
    output wire                           IMEM_AXI_RREADY,
    input  wire [C_AXI_DATA_WIDTH-1:0]     IMEM_AXI_RDATA_RAW,
    input  wire [C_AXI_DATA_WIDTH-1:0]     IMEM_AXI_RDATA_FIFO_HEAD,
    input  wire                           IMEM_AXI_RDATA_FIFO_NONEMPTY,

    // DMEM_AXI_* 连接数据存储器从端；只有 M1 可通过该端口发起读写访问
    output wire [C_AXI_ID_WIDTH-1:0]       DMEM_AXI_AWID,
    output wire [C_AXI_ADDR_WIDTH-1:0]     DMEM_AXI_AWADDR,
    output wire [7:0]                      DMEM_AXI_AWLEN,
    output wire [2:0]                      DMEM_AXI_AWSIZE,
    output wire [1:0]                      DMEM_AXI_AWBURST,
    output wire                            DMEM_AXI_AWLOCK,
    output wire [3:0]                      DMEM_AXI_AWCACHE,
    output wire [                 2:0]     DMEM_AXI_AWPROT,
    output wire [3:0]                      DMEM_AXI_AWQOS,
    output wire                           DMEM_AXI_AWVALID,
    input  wire                           DMEM_AXI_AWREADY,
    output wire [C_AXI_DATA_WIDTH-1:0]     DMEM_AXI_WDATA,
    output wire [(C_AXI_DATA_WIDTH/8)-1:0] DMEM_AXI_WSTRB,
    output wire                            DMEM_AXI_WLAST,
    output wire                           DMEM_AXI_WVALID,
    input  wire                           DMEM_AXI_WREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       DMEM_AXI_BID,
    input  wire [                 1:0]     DMEM_AXI_BRESP,
    input  wire                           DMEM_AXI_BVALID,
    output wire                           DMEM_AXI_BREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       DMEM_AXI_ARID,
    output wire [C_AXI_ADDR_WIDTH-1:0]     DMEM_AXI_ARADDR,
    output wire [7:0]                      DMEM_AXI_ARLEN,
    output wire [2:0]                      DMEM_AXI_ARSIZE,
    output wire [1:0]                      DMEM_AXI_ARBURST,
    output wire                            DMEM_AXI_ARLOCK,
    output wire [3:0]                      DMEM_AXI_ARCACHE,
    output wire [                 2:0]     DMEM_AXI_ARPROT,
    output wire [3:0]                      DMEM_AXI_ARQOS,
    output wire                           DMEM_AXI_ARVALID,
    input  wire                           DMEM_AXI_ARREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       DMEM_AXI_RID,
    input  wire [C_AXI_DATA_WIDTH-1:0]     DMEM_AXI_RDATA,
    input  wire [                 1:0]     DMEM_AXI_RRESP,
    input  wire                            DMEM_AXI_RLAST,
    input  wire                           DMEM_AXI_RVALID,
    output wire                           DMEM_AXI_RREADY,

    // Optional external DDR AXI4-Full slave.  When enabled, addresses in
    // DDR_SIM_BASE_ADDR .. DDR_SIM_BASE_ADDR+DDR_SIM_SIZE_BYTES are routed
    // to this port.  The range names are retained for simulation
    // compatibility.
    output wire [C_AXI_ID_WIDTH-1:0]       DDR_AXI_AWID,
    output wire [C_AXI_ADDR_WIDTH-1:0]     DDR_AXI_AWADDR,
    output wire [7:0]                      DDR_AXI_AWLEN,
    output wire [2:0]                      DDR_AXI_AWSIZE,
    output wire [1:0]                      DDR_AXI_AWBURST,
    output wire                            DDR_AXI_AWLOCK,
    output wire [3:0]                      DDR_AXI_AWCACHE,
    output wire [2:0]                      DDR_AXI_AWPROT,
    output wire [3:0]                      DDR_AXI_AWQOS,
    output wire                            DDR_AXI_AWVALID,
    input  wire                            DDR_AXI_AWREADY,
    output wire [C_AXI_DATA_WIDTH-1:0]     DDR_AXI_WDATA,
    output wire [(C_AXI_DATA_WIDTH/8)-1:0] DDR_AXI_WSTRB,
    output wire                            DDR_AXI_WLAST,
    output wire                            DDR_AXI_WVALID,
    input  wire                            DDR_AXI_WREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       DDR_AXI_BID,
    input  wire [1:0]                      DDR_AXI_BRESP,
    input  wire                            DDR_AXI_BVALID,
    output wire                            DDR_AXI_BREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       DDR_AXI_ARID,
    output wire [C_AXI_ADDR_WIDTH-1:0]     DDR_AXI_ARADDR,
    output wire [7:0]                      DDR_AXI_ARLEN,
    output wire [2:0]                      DDR_AXI_ARSIZE,
    output wire [1:0]                      DDR_AXI_ARBURST,
    output wire                            DDR_AXI_ARLOCK,
    output wire [3:0]                      DDR_AXI_ARCACHE,
    output wire [2:0]                      DDR_AXI_ARPROT,
    output wire [3:0]                      DDR_AXI_ARQOS,
    output wire                            DDR_AXI_ARVALID,
    input  wire                            DDR_AXI_ARREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       DDR_AXI_RID,
    input  wire [C_AXI_DATA_WIDTH-1:0]     DDR_AXI_RDATA,
    input  wire [1:0]                      DDR_AXI_RRESP,
    input  wire                            DDR_AXI_RLAST,
    input  wire                            DDR_AXI_RVALID,
    output wire                            DDR_AXI_RREADY,

    // 调试模块 AXI-Lite 接口
    output wire [C_AXI_ID_WIDTH-1:0]       DM_AXI_AWID,
    output wire [C_AXI_ADDR_WIDTH-1:0]     DM_AXI_AWADDR,
    output wire [7:0]                      DM_AXI_AWLEN,
    output wire [2:0]                      DM_AXI_AWSIZE,
    output wire [1:0]                      DM_AXI_AWBURST,
    output wire                            DM_AXI_AWLOCK,
    output wire [3:0]                      DM_AXI_AWCACHE,
    output wire [                 2:0]     DM_AXI_AWPROT,
    output wire [3:0]                      DM_AXI_AWQOS,
    output wire                           DM_AXI_AWVALID,
    input  wire                           DM_AXI_AWREADY,
    output wire [C_AXI_DATA_WIDTH-1:0]     DM_AXI_WDATA,
    output wire [(C_AXI_DATA_WIDTH/8)-1:0] DM_AXI_WSTRB,
    output wire                            DM_AXI_WLAST,
    output wire                           DM_AXI_WVALID,
    input  wire                           DM_AXI_WREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       DM_AXI_BID,
    input  wire [                 1:0]     DM_AXI_BRESP,
    input  wire                           DM_AXI_BVALID,
    output wire                           DM_AXI_BREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       DM_AXI_ARID,
    output wire [C_AXI_ADDR_WIDTH-1:0]     DM_AXI_ARADDR,
    output wire [7:0]                      DM_AXI_ARLEN,
    output wire [2:0]                      DM_AXI_ARSIZE,
    output wire [1:0]                      DM_AXI_ARBURST,
    output wire                            DM_AXI_ARLOCK,
    output wire [3:0]                      DM_AXI_ARCACHE,
    output wire [                 2:0]     DM_AXI_ARPROT,
    output wire [3:0]                      DM_AXI_ARQOS,
    output wire                           DM_AXI_ARVALID,
    input  wire                           DM_AXI_ARREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       DM_AXI_RID,
    input  wire [C_AXI_DATA_WIDTH-1:0]     DM_AXI_RDATA,
    input  wire [                 1:0]     DM_AXI_RRESP,
    input  wire                            DM_AXI_RLAST,
    input  wire                           DM_AXI_RVALID,
    output wire                           DM_AXI_RREADY
);
    // Both DMA endpoints follow a native 64-bit AXI data contract.  A 32-bit
    // core fabric needs an explicit width-converter and must never silently
    // truncate either DMA connection.
    generate
        if ((ENABLE_NPU_AXI || ENABLE_SOC_DMA) && (C_AXI_DATA_WIDTH != 64)) begin : gen_dma_width_error
            initial $fatal(1, "DMA masters require C_AXI_DATA_WIDTH=64; add an explicit AXI width converter for a 32-bit fabric");
        end
        if (ENABLE_DDR_SIM && (C_AXI_ADDR_WIDTH != 64)) begin : gen_ddr_address_width_error
            initial $fatal(1, "ENABLE_DDR_SIM requires a 64-bit physical-address fabric");
        end
        if (ENABLE_DDR_SIM && ENABLE_EXTERNAL_DDR) begin : gen_ddr_target_conflict
            initial $fatal(1, "ENABLE_DDR_SIM and ENABLE_EXTERNAL_DDR are mutually exclusive");
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 地址布局：优先使用 axi_interconnect 命名，缺省时回退到 mems 命名
    // -------------------------------------------------------------------------
`ifdef IMEM_BASE_ADDR
    localparam logic [C_AXI_ADDR_WIDTH-1:0] IMEM_BASE_ADDR_L = `IMEM_BASE_ADDR;
`else
    localparam logic [C_AXI_ADDR_WIDTH-1:0] IMEM_BASE_ADDR_L = `ITCM_BASE_ADDR;
`endif

`ifdef IMEM_ADDR_WIDTH
    localparam int unsigned IMEM_ADDR_WIDTH_L = `IMEM_ADDR_WIDTH;
`else
    localparam int unsigned IMEM_ADDR_WIDTH_L = `ITCM_ADDR_WIDTH;
`endif

`ifdef DMEM_BASE_ADDR
    localparam logic [C_AXI_ADDR_WIDTH-1:0] DMEM_BASE_ADDR_L = `DMEM_BASE_ADDR;
`else
    localparam logic [C_AXI_ADDR_WIDTH-1:0] DMEM_BASE_ADDR_L = `DTCM_BASE_ADDR;
`endif

`ifdef DMEM_ADDR_WIDTH
    localparam int unsigned DMEM_ADDR_WIDTH_L = `DMEM_ADDR_WIDTH;
`else
    localparam int unsigned DMEM_ADDR_WIDTH_L = `DTCM_ADDR_WIDTH;
`endif

`ifdef DM_BASE_ADDR
    localparam logic HAS_DM_L = 1'b1;
    localparam logic [C_AXI_ADDR_WIDTH-1:0] DM_BASE_ADDR_L = `DM_BASE_ADDR;
`elsif DEBUG_BASE_ADDR
    localparam logic HAS_DM_L = 1'b1;
    localparam logic [C_AXI_ADDR_WIDTH-1:0] DM_BASE_ADDR_L = `DEBUG_BASE_ADDR;
`else
    localparam logic HAS_DM_L = 1'b0;
    localparam logic [C_AXI_ADDR_WIDTH-1:0] DM_BASE_ADDR_L = '0;
`endif

`ifdef DM_ADDR_WIDTH
    localparam int unsigned DM_ADDR_WIDTH_L = `DM_ADDR_WIDTH;
`elsif DM_AXI_ADDR_WIDTH
    localparam int unsigned DM_ADDR_WIDTH_L = `DM_AXI_ADDR_WIDTH;
`elsif DEBUG_ADDR_WIDTH
    localparam int unsigned DM_ADDR_WIDTH_L = `DEBUG_ADDR_WIDTH;
`else
    localparam int unsigned DM_ADDR_WIDTH_L = 12;
`endif

    localparam logic [C_AXI_ADDR_WIDTH-1:0] APB_BASE_ADDR_L   = `APB_BASE_ADDR;
    localparam logic [C_AXI_ADDR_WIDTH-1:0] CLINT_BASE_ADDR_L = `CLINT_BASE_ADDR;
    localparam logic [C_AXI_ADDR_WIDTH-1:0] PLIC_BASE_ADDR_L  = `PLIC_BASE_ADDR;

`ifdef APB_ADDR_WIDTH
    localparam int unsigned APB_ADDR_WIDTH_L = `APB_ADDR_WIDTH;
`elsif APB_AXI_ADDR_WIDTH
    localparam int unsigned APB_ADDR_WIDTH_L = `APB_AXI_ADDR_WIDTH;
`else
    localparam int unsigned APB_ADDR_WIDTH_L = 16;
`endif

`ifdef CLINT_ADDR_WIDTH
    localparam int unsigned CLINT_ADDR_WIDTH_L = `CLINT_ADDR_WIDTH;
`elsif CLINT_AXI_ADDR_WIDTH
    localparam int unsigned CLINT_ADDR_WIDTH_L = `CLINT_AXI_ADDR_WIDTH;
`else
    localparam int unsigned CLINT_ADDR_WIDTH_L = 16;
`endif

`ifdef PLIC_ADDR_WIDTH
    localparam int unsigned PLIC_ADDR_WIDTH_L = `PLIC_ADDR_WIDTH;
`elsif PLIC_AXI_ADDR_WIDTH
    localparam int unsigned PLIC_ADDR_WIDTH_L = `PLIC_AXI_ADDR_WIDTH;
`else
    localparam int unsigned PLIC_ADDR_WIDTH_L = 20;
`endif

    // -------------------------------------------------------------------------
    // 可选主端入口寄存器隔离
    //
    // 公共 M0/M1 端口和既有互连实现保留在本模块，以保持验证层级稳定。
    // 下方别名仅连接原生 AXI4-Full 弹性/缓存路径；每个通道的元数据与
    // valid 同步保存，直通配置保持零额外周期。
    // -------------------------------------------------------------------------
    wire [C_AXI_ID_WIDTH-1:0] m0_fabric_axi_arid, m0_fabric_axi_rid;
    wire [C_AXI_ADDR_WIDTH-1:0] m0_fabric_axi_araddr;
    wire [7:0] m0_fabric_axi_arlen;
    wire [2:0] m0_fabric_axi_arsize, m0_fabric_axi_arprot;
    wire [1:0] m0_fabric_axi_arburst;
    wire m0_fabric_axi_arlock;
    wire [3:0] m0_fabric_axi_arcache, m0_fabric_axi_arqos;
    wire m0_fabric_axi_arvalid, m0_fabric_axi_arready;
    wire [C_AXI_DATA_WIDTH-1:0] m0_fabric_axi_rdata;
    wire [1:0] m0_fabric_axi_rresp;
    wire m0_fabric_axi_rlast, m0_fabric_axi_rvalid, m0_fabric_axi_rready;

    wire [C_AXI_ID_WIDTH-1:0] m1_cache_axi_awid, m1_cache_axi_bid;
    wire [C_AXI_ADDR_WIDTH-1:0] m1_cache_axi_awaddr;
    wire [7:0] m1_cache_axi_awlen;
    wire [2:0] m1_cache_axi_awsize, m1_cache_axi_awprot;
    wire [1:0] m1_cache_axi_awburst;
    wire m1_cache_axi_awlock;
    wire [3:0] m1_cache_axi_awcache, m1_cache_axi_awqos;
    wire m1_cache_axi_awvalid, m1_cache_axi_awready;
    wire [C_AXI_DATA_WIDTH-1:0] m1_cache_axi_wdata;
    wire [(C_AXI_DATA_WIDTH/8)-1:0] m1_cache_axi_wstrb;
    wire m1_cache_axi_wlast, m1_cache_axi_wvalid, m1_cache_axi_wready;
    wire [1:0] m1_cache_axi_bresp;
    wire m1_cache_axi_bvalid, m1_cache_axi_bready;
    wire [C_AXI_ID_WIDTH-1:0] m1_cache_axi_arid, m1_cache_axi_rid;
    wire [C_AXI_ADDR_WIDTH-1:0] m1_cache_axi_araddr;
    wire [7:0] m1_cache_axi_arlen;
    wire [2:0] m1_cache_axi_arsize, m1_cache_axi_arprot;
    wire [1:0] m1_cache_axi_arburst;
    wire m1_cache_axi_arlock;
    wire [3:0] m1_cache_axi_arcache, m1_cache_axi_arqos;
    wire m1_cache_axi_arvalid, m1_cache_axi_arready;
    wire [C_AXI_DATA_WIDTH-1:0] m1_cache_axi_rdata;
    wire [1:0] m1_cache_axi_rresp;
    wire m1_cache_axi_rlast, m1_cache_axi_rvalid, m1_cache_axi_rready;

    wire [C_AXI_ID_WIDTH-1:0] m1_fabric_axi_awid, m1_fabric_axi_bid;
    wire [C_AXI_ADDR_WIDTH-1:0] m1_fabric_axi_awaddr;
    wire [7:0] m1_fabric_axi_awlen;
    wire [2:0] m1_fabric_axi_awsize, m1_fabric_axi_awprot;
    wire [1:0] m1_fabric_axi_awburst;
    wire m1_fabric_axi_awlock;
    wire [3:0] m1_fabric_axi_awcache, m1_fabric_axi_awqos;
    wire m1_fabric_axi_awvalid, m1_fabric_axi_awready;
    wire [C_AXI_DATA_WIDTH-1:0] m1_fabric_axi_wdata;
    wire [(C_AXI_DATA_WIDTH/8)-1:0] m1_fabric_axi_wstrb;
    wire m1_fabric_axi_wlast, m1_fabric_axi_wvalid, m1_fabric_axi_wready;
    wire [1:0] m1_fabric_axi_bresp;
    wire m1_fabric_axi_bvalid, m1_fabric_axi_bready;
    wire [C_AXI_ID_WIDTH-1:0] m1_fabric_axi_arid, m1_fabric_axi_rid;
    wire [C_AXI_ADDR_WIDTH-1:0] m1_fabric_axi_araddr;
    wire [7:0] m1_fabric_axi_arlen;
    wire [2:0] m1_fabric_axi_arsize, m1_fabric_axi_arprot;
    wire [1:0] m1_fabric_axi_arburst;
    wire m1_fabric_axi_arlock;
    wire [3:0] m1_fabric_axi_arcache, m1_fabric_axi_arqos;
    wire m1_fabric_axi_arvalid, m1_fabric_axi_arready;
    wire [C_AXI_DATA_WIDTH-1:0] m1_fabric_axi_rdata;
    wire [1:0] m1_fabric_axi_rresp;
    wire m1_fabric_axi_rlast, m1_fabric_axi_rvalid, m1_fabric_axi_rready;

    // The target-side links are deliberately separate from the exported AXI
    // ports.  This gives the crossbar a complete, five-channel FIFO boundary
    // at every slave edge instead of inserting unrelated request/response
    // delay elements inside the routing logic.
`define ALKAID_DECLARE_AXI_LINK(PREFIX) \
    wire [C_AXI_ID_WIDTH-1:0] PREFIX``_AWID; \
    wire [C_AXI_ADDR_WIDTH-1:0] PREFIX``_AWADDR; \
    wire [7:0] PREFIX``_AWLEN; \
    wire [2:0] PREFIX``_AWSIZE; \
    wire [1:0] PREFIX``_AWBURST; \
    wire PREFIX``_AWLOCK; \
    wire [3:0] PREFIX``_AWCACHE; \
    wire [2:0] PREFIX``_AWPROT; \
    wire [3:0] PREFIX``_AWQOS; \
    wire PREFIX``_AWVALID, PREFIX``_AWREADY; \
    wire [C_AXI_DATA_WIDTH-1:0] PREFIX``_WDATA; \
    wire [(C_AXI_DATA_WIDTH/8)-1:0] PREFIX``_WSTRB; \
    wire PREFIX``_WLAST, PREFIX``_WVALID, PREFIX``_WREADY; \
    wire [C_AXI_ID_WIDTH-1:0] PREFIX``_BID; \
    wire [1:0] PREFIX``_BRESP; \
    wire PREFIX``_BVALID, PREFIX``_BREADY; \
    wire [C_AXI_ID_WIDTH-1:0] PREFIX``_ARID; \
    wire [C_AXI_ADDR_WIDTH-1:0] PREFIX``_ARADDR; \
    wire [7:0] PREFIX``_ARLEN; \
    wire [2:0] PREFIX``_ARSIZE; \
    wire [1:0] PREFIX``_ARBURST; \
    wire PREFIX``_ARLOCK; \
    wire [3:0] PREFIX``_ARCACHE; \
    wire [2:0] PREFIX``_ARPROT; \
    wire [3:0] PREFIX``_ARQOS; \
    wire PREFIX``_ARVALID, PREFIX``_ARREADY; \
    wire [C_AXI_ID_WIDTH-1:0] PREFIX``_RID; \
    wire [C_AXI_DATA_WIDTH-1:0] PREFIX``_RDATA; \
    wire [1:0] PREFIX``_RRESP; \
    wire PREFIX``_RLAST, PREFIX``_RVALID, PREFIX``_RREADY;

    `ALKAID_DECLARE_AXI_LINK(imem_xbar_axi)
    `ALKAID_DECLARE_AXI_LINK(dmem_xbar_axi)
    `ALKAID_DECLARE_AXI_LINK(dm_xbar_axi)
    `ALKAID_DECLARE_AXI_LINK(om0_xbar_axi)
    `ALKAID_DECLARE_AXI_LINK(om1_xbar_axi)
    `ALKAID_DECLARE_AXI_LINK(om2_xbar_axi)
    `ALKAID_DECLARE_AXI_LINK(om3_xbar_axi)
    `ALKAID_DECLARE_AXI_LINK(om4_xbar_axi)
    `ALKAID_DECLARE_AXI_LINK(ddr_sim_AXI)

`define ALKAID_AXI_TARGET_PINGPONG(INST, FABRIC, PORT) \
    axi_full_pingpong #( \
        .C_AXI_ID_WIDTH(C_AXI_ID_WIDTH), \
        .C_AXI_DATA_WIDTH(C_AXI_DATA_WIDTH), \
        .C_AXI_ADDR_WIDTH(C_AXI_ADDR_WIDTH), \
        .STAGES(AXI_PINGPONG_SLAVE_STAGES) \
    ) u_``INST``_axi_pingpong ( \
        .clk(clk), .rst_n(rst_n), \
        .S_AXI_AWID(FABRIC``_AWID), .S_AXI_AWADDR(FABRIC``_AWADDR), \
        .S_AXI_AWLEN(FABRIC``_AWLEN), .S_AXI_AWSIZE(FABRIC``_AWSIZE), \
        .S_AXI_AWBURST(FABRIC``_AWBURST), .S_AXI_AWLOCK(FABRIC``_AWLOCK), \
        .S_AXI_AWCACHE(FABRIC``_AWCACHE), .S_AXI_AWQOS(FABRIC``_AWQOS), \
        .S_AXI_AWPROT(FABRIC``_AWPROT), .S_AXI_AWVALID(FABRIC``_AWVALID), \
        .S_AXI_AWREADY(FABRIC``_AWREADY), \
        .S_AXI_WDATA(FABRIC``_WDATA), .S_AXI_WLAST(FABRIC``_WLAST), \
        .S_AXI_WSTRB(FABRIC``_WSTRB), .S_AXI_WVALID(FABRIC``_WVALID), \
        .S_AXI_WREADY(FABRIC``_WREADY), \
        .S_AXI_BID(FABRIC``_BID), .S_AXI_BRESP(FABRIC``_BRESP), \
        .S_AXI_BVALID(FABRIC``_BVALID), .S_AXI_BREADY(FABRIC``_BREADY), \
        .S_AXI_ARID(FABRIC``_ARID), .S_AXI_ARADDR(FABRIC``_ARADDR), \
        .S_AXI_ARLEN(FABRIC``_ARLEN), .S_AXI_ARSIZE(FABRIC``_ARSIZE), \
        .S_AXI_ARBURST(FABRIC``_ARBURST), .S_AXI_ARLOCK(FABRIC``_ARLOCK), \
        .S_AXI_ARCACHE(FABRIC``_ARCACHE), .S_AXI_ARQOS(FABRIC``_ARQOS), \
        .S_AXI_ARPROT(FABRIC``_ARPROT), .S_AXI_ARVALID(FABRIC``_ARVALID), \
        .S_AXI_ARREADY(FABRIC``_ARREADY), \
        .S_AXI_RID(FABRIC``_RID), .S_AXI_RDATA(FABRIC``_RDATA), \
        .S_AXI_RRESP(FABRIC``_RRESP), .S_AXI_RLAST(FABRIC``_RLAST), \
        .S_AXI_RVALID(FABRIC``_RVALID), .S_AXI_RREADY(FABRIC``_RREADY), \
        .M_AXI_AWID(PORT``_AXI_AWID), .M_AXI_AWADDR(PORT``_AXI_AWADDR), \
        .M_AXI_AWLEN(PORT``_AXI_AWLEN), .M_AXI_AWSIZE(PORT``_AXI_AWSIZE), \
        .M_AXI_AWBURST(PORT``_AXI_AWBURST), .M_AXI_AWLOCK(PORT``_AXI_AWLOCK), \
        .M_AXI_AWCACHE(PORT``_AXI_AWCACHE), .M_AXI_AWQOS(PORT``_AXI_AWQOS), \
        .M_AXI_AWPROT(PORT``_AXI_AWPROT), .M_AXI_AWVALID(PORT``_AXI_AWVALID), \
        .M_AXI_AWREADY(PORT``_AXI_AWREADY), \
        .M_AXI_WDATA(PORT``_AXI_WDATA), .M_AXI_WLAST(PORT``_AXI_WLAST), \
        .M_AXI_WSTRB(PORT``_AXI_WSTRB), .M_AXI_WVALID(PORT``_AXI_WVALID), \
        .M_AXI_WREADY(PORT``_AXI_WREADY), \
        .M_AXI_BID(PORT``_AXI_BID), .M_AXI_BRESP(PORT``_AXI_BRESP), \
        .M_AXI_BVALID(PORT``_AXI_BVALID), .M_AXI_BREADY(PORT``_AXI_BREADY), \
        .M_AXI_ARID(PORT``_AXI_ARID), .M_AXI_ARADDR(PORT``_AXI_ARADDR), \
        .M_AXI_ARLEN(PORT``_AXI_ARLEN), .M_AXI_ARSIZE(PORT``_AXI_ARSIZE), \
        .M_AXI_ARBURST(PORT``_AXI_ARBURST), .M_AXI_ARLOCK(PORT``_AXI_ARLOCK), \
        .M_AXI_ARCACHE(PORT``_AXI_ARCACHE), .M_AXI_ARQOS(PORT``_AXI_ARQOS), \
        .M_AXI_ARPROT(PORT``_AXI_ARPROT), .M_AXI_ARVALID(PORT``_AXI_ARVALID), \
        .M_AXI_ARREADY(PORT``_AXI_ARREADY), \
        .M_AXI_RID(PORT``_AXI_RID), .M_AXI_RDATA(PORT``_AXI_RDATA), \
        .M_AXI_RRESP(PORT``_AXI_RRESP), .M_AXI_RLAST(PORT``_AXI_RLAST), \
        .M_AXI_RVALID(PORT``_AXI_RVALID), .M_AXI_RREADY(PORT``_AXI_RREADY) \
    );

    // 默认配置不生成 ICache，独立保留 M0 直通生成分支
    // 基础 P3/P4/P5 配置不会带入缓存状态、失效比较和额外 AXI 包装逻辑
    generate
        if (ENABLE_ICACHE) begin : gen_m0_icache
            wire [C_AXI_ID_WIDTH-1:0] m0_cache_axi_arid, m0_cache_axi_rid;
            wire [C_AXI_ADDR_WIDTH-1:0] m0_cache_axi_araddr;
            wire [7:0] m0_cache_axi_arlen;
            wire [2:0] m0_cache_axi_arsize, m0_cache_axi_arprot;
            wire [1:0] m0_cache_axi_arburst;
            wire m0_cache_axi_arlock;
            wire [3:0] m0_cache_axi_arcache, m0_cache_axi_arqos;
            wire m0_cache_axi_arvalid, m0_cache_axi_arready;
            wire [C_AXI_DATA_WIDTH-1:0] m0_cache_axi_rdata;
            wire [                 1:0] m0_cache_axi_rresp;
            wire m0_cache_axi_rlast, m0_cache_axi_rvalid, m0_cache_axi_rready;
            // Start the ICache invalidation as soon as a buffered M1 write
            // address targets IMEM.  The address remains stable until the AXI
            // handshake, so this is conservatively early but never late.  In
            // particular, it avoids feeding the fabric AWREADY arbitration
            // cone back into the cache RAM control path.
            wire m0_icache_invalidate =
                m1_fabric_axi_awvalid &&
                (m1_fabric_axi_awaddr[C_AXI_ADDR_WIDTH-1:IMEM_ADDR_WIDTH_L] ==
                 IMEM_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:IMEM_ADDR_WIDTH_L]);

            // M0 没有写通道，但通用缓存仍使用统一接口
            // READ_ONLY 将写侧信号固定为零并直接通过，同时保留可缓存的取指读访问
            axi_lite_cache #(
                .ENABLE_CACHE     (1'b1),
                .READ_ONLY        (1'b1),
                .CACHE_WAYS       (ICACHE_WAYS),
                .CACHE_ENTRIES    (ICACHE_ENTRIES),
                .READ_OUTSTANDING_DEPTH(ICACHE_OUTSTANDING_DEPTH),
                .ENABLE_READ_PREFETCH(ICACHE_PREFETCH),
                .C_AXI_DATA_WIDTH (C_AXI_DATA_WIDTH),
                .C_AXI_ADDR_WIDTH (C_AXI_ADDR_WIDTH),
                .C_AXI_ID_WIDTH   (C_AXI_ID_WIDTH),
                .CACHE_ADDR_WIDTH (IMEM_ADDR_WIDTH_L),
                .CACHE_BASE_ADDR  (IMEM_BASE_ADDR_L)
            ) u_m0_axi_icache (
                .clk          (clk),
                .rst_n        (rst_n),
                .invalidate_i (m0_icache_invalidate),
                .S_AXI_AWID   ('0), .S_AXI_AWADDR ('0), .S_AXI_AWLEN('0),
                .S_AXI_AWSIZE ('0), .S_AXI_AWBURST('0), .S_AXI_AWLOCK(1'b0),
                .S_AXI_AWCACHE('0), .S_AXI_AWQOS('0),
                .S_AXI_AWPROT (3'b000),
                .S_AXI_AWVALID(1'b0),
                .S_AXI_AWREADY(),
                .S_AXI_WDATA  ('0), .S_AXI_WLAST(1'b1),
                .S_AXI_WSTRB  ('0),
                .S_AXI_WVALID (1'b0),
                .S_AXI_WREADY (),
                .S_AXI_BID    (), .S_AXI_BRESP  (),
                .S_AXI_BVALID (),
                .S_AXI_BREADY (),
                .S_AXI_ARID   (M0_AXI_ARID), .S_AXI_ARADDR (M0_AXI_ARADDR),
                .S_AXI_ARLEN  (M0_AXI_ARLEN), .S_AXI_ARSIZE(M0_AXI_ARSIZE),
                .S_AXI_ARBURST(M0_AXI_ARBURST), .S_AXI_ARLOCK(M0_AXI_ARLOCK),
                .S_AXI_ARCACHE(M0_AXI_ARCACHE), .S_AXI_ARQOS(M0_AXI_ARQOS),
                .S_AXI_ARPROT (M0_AXI_ARPROT),
                .S_AXI_ARVALID(M0_AXI_ARVALID),
                .S_AXI_ARREADY(M0_AXI_ARREADY),
                .S_AXI_RID    (M0_AXI_RID), .S_AXI_RDATA(M0_AXI_RDATA),
                .S_AXI_RRESP  (M0_AXI_RRESP),
                .S_AXI_RLAST  (M0_AXI_RLAST),
                .S_AXI_RVALID (M0_AXI_RVALID),
                .S_AXI_RREADY (M0_AXI_RREADY),
                .M_AXI_AWID   (), .M_AXI_AWADDR (), .M_AXI_AWLEN(),
                .M_AXI_AWSIZE (), .M_AXI_AWBURST(), .M_AXI_AWLOCK(),
                .M_AXI_AWCACHE(), .M_AXI_AWQOS(),
                .M_AXI_AWPROT (),
                .M_AXI_AWVALID(),
                .M_AXI_AWREADY(1'b0),
                .M_AXI_WDATA  (), .M_AXI_WLAST(),
                .M_AXI_WSTRB  (),
                .M_AXI_WVALID (),
                .M_AXI_WREADY (1'b0),
                .M_AXI_BID    ('0), .M_AXI_BRESP(2'b00),
                .M_AXI_BVALID (1'b0),
                .M_AXI_BREADY (),
                .M_AXI_ARID   (m0_cache_axi_arid), .M_AXI_ARADDR(m0_cache_axi_araddr),
                .M_AXI_ARLEN  (m0_cache_axi_arlen), .M_AXI_ARSIZE(m0_cache_axi_arsize),
                .M_AXI_ARBURST(m0_cache_axi_arburst), .M_AXI_ARLOCK(m0_cache_axi_arlock),
                .M_AXI_ARCACHE(m0_cache_axi_arcache), .M_AXI_ARQOS(m0_cache_axi_arqos),
                .M_AXI_ARPROT (m0_cache_axi_arprot),
                .M_AXI_ARVALID(m0_cache_axi_arvalid),
                .M_AXI_ARREADY(m0_cache_axi_arready),
                .M_AXI_RID    (m0_cache_axi_rid), .M_AXI_RDATA(m0_cache_axi_rdata),
                .M_AXI_RRESP  (m0_cache_axi_rresp),
                .M_AXI_RLAST  (m0_cache_axi_rlast),
                .M_AXI_RVALID (m0_cache_axi_rvalid),
                .M_AXI_RREADY (m0_cache_axi_rready)
            );

            axi_full_read_fifo #(
                .C_AXI_ID_WIDTH(C_AXI_ID_WIDTH),
                .C_AXI_DATA_WIDTH(C_AXI_DATA_WIDTH),
                .C_AXI_ADDR_WIDTH(C_AXI_ADDR_WIDTH),
                .STAGES          (AXI_PINGPONG_MASTER_STAGES)
            ) u_m0_axi_pingpong (
                .clk          (clk),
                .rst_n        (rst_n),
                .S_AXI_ARID(m0_cache_axi_arid), .S_AXI_ARADDR(m0_cache_axi_araddr),
                .S_AXI_ARLEN(m0_cache_axi_arlen), .S_AXI_ARSIZE(m0_cache_axi_arsize),
                .S_AXI_ARBURST(m0_cache_axi_arburst), .S_AXI_ARLOCK(m0_cache_axi_arlock),
                .S_AXI_ARCACHE(m0_cache_axi_arcache), .S_AXI_ARQOS(m0_cache_axi_arqos),
                .S_AXI_ARPROT (m0_cache_axi_arprot),
                .S_AXI_ARVALID(m0_cache_axi_arvalid),
                .S_AXI_ARREADY(m0_cache_axi_arready),
                .S_AXI_RID(m0_cache_axi_rid), .S_AXI_RDATA(m0_cache_axi_rdata),
                .S_AXI_RRESP  (m0_cache_axi_rresp),
                .S_AXI_RLAST(m0_cache_axi_rlast),
                .S_AXI_RVALID (m0_cache_axi_rvalid),
                .S_AXI_RREADY (m0_cache_axi_rready),
                .M_AXI_ARID(m0_fabric_axi_arid), .M_AXI_ARADDR(m0_fabric_axi_araddr),
                .M_AXI_ARLEN(m0_fabric_axi_arlen), .M_AXI_ARSIZE(m0_fabric_axi_arsize),
                .M_AXI_ARBURST(m0_fabric_axi_arburst), .M_AXI_ARLOCK(m0_fabric_axi_arlock),
                .M_AXI_ARCACHE(m0_fabric_axi_arcache), .M_AXI_ARQOS(m0_fabric_axi_arqos),
                .M_AXI_ARPROT (m0_fabric_axi_arprot),
                .M_AXI_ARVALID(m0_fabric_axi_arvalid),
                .M_AXI_ARREADY(m0_fabric_axi_arready),
                .M_AXI_RID(m0_fabric_axi_rid), .M_AXI_RDATA(m0_fabric_axi_rdata),
                .M_AXI_RRESP  (m0_fabric_axi_rresp),
                .M_AXI_RLAST(m0_fabric_axi_rlast),
                .M_AXI_RVALID (m0_fabric_axi_rvalid),
                .M_AXI_RREADY (m0_fabric_axi_rready)
            );
        end else begin : gen_m0_legacy_ingress
            // 原样保留 ICache 引入前的基础连接
            axi_full_read_fifo #(
                .C_AXI_ID_WIDTH(C_AXI_ID_WIDTH),
                .C_AXI_DATA_WIDTH(C_AXI_DATA_WIDTH),
                .C_AXI_ADDR_WIDTH(C_AXI_ADDR_WIDTH),
                .STAGES          (AXI_PINGPONG_MASTER_STAGES)
            ) u_m0_axi_pingpong (
                .clk          (clk),
                .rst_n        (rst_n),
                .S_AXI_ARID(M0_AXI_ARID), .S_AXI_ARADDR(M0_AXI_ARADDR),
                .S_AXI_ARLEN(M0_AXI_ARLEN), .S_AXI_ARSIZE(M0_AXI_ARSIZE),
                .S_AXI_ARBURST(M0_AXI_ARBURST), .S_AXI_ARLOCK(M0_AXI_ARLOCK),
                .S_AXI_ARCACHE(M0_AXI_ARCACHE), .S_AXI_ARQOS(M0_AXI_ARQOS),
                .S_AXI_ARPROT (M0_AXI_ARPROT),
                .S_AXI_ARVALID(M0_AXI_ARVALID),
                .S_AXI_ARREADY(M0_AXI_ARREADY),
                .S_AXI_RID(M0_AXI_RID), .S_AXI_RDATA(M0_AXI_RDATA),
                .S_AXI_RRESP  (M0_AXI_RRESP),
                .S_AXI_RLAST(M0_AXI_RLAST),
                .S_AXI_RVALID (M0_AXI_RVALID),
                .S_AXI_RREADY (M0_AXI_RREADY),
                .M_AXI_ARID(m0_fabric_axi_arid), .M_AXI_ARADDR(m0_fabric_axi_araddr),
                .M_AXI_ARLEN(m0_fabric_axi_arlen), .M_AXI_ARSIZE(m0_fabric_axi_arsize),
                .M_AXI_ARBURST(m0_fabric_axi_arburst), .M_AXI_ARLOCK(m0_fabric_axi_arlock),
                .M_AXI_ARCACHE(m0_fabric_axi_arcache), .M_AXI_ARQOS(m0_fabric_axi_arqos),
                .M_AXI_ARPROT (m0_fabric_axi_arprot),
                .M_AXI_ARVALID(m0_fabric_axi_arvalid),
                .M_AXI_ARREADY(m0_fabric_axi_arready),
                .M_AXI_RID(m0_fabric_axi_rid), .M_AXI_RDATA(m0_fabric_axi_rdata),
                .M_AXI_RRESP  (m0_fabric_axi_rresp),
                .M_AXI_RLAST(m0_fabric_axi_rlast),
                .M_AXI_RVALID (m0_fabric_axi_rvalid),
                .M_AXI_RREADY (m0_fabric_axi_rready)
            );
        end
    endgenerate

    // M1 的 DCache 固定为读写直写模式，写响应成功后才更新本地数据。
    // 任一 DMA 写响应说明外部主设备已经修改共享存储；在响应握手时清空
    // DCache，避免 CPU 在等待命令完成后命中 DMA 写回前的旧缓存行。
    wire m1_dcache_invalidate =
        (ENABLE_NPU_AXI && M2_AXI_BVALID && M2_AXI_BREADY) ||
        (ENABLE_SOC_DMA && M3_AXI_BVALID && M3_AXI_BREADY);
    axi_lite_cache #(
        .ENABLE_CACHE      (ENABLE_DCACHE),
        .READ_ONLY         (1'b0),
        .CACHE_WAYS        (DCACHE_WAYS),
        .CACHE_ENTRIES     (DCACHE_ENTRIES),
        .READ_OUTSTANDING_DEPTH(DCACHE_OUTSTANDING_DEPTH),
        .ENABLE_READ_PREFETCH(DCACHE_PREFETCH),
        .C_AXI_DATA_WIDTH  (C_AXI_DATA_WIDTH),
        .C_AXI_ADDR_WIDTH  (C_AXI_ADDR_WIDTH),
        .C_AXI_ID_WIDTH    (C_AXI_ID_WIDTH),
        .CACHE_ADDR_WIDTH  (DMEM_ADDR_WIDTH_L),
        .CACHE_BASE_ADDR   (DMEM_BASE_ADDR_L)
    ) u_m1_axi_dcache (
        .clk          (clk),
        .rst_n        (rst_n),
        .invalidate_i (m1_dcache_invalidate),
        .S_AXI_AWID(M1_AXI_AWID), .S_AXI_AWADDR(M1_AXI_AWADDR),
        .S_AXI_AWLEN(M1_AXI_AWLEN), .S_AXI_AWSIZE(M1_AXI_AWSIZE),
        .S_AXI_AWBURST(M1_AXI_AWBURST), .S_AXI_AWLOCK(M1_AXI_AWLOCK),
        .S_AXI_AWCACHE(M1_AXI_AWCACHE), .S_AXI_AWQOS(M1_AXI_AWQOS),
        .S_AXI_AWPROT (M1_AXI_AWPROT),
        .S_AXI_AWVALID(M1_AXI_AWVALID),
        .S_AXI_AWREADY(M1_AXI_AWREADY),
        .S_AXI_WDATA(M1_AXI_WDATA), .S_AXI_WLAST(M1_AXI_WLAST),
        .S_AXI_WSTRB  (M1_AXI_WSTRB),
        .S_AXI_WVALID (M1_AXI_WVALID),
        .S_AXI_WREADY (M1_AXI_WREADY),
        .S_AXI_BID(M1_AXI_BID), .S_AXI_BRESP(M1_AXI_BRESP),
        .S_AXI_BVALID (M1_AXI_BVALID),
        .S_AXI_BREADY (M1_AXI_BREADY),
        .S_AXI_ARID(M1_AXI_ARID), .S_AXI_ARADDR(M1_AXI_ARADDR),
        .S_AXI_ARLEN(M1_AXI_ARLEN), .S_AXI_ARSIZE(M1_AXI_ARSIZE),
        .S_AXI_ARBURST(M1_AXI_ARBURST), .S_AXI_ARLOCK(M1_AXI_ARLOCK),
        .S_AXI_ARCACHE(M1_AXI_ARCACHE), .S_AXI_ARQOS(M1_AXI_ARQOS),
        .S_AXI_ARPROT (M1_AXI_ARPROT),
        .S_AXI_ARVALID(M1_AXI_ARVALID),
        .S_AXI_ARREADY(M1_AXI_ARREADY),
        .S_AXI_RID(M1_AXI_RID), .S_AXI_RDATA(M1_AXI_RDATA),
        .S_AXI_RRESP  (M1_AXI_RRESP),
        .S_AXI_RLAST(M1_AXI_RLAST),
        .S_AXI_RVALID (M1_AXI_RVALID),
        .S_AXI_RREADY (M1_AXI_RREADY),
        .M_AXI_AWID(m1_cache_axi_awid), .M_AXI_AWADDR(m1_cache_axi_awaddr),
        .M_AXI_AWLEN(m1_cache_axi_awlen), .M_AXI_AWSIZE(m1_cache_axi_awsize),
        .M_AXI_AWBURST(m1_cache_axi_awburst), .M_AXI_AWLOCK(m1_cache_axi_awlock),
        .M_AXI_AWCACHE(m1_cache_axi_awcache), .M_AXI_AWQOS(m1_cache_axi_awqos),
        .M_AXI_AWPROT (m1_cache_axi_awprot),
        .M_AXI_AWVALID(m1_cache_axi_awvalid),
        .M_AXI_AWREADY(m1_cache_axi_awready),
        .M_AXI_WDATA(m1_cache_axi_wdata), .M_AXI_WLAST(m1_cache_axi_wlast),
        .M_AXI_WSTRB  (m1_cache_axi_wstrb),
        .M_AXI_WVALID (m1_cache_axi_wvalid),
        .M_AXI_WREADY (m1_cache_axi_wready),
        .M_AXI_BID(m1_cache_axi_bid), .M_AXI_BRESP(m1_cache_axi_bresp),
        .M_AXI_BVALID (m1_cache_axi_bvalid),
        .M_AXI_BREADY (m1_cache_axi_bready),
        .M_AXI_ARID(m1_cache_axi_arid), .M_AXI_ARADDR(m1_cache_axi_araddr),
        .M_AXI_ARLEN(m1_cache_axi_arlen), .M_AXI_ARSIZE(m1_cache_axi_arsize),
        .M_AXI_ARBURST(m1_cache_axi_arburst), .M_AXI_ARLOCK(m1_cache_axi_arlock),
        .M_AXI_ARCACHE(m1_cache_axi_arcache), .M_AXI_ARQOS(m1_cache_axi_arqos),
        .M_AXI_ARPROT (m1_cache_axi_arprot),
        .M_AXI_ARVALID(m1_cache_axi_arvalid),
        .M_AXI_ARREADY(m1_cache_axi_arready),
        .M_AXI_RID(m1_cache_axi_rid), .M_AXI_RDATA(m1_cache_axi_rdata),
        .M_AXI_RRESP  (m1_cache_axi_rresp),
        .M_AXI_RLAST(m1_cache_axi_rlast),
        .M_AXI_RVALID (m1_cache_axi_rvalid),
        .M_AXI_RREADY (m1_cache_axi_rready)
    );

    // M1 的各 AXI4-Full 通道独立 FIFO，DCache 和 AXI 主设备各自限制未完成事务数量。
    // FIFO 不记录跨通道事务计数。
    axi_full_pingpong #(
        .C_AXI_ID_WIDTH(C_AXI_ID_WIDTH),
        .C_AXI_DATA_WIDTH(C_AXI_DATA_WIDTH),
        .C_AXI_ADDR_WIDTH(C_AXI_ADDR_WIDTH),
        .STAGES          (AXI_PINGPONG_MASTER_STAGES)
    ) u_m1_axi_pingpong (
        .clk          (clk),
        .rst_n        (rst_n),
        .S_AXI_AWID(m1_cache_axi_awid), .S_AXI_AWADDR(m1_cache_axi_awaddr),
        .S_AXI_AWLEN(m1_cache_axi_awlen), .S_AXI_AWSIZE(m1_cache_axi_awsize),
        .S_AXI_AWBURST(m1_cache_axi_awburst), .S_AXI_AWLOCK(m1_cache_axi_awlock),
        .S_AXI_AWCACHE(m1_cache_axi_awcache), .S_AXI_AWQOS(m1_cache_axi_awqos),
        .S_AXI_AWPROT (m1_cache_axi_awprot),
        .S_AXI_AWVALID(m1_cache_axi_awvalid),
        .S_AXI_AWREADY(m1_cache_axi_awready),
        .S_AXI_WDATA(m1_cache_axi_wdata), .S_AXI_WLAST(m1_cache_axi_wlast),
        .S_AXI_WSTRB  (m1_cache_axi_wstrb),
        .S_AXI_WVALID (m1_cache_axi_wvalid),
        .S_AXI_WREADY (m1_cache_axi_wready),
        .S_AXI_BID(m1_cache_axi_bid), .S_AXI_BRESP(m1_cache_axi_bresp),
        .S_AXI_BVALID (m1_cache_axi_bvalid),
        .S_AXI_BREADY (m1_cache_axi_bready),
        .S_AXI_ARID(m1_cache_axi_arid), .S_AXI_ARADDR(m1_cache_axi_araddr),
        .S_AXI_ARLEN(m1_cache_axi_arlen), .S_AXI_ARSIZE(m1_cache_axi_arsize),
        .S_AXI_ARBURST(m1_cache_axi_arburst), .S_AXI_ARLOCK(m1_cache_axi_arlock),
        .S_AXI_ARCACHE(m1_cache_axi_arcache), .S_AXI_ARQOS(m1_cache_axi_arqos),
        .S_AXI_ARPROT (m1_cache_axi_arprot),
        .S_AXI_ARVALID(m1_cache_axi_arvalid),
        .S_AXI_ARREADY(m1_cache_axi_arready),
        .S_AXI_RID(m1_cache_axi_rid), .S_AXI_RDATA(m1_cache_axi_rdata),
        .S_AXI_RRESP  (m1_cache_axi_rresp),
        .S_AXI_RLAST(m1_cache_axi_rlast),
        .S_AXI_RVALID (m1_cache_axi_rvalid),
        .S_AXI_RREADY (m1_cache_axi_rready),
        .M_AXI_AWID(m1_fabric_axi_awid), .M_AXI_AWADDR(m1_fabric_axi_awaddr),
        .M_AXI_AWLEN(m1_fabric_axi_awlen), .M_AXI_AWSIZE(m1_fabric_axi_awsize),
        .M_AXI_AWBURST(m1_fabric_axi_awburst), .M_AXI_AWLOCK(m1_fabric_axi_awlock),
        .M_AXI_AWCACHE(m1_fabric_axi_awcache), .M_AXI_AWQOS(m1_fabric_axi_awqos),
        .M_AXI_AWPROT (m1_fabric_axi_awprot),
        .M_AXI_AWVALID(m1_fabric_axi_awvalid),
        .M_AXI_AWREADY(m1_fabric_axi_awready),
        .M_AXI_WDATA(m1_fabric_axi_wdata), .M_AXI_WLAST(m1_fabric_axi_wlast),
        .M_AXI_WSTRB  (m1_fabric_axi_wstrb),
        .M_AXI_WVALID (m1_fabric_axi_wvalid),
        .M_AXI_WREADY (m1_fabric_axi_wready),
        .M_AXI_BID(m1_fabric_axi_bid), .M_AXI_BRESP(m1_fabric_axi_bresp),
        .M_AXI_BVALID (m1_fabric_axi_bvalid),
        .M_AXI_BREADY (m1_fabric_axi_bready),
        .M_AXI_ARID(m1_fabric_axi_arid), .M_AXI_ARADDR(m1_fabric_axi_araddr),
        .M_AXI_ARLEN(m1_fabric_axi_arlen), .M_AXI_ARSIZE(m1_fabric_axi_arsize),
        .M_AXI_ARBURST(m1_fabric_axi_arburst), .M_AXI_ARLOCK(m1_fabric_axi_arlock),
        .M_AXI_ARCACHE(m1_fabric_axi_arcache), .M_AXI_ARQOS(m1_fabric_axi_arqos),
        .M_AXI_ARPROT (m1_fabric_axi_arprot),
        .M_AXI_ARVALID(m1_fabric_axi_arvalid),
        .M_AXI_ARREADY(m1_fabric_axi_arready),
        .M_AXI_RID(m1_fabric_axi_rid), .M_AXI_RDATA(m1_fabric_axi_rdata),
        .M_AXI_RRESP  (m1_fabric_axi_rresp),
        .M_AXI_RLAST(m1_fabric_axi_rlast),
        .M_AXI_RVALID (m1_fabric_axi_rvalid),
        .M_AXI_RREADY (m1_fabric_axi_rready)
    );

    wire is_m0_imem_r = (m0_fabric_axi_araddr[C_AXI_ADDR_WIDTH-1:IMEM_ADDR_WIDTH_L] ==
                         IMEM_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:IMEM_ADDR_WIDTH_L]);

    wire is_m1_imem_r  = (m1_fabric_axi_araddr[C_AXI_ADDR_WIDTH-1:IMEM_ADDR_WIDTH_L]  ==
                          IMEM_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:IMEM_ADDR_WIDTH_L]);
    wire is_m1_dmem_r  = (m1_fabric_axi_araddr[C_AXI_ADDR_WIDTH-1:DMEM_ADDR_WIDTH_L]  ==
                          DMEM_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:DMEM_ADDR_WIDTH_L]);
    wire is_m1_dm_r    = HAS_DM_L &&
                         (m1_fabric_axi_araddr[C_AXI_ADDR_WIDTH-1:DM_ADDR_WIDTH_L] ==
                          DM_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:DM_ADDR_WIDTH_L]);
    wire is_m1_apb_r   = (m1_fabric_axi_araddr[C_AXI_ADDR_WIDTH-1:APB_ADDR_WIDTH_L]   ==
                          APB_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:APB_ADDR_WIDTH_L]);
    wire is_m1_clint_r = (m1_fabric_axi_araddr[C_AXI_ADDR_WIDTH-1:CLINT_ADDR_WIDTH_L] ==
                          CLINT_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:CLINT_ADDR_WIDTH_L]);
    wire is_m1_plic_r  = (m1_fabric_axi_araddr[C_AXI_ADDR_WIDTH-1:PLIC_ADDR_WIDTH_L]  ==
                          PLIC_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:PLIC_ADDR_WIDTH_L]);
    wire is_m1_npu_r   = ENABLE_NPU_AXI &&
                         (m1_fabric_axi_araddr[C_AXI_ADDR_WIDTH-1:NPU_ADDR_WIDTH] ==
                          NPU_BASE_ADDR[C_AXI_ADDR_WIDTH-1:NPU_ADDR_WIDTH]);
    wire is_m1_ddr_r   = (ENABLE_DDR_SIM || ENABLE_EXTERNAL_DDR) &&
                         (m1_fabric_axi_araddr >= DDR_SIM_BASE_ADDR) &&
                         ((m1_fabric_axi_araddr - DDR_SIM_BASE_ADDR) < DDR_SIM_SIZE_BYTES);

    wire is_m1_imem_w  = (m1_fabric_axi_awaddr[C_AXI_ADDR_WIDTH-1:IMEM_ADDR_WIDTH_L]  ==
                          IMEM_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:IMEM_ADDR_WIDTH_L]);
    wire is_m1_dmem_w  = (m1_fabric_axi_awaddr[C_AXI_ADDR_WIDTH-1:DMEM_ADDR_WIDTH_L]  ==
                          DMEM_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:DMEM_ADDR_WIDTH_L]);
    wire is_m1_dm_w    = HAS_DM_L &&
                         (m1_fabric_axi_awaddr[C_AXI_ADDR_WIDTH-1:DM_ADDR_WIDTH_L] ==
                          DM_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:DM_ADDR_WIDTH_L]);
    wire is_m1_apb_w   = (m1_fabric_axi_awaddr[C_AXI_ADDR_WIDTH-1:APB_ADDR_WIDTH_L]   ==
                          APB_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:APB_ADDR_WIDTH_L]);
    wire is_m1_clint_w = (m1_fabric_axi_awaddr[C_AXI_ADDR_WIDTH-1:CLINT_ADDR_WIDTH_L] ==
                          CLINT_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:CLINT_ADDR_WIDTH_L]);
    wire is_m1_plic_w  = (m1_fabric_axi_awaddr[C_AXI_ADDR_WIDTH-1:PLIC_ADDR_WIDTH_L]  ==
                          PLIC_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:PLIC_ADDR_WIDTH_L]);
    wire is_m1_npu_w   = ENABLE_NPU_AXI &&
                         (m1_fabric_axi_awaddr[C_AXI_ADDR_WIDTH-1:NPU_ADDR_WIDTH] ==
                          NPU_BASE_ADDR[C_AXI_ADDR_WIDTH-1:NPU_ADDR_WIDTH]);
    wire is_m1_ddr_w   = (ENABLE_DDR_SIM || ENABLE_EXTERNAL_DDR) &&
                         (m1_fabric_axi_awaddr >= DDR_SIM_BASE_ADDR) &&
                         ((m1_fabric_axi_awaddr - DDR_SIM_BASE_ADDR) < DDR_SIM_SIZE_BYTES);

    // Both DMA masters reach the native DTCM and simulated/external DDR
    // windows.  Each target gets explicit read and write ownership tokens, so
    // a response cannot be consumed by a different master while one stalls.
    wire is_m2_dmem_r  = ENABLE_NPU_AXI &&
                         (M2_AXI_ARADDR[C_AXI_ADDR_WIDTH-1:DMEM_ADDR_WIDTH_L] ==
                          DMEM_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:DMEM_ADDR_WIDTH_L]);
    wire is_m2_dmem_w  = ENABLE_NPU_AXI &&
                         (M2_AXI_AWADDR[C_AXI_ADDR_WIDTH-1:DMEM_ADDR_WIDTH_L] ==
                          DMEM_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:DMEM_ADDR_WIDTH_L]);
    wire is_m2_ddr_r   = ENABLE_NPU_AXI && (ENABLE_DDR_SIM || ENABLE_EXTERNAL_DDR) &&
                         (M2_AXI_ARADDR >= DDR_SIM_BASE_ADDR) &&
                         ((M2_AXI_ARADDR - DDR_SIM_BASE_ADDR) < DDR_SIM_SIZE_BYTES);
    wire is_m2_ddr_w   = ENABLE_NPU_AXI && (ENABLE_DDR_SIM || ENABLE_EXTERNAL_DDR) &&
                         (M2_AXI_AWADDR >= DDR_SIM_BASE_ADDR) &&
                         ((M2_AXI_AWADDR - DDR_SIM_BASE_ADDR) < DDR_SIM_SIZE_BYTES);
    wire is_m3_dmem_r  = ENABLE_SOC_DMA &&
                         (M3_AXI_ARADDR[C_AXI_ADDR_WIDTH-1:DMEM_ADDR_WIDTH_L] ==
                          DMEM_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:DMEM_ADDR_WIDTH_L]);
    wire is_m3_dmem_w  = ENABLE_SOC_DMA &&
                         (M3_AXI_AWADDR[C_AXI_ADDR_WIDTH-1:DMEM_ADDR_WIDTH_L] ==
                          DMEM_BASE_ADDR_L[C_AXI_ADDR_WIDTH-1:DMEM_ADDR_WIDTH_L]);
    wire is_m3_ddr_r   = ENABLE_SOC_DMA && (ENABLE_DDR_SIM || ENABLE_EXTERNAL_DDR) &&
                         (M3_AXI_ARADDR >= DDR_SIM_BASE_ADDR) &&
                         ((M3_AXI_ARADDR - DDR_SIM_BASE_ADDR) < DDR_SIM_SIZE_BYTES);
    wire is_m3_ddr_w   = ENABLE_SOC_DMA && (ENABLE_DDR_SIM || ENABLE_EXTERNAL_DDR) &&
                         (M3_AXI_AWADDR >= DDR_SIM_BASE_ADDR) &&
                         ((M3_AXI_AWADDR - DDR_SIM_BASE_ADDR) < DDR_SIM_SIZE_BYTES);

    // 以下信号描述 M0/M1 访问 IMEM 时的读地址请求和授权；同拍冲突时由 M1 优先
    wire m0_has_imem_ar_req;
    wire m1_has_imem_ar_req;
    wire m0_imem_ar_grant;
    wire m1_imem_ar_grant;

    // 以下信号根据 M1 读地址选择 DMEM、调试模块、APB、CLINT、PLIC、NPU 或模拟 DDR，并产生对应授权
    wire m1_has_dmem_ar_req;
    wire m1_has_dm_ar_req;
    wire m1_has_apb_ar_req;
    wire m1_has_clint_ar_req;
    wire m1_has_plic_ar_req;
    wire m1_has_npu_ar_req;
    wire m1_has_ddr_ar_req;
    wire m1_dmem_ar_grant;
    wire m1_dm_ar_grant;
    wire m1_apb_ar_grant;
    wire m1_clint_ar_grant;
    wire m1_plic_ar_grant;
    wire m1_npu_ar_grant;
    wire m1_ddr_ar_grant;

    // 以下信号选择当前应返回给 M0 或 M1 的读响应，并只对被选从端施加 RREADY
    wire m0_select_imem_r;
    wire m1_select_imem_r;
    wire m1_select_dmem_r;
    wire m1_select_dm_r;
    wire m1_select_apb_r;
    wire m1_select_clint_r;
    wire m1_select_plic_r;
    wire m1_select_npu_r;
    wire m1_select_ddr_r;
    wire m0_imem_rready;
    wire m1_imem_rready;
    wire m1_dmem_rready;
    wire m1_dm_rready;
    wire m1_apb_rready;
    wire m1_clint_rready;
    wire m1_plic_rready;
    wire m1_npu_rready;
    wire m1_ddr_rready;

    // 以下信号根据 M1 写地址选择从端，并保存选择结果以支持 AW 和 W 分拍握手
    wire m1_has_imem_aw_req;
    wire m1_has_dmem_aw_req;
    wire m1_has_dm_aw_req;
    wire m1_has_apb_aw_req;
    wire m1_has_clint_aw_req;
    wire m1_has_plic_aw_req;
    wire m1_has_npu_aw_req;
    wire m1_has_ddr_aw_req;
    wire m1_imem_aw_grant;
    wire m1_dmem_aw_grant;
    wire m1_dm_aw_grant;
    wire m1_apb_aw_grant;
    wire m1_clint_aw_grant;
    wire m1_plic_aw_grant;
    wire m1_npu_aw_grant;
    wire m1_ddr_aw_grant;
    wire m1_select_imem_w;
    wire m1_select_dmem_w;
    wire m1_select_dm_w;
    wire m1_select_apb_w;
    wire m1_select_clint_w;
    wire m1_select_plic_w;
    wire m1_select_npu_w;
    wire m1_select_ddr_w;
    wire m1_select_imem_b;
    wire m1_select_dmem_b;
    wire m1_select_dm_b;
    wire m1_select_apb_b;
    wire m1_select_clint_b;
    wire m1_select_plic_b;
    wire m1_select_npu_b;
    wire m1_select_ddr_b;

    // 以下计数器记录各读从端尚未返回的事务数；对应传输信号只在 valid/ready 握手完成时置位
    wire [3:0] m0_imem_r_outstanding_cnt;
    wire [3:0] m1_imem_r_outstanding_cnt;
    wire [3:0] m1_dmem_r_outstanding_cnt;
    wire [3:0] m1_dm_r_outstanding_cnt;
    wire [3:0] m1_apb_r_outstanding_cnt;
    wire [3:0] m1_clint_r_outstanding_cnt;
    wire [3:0] m1_plic_r_outstanding_cnt;
    wire [3:0] m1_npu_r_outstanding_cnt;
    wire [3:0] m1_ddr_r_outstanding_cnt;

    wire m0_has_active_imem_r = m0_imem_r_outstanding_cnt > 0;
    wire m1_has_active_imem_r = m1_imem_r_outstanding_cnt > 0;
    wire m1_has_active_dmem_r = m1_dmem_r_outstanding_cnt > 0;
    wire m1_has_active_dm_r = m1_dm_r_outstanding_cnt > 0;
    wire m1_has_active_apb_r = m1_apb_r_outstanding_cnt > 0;
    wire m1_has_active_clint_r = m1_clint_r_outstanding_cnt > 0;
    wire m1_has_active_plic_r = m1_plic_r_outstanding_cnt > 0;
    wire m1_has_active_npu_r = m1_npu_r_outstanding_cnt > 0;
    wire m1_has_active_ddr_r = m1_ddr_r_outstanding_cnt > 0;

    wire m0_imem_ar_trans = m0_imem_ar_grant && imem_xbar_axi_ARREADY;
    wire m0_imem_r_trans  = m0_fabric_axi_rvalid && m0_fabric_axi_rready && m0_fabric_axi_rlast;

    wire m1_imem_ar_trans  = m1_imem_ar_grant  && imem_xbar_axi_ARREADY;
    wire m1_dmem_ar_trans  = m1_dmem_ar_grant  && dmem_xbar_axi_ARREADY;
    wire m1_dm_ar_trans    = m1_dm_ar_grant    && dm_xbar_axi_ARREADY;
    wire m1_apb_ar_trans   = m1_apb_ar_grant   && om0_xbar_axi_ARREADY;
    wire m1_clint_ar_trans = m1_clint_ar_grant && om1_xbar_axi_ARREADY;
    wire m1_plic_ar_trans  = m1_plic_ar_grant  && om2_xbar_axi_ARREADY;
    wire m1_npu_ar_trans   = m1_npu_ar_grant   && om3_xbar_axi_ARREADY;
    wire m1_ddr_ar_trans   = m1_ddr_ar_grant   && om4_xbar_axi_ARREADY;
    wire [7:0] m1_ar_trans_target = {
        m1_ddr_ar_trans, m1_npu_ar_trans, m1_plic_ar_trans, m1_clint_ar_trans, m1_apb_ar_trans,
        m1_dm_ar_trans, m1_dmem_ar_trans, m1_imem_ar_trans
    };

    wire m1_imem_r_trans  = m1_fabric_axi_rvalid && m1_fabric_axi_rready && m1_select_imem_r && imem_xbar_axi_RLAST;
    wire m1_dmem_r_trans  = m1_fabric_axi_rvalid && m1_fabric_axi_rready && m1_select_dmem_r && dmem_xbar_axi_RLAST;
    wire m1_dm_r_trans    = m1_fabric_axi_rvalid && m1_fabric_axi_rready && m1_select_dm_r && dm_xbar_axi_RLAST;
    wire m1_apb_r_trans   = m1_fabric_axi_rvalid && m1_fabric_axi_rready && m1_select_apb_r && om0_xbar_axi_RLAST;
    wire m1_clint_r_trans = m1_fabric_axi_rvalid && m1_fabric_axi_rready && m1_select_clint_r && om1_xbar_axi_RLAST;
    wire m1_plic_r_trans  = m1_fabric_axi_rvalid && m1_fabric_axi_rready && m1_select_plic_r && om2_xbar_axi_RLAST;
    wire m1_npu_r_trans   = m1_fabric_axi_rvalid && m1_fabric_axi_rready && m1_select_npu_r && om3_xbar_axi_RLAST;
    wire m1_ddr_r_trans   = m1_fabric_axi_rvalid && m1_fabric_axi_rready && m1_select_ddr_r && om4_xbar_axi_RLAST;

    // 以下计数器记录已接受 AW 但尚未接收 W 数据的写事务，并保持 W 通道目标不变
    wire [3:0] m1_imem_w_outstanding_cnt;
    wire [3:0] m1_dmem_w_outstanding_cnt;
    wire [3:0] m1_dm_w_outstanding_cnt;
    wire [3:0] m1_apb_w_outstanding_cnt;
    wire [3:0] m1_clint_w_outstanding_cnt;
    wire [3:0] m1_plic_w_outstanding_cnt;
    wire [3:0] m1_npu_w_outstanding_cnt;
    wire [3:0] m1_ddr_w_outstanding_cnt;

    wire m1_has_active_imem_w = m1_imem_w_outstanding_cnt > 0;
    wire m1_has_active_dmem_w = m1_dmem_w_outstanding_cnt > 0;
    wire m1_has_active_dm_w = m1_dm_w_outstanding_cnt > 0;
    wire m1_has_active_apb_w = m1_apb_w_outstanding_cnt > 0;
    wire m1_has_active_clint_w = m1_clint_w_outstanding_cnt > 0;
    wire m1_has_active_plic_w = m1_plic_w_outstanding_cnt > 0;
    wire m1_has_active_npu_w = m1_npu_w_outstanding_cnt > 0;
    wire m1_has_active_ddr_w = m1_ddr_w_outstanding_cnt > 0;

    wire m1_imem_aw_trans  = m1_imem_aw_grant  && imem_xbar_axi_AWREADY;
    wire m1_dmem_aw_trans  = m1_dmem_aw_grant  && dmem_xbar_axi_AWREADY;
    wire m1_dm_aw_trans    = m1_dm_aw_grant    && dm_xbar_axi_AWREADY;
    wire m1_apb_aw_trans   = m1_apb_aw_grant   && om0_xbar_axi_AWREADY;
    wire m1_clint_aw_trans = m1_clint_aw_grant && om1_xbar_axi_AWREADY;
    wire m1_plic_aw_trans  = m1_plic_aw_grant  && om2_xbar_axi_AWREADY;
    wire m1_npu_aw_trans   = m1_npu_aw_grant   && om3_xbar_axi_AWREADY;
    wire m1_ddr_aw_trans   = m1_ddr_aw_grant   && om4_xbar_axi_AWREADY;
    wire [7:0] m1_aw_trans_target = {
        m1_ddr_aw_trans, m1_npu_aw_trans, m1_plic_aw_trans, m1_clint_aw_trans, m1_apb_aw_trans,
        m1_dm_aw_trans, m1_dmem_aw_trans, m1_imem_aw_trans
    };

    wire m1_imem_w_trans  = m1_fabric_axi_wvalid && imem_xbar_axi_WREADY && m1_select_imem_w && m1_fabric_axi_wlast;
    wire m1_dmem_w_trans  = m1_fabric_axi_wvalid && dmem_xbar_axi_WREADY && m1_select_dmem_w && m1_fabric_axi_wlast;
    wire m1_dm_w_trans    = m1_fabric_axi_wvalid && dm_xbar_axi_WREADY   && m1_select_dm_w && m1_fabric_axi_wlast;
    wire m1_apb_w_trans   = m1_fabric_axi_wvalid && om0_xbar_axi_WREADY  && m1_select_apb_w && m1_fabric_axi_wlast;
    wire m1_clint_w_trans = m1_fabric_axi_wvalid && om1_xbar_axi_WREADY  && m1_select_clint_w && m1_fabric_axi_wlast;
    wire m1_plic_w_trans  = m1_fabric_axi_wvalid && om2_xbar_axi_WREADY  && m1_select_plic_w && m1_fabric_axi_wlast;
    wire m1_npu_w_trans   = m1_fabric_axi_wvalid && om3_xbar_axi_WREADY  && m1_select_npu_w && m1_fabric_axi_wlast;
    wire m1_ddr_w_trans   = m1_fabric_axi_wvalid && om4_xbar_axi_WREADY  && m1_select_ddr_w && m1_fabric_axi_wlast;

    // 以下计数器记录已完成最后一个 W beat、但尚未向 M1 返回 B 响应的写事务。
    // B 只能在 WLAST 被从端接收后产生，因此不在 AW 握手时预支一个
    // B 路由令牌；这也保证 B 通道不会借用 AW 同拍的组合路径。
    wire [3:0] m1_imem_b_outstanding_cnt;
    wire [3:0] m1_dmem_b_outstanding_cnt;
    wire [3:0] m1_dm_b_outstanding_cnt;
    wire [3:0] m1_apb_b_outstanding_cnt;
    wire [3:0] m1_clint_b_outstanding_cnt;
    wire [3:0] m1_plic_b_outstanding_cnt;
    wire [3:0] m1_npu_b_outstanding_cnt;
    wire [3:0] m1_ddr_b_outstanding_cnt;

    wire m1_has_active_imem_b = m1_imem_b_outstanding_cnt > 0;
    wire m1_has_active_dmem_b = m1_dmem_b_outstanding_cnt > 0;
    wire m1_has_active_dm_b = m1_dm_b_outstanding_cnt > 0;
    wire m1_has_active_apb_b = m1_apb_b_outstanding_cnt > 0;
    wire m1_has_active_clint_b = m1_clint_b_outstanding_cnt > 0;
    wire m1_has_active_plic_b = m1_plic_b_outstanding_cnt > 0;
    wire m1_has_active_npu_b = m1_npu_b_outstanding_cnt > 0;
    wire m1_has_active_ddr_b = m1_ddr_b_outstanding_cnt > 0;

    wire m1_imem_b_trans  = imem_xbar_axi_BVALID && m1_fabric_axi_bready && m1_select_imem_b;
    wire m1_dmem_b_trans  = dmem_xbar_axi_BVALID && m1_fabric_axi_bready && m1_select_dmem_b;
    wire m1_dm_b_trans    = dm_xbar_axi_BVALID   && m1_fabric_axi_bready && m1_select_dm_b;
    wire m1_apb_b_trans   = om0_xbar_axi_BVALID  && m1_fabric_axi_bready && m1_select_apb_b;
    wire m1_clint_b_trans = om1_xbar_axi_BVALID  && m1_fabric_axi_bready && m1_select_clint_b;
    wire m1_plic_b_trans  = om2_xbar_axi_BVALID  && m1_fabric_axi_bready && m1_select_plic_b;
    wire m1_npu_b_trans   = om3_xbar_axi_BVALID  && m1_fabric_axi_bready && m1_select_npu_b;
    wire m1_ddr_b_trans   = om4_xbar_axi_BVALID  && m1_fabric_axi_bready && m1_select_ddr_b;

    // bus_trans_cnt 根据地址接受和响应消费事件更新各从端未完成事务数，避免响应被路由到错误主端
    wire [3:0] m0_imem_r_outstanding_cnt_nxt;
    wire [3:0] m1_imem_r_outstanding_cnt_nxt;
    wire [3:0] m1_dmem_r_outstanding_cnt_nxt;
    wire [3:0] m1_dm_r_outstanding_cnt_nxt;
    wire [3:0] m1_apb_r_outstanding_cnt_nxt;
    wire [3:0] m1_clint_r_outstanding_cnt_nxt;
    wire [3:0] m1_plic_r_outstanding_cnt_nxt;
    wire [3:0] m1_npu_r_outstanding_cnt_nxt;
    wire [3:0] m1_ddr_r_outstanding_cnt_nxt;

    wire [3:0] m1_imem_w_outstanding_cnt_nxt;
    wire [3:0] m1_dmem_w_outstanding_cnt_nxt;
    wire [3:0] m1_dm_w_outstanding_cnt_nxt;
    wire [3:0] m1_apb_w_outstanding_cnt_nxt;
    wire [3:0] m1_clint_w_outstanding_cnt_nxt;
    wire [3:0] m1_plic_w_outstanding_cnt_nxt;
    wire [3:0] m1_npu_w_outstanding_cnt_nxt;
    wire [3:0] m1_ddr_w_outstanding_cnt_nxt;

    wire [3:0] m1_imem_b_outstanding_cnt_nxt;
    wire [3:0] m1_dmem_b_outstanding_cnt_nxt;
    wire [3:0] m1_dm_b_outstanding_cnt_nxt;
    wire [3:0] m1_apb_b_outstanding_cnt_nxt;
    wire [3:0] m1_clint_b_outstanding_cnt_nxt;
    wire [3:0] m1_plic_b_outstanding_cnt_nxt;
    wire [3:0] m1_npu_b_outstanding_cnt_nxt;
    wire [3:0] m1_ddr_b_outstanding_cnt_nxt;

    // 各从端未完成计数共用此增减函数，用于将响应送回正确主端并防止计数溢出
    function automatic [3:0] cnt_nxt(
        input [3:0] cnt,
        input       inc_trans,
        input       dec_trans
    );
        begin
            cnt_nxt = ({4{ inc_trans & ~dec_trans}} & (cnt + 4'd1)) |
                      ({4{~inc_trans &  dec_trans}} & (cnt - 4'd1)) |
                      ({4{(inc_trans & dec_trans) | (~inc_trans & ~dec_trans)}} & cnt);
        end
    endfunction

    assign m0_imem_r_outstanding_cnt_nxt  = cnt_nxt(m0_imem_r_outstanding_cnt,  m0_imem_ar_trans,  m0_imem_r_trans);
    assign m1_imem_r_outstanding_cnt_nxt  = cnt_nxt(m1_imem_r_outstanding_cnt,  m1_imem_ar_trans,  m1_imem_r_trans);
    assign m1_dmem_r_outstanding_cnt_nxt  = cnt_nxt(m1_dmem_r_outstanding_cnt,  m1_dmem_ar_trans,  m1_dmem_r_trans);
    assign m1_dm_r_outstanding_cnt_nxt    = cnt_nxt(m1_dm_r_outstanding_cnt,    m1_dm_ar_trans,    m1_dm_r_trans);
    assign m1_apb_r_outstanding_cnt_nxt   = cnt_nxt(m1_apb_r_outstanding_cnt,   m1_apb_ar_trans,   m1_apb_r_trans);
    assign m1_clint_r_outstanding_cnt_nxt = cnt_nxt(m1_clint_r_outstanding_cnt, m1_clint_ar_trans, m1_clint_r_trans);
    assign m1_plic_r_outstanding_cnt_nxt  = cnt_nxt(m1_plic_r_outstanding_cnt,  m1_plic_ar_trans,  m1_plic_r_trans);
    assign m1_npu_r_outstanding_cnt_nxt   = cnt_nxt(m1_npu_r_outstanding_cnt,   m1_npu_ar_trans,   m1_npu_r_trans);
    assign m1_ddr_r_outstanding_cnt_nxt   = cnt_nxt(m1_ddr_r_outstanding_cnt,   m1_ddr_ar_trans,   m1_ddr_r_trans);

    assign m1_imem_w_outstanding_cnt_nxt  = cnt_nxt(m1_imem_w_outstanding_cnt,  m1_imem_aw_trans,  m1_imem_w_trans);
    assign m1_dmem_w_outstanding_cnt_nxt  = cnt_nxt(m1_dmem_w_outstanding_cnt,  m1_dmem_aw_trans,  m1_dmem_w_trans);
    assign m1_dm_w_outstanding_cnt_nxt    = cnt_nxt(m1_dm_w_outstanding_cnt,    m1_dm_aw_trans,    m1_dm_w_trans);
    assign m1_apb_w_outstanding_cnt_nxt   = cnt_nxt(m1_apb_w_outstanding_cnt,   m1_apb_aw_trans,   m1_apb_w_trans);
    assign m1_clint_w_outstanding_cnt_nxt = cnt_nxt(m1_clint_w_outstanding_cnt, m1_clint_aw_trans, m1_clint_w_trans);
    assign m1_plic_w_outstanding_cnt_nxt  = cnt_nxt(m1_plic_w_outstanding_cnt,  m1_plic_aw_trans,  m1_plic_w_trans);
    assign m1_npu_w_outstanding_cnt_nxt   = cnt_nxt(m1_npu_w_outstanding_cnt,   m1_npu_aw_trans,   m1_npu_w_trans);
    assign m1_ddr_w_outstanding_cnt_nxt   = cnt_nxt(m1_ddr_w_outstanding_cnt,   m1_ddr_aw_trans,   m1_ddr_w_trans);

    assign m1_imem_b_outstanding_cnt_nxt  = cnt_nxt(m1_imem_b_outstanding_cnt,  m1_imem_w_trans,  m1_imem_b_trans);
    assign m1_dmem_b_outstanding_cnt_nxt  = cnt_nxt(m1_dmem_b_outstanding_cnt,  m1_dmem_w_trans,  m1_dmem_b_trans);
    assign m1_dm_b_outstanding_cnt_nxt    = cnt_nxt(m1_dm_b_outstanding_cnt,    m1_dm_w_trans,    m1_dm_b_trans);
    assign m1_apb_b_outstanding_cnt_nxt   = cnt_nxt(m1_apb_b_outstanding_cnt,   m1_apb_w_trans,   m1_apb_b_trans);
    assign m1_clint_b_outstanding_cnt_nxt = cnt_nxt(m1_clint_b_outstanding_cnt, m1_clint_w_trans, m1_clint_b_trans);
    assign m1_plic_b_outstanding_cnt_nxt  = cnt_nxt(m1_plic_b_outstanding_cnt,  m1_plic_w_trans,  m1_plic_b_trans);
    assign m1_npu_b_outstanding_cnt_nxt   = cnt_nxt(m1_npu_b_outstanding_cnt,   m1_npu_w_trans,   m1_npu_b_trans);
    assign m1_ddr_b_outstanding_cnt_nxt   = cnt_nxt(m1_ddr_b_outstanding_cnt,   m1_ddr_w_trans,   m1_ddr_b_trans);

    // ==================== 优先级跟踪寄存器 ====================
    // 位零至位七依次对应 IMEM、DMEM、DM、APB、CLINT、PLIC、NPU 和 DDR。
    reg [7:0] m1_slave_sel_r;
    reg [7:0] m1_slave_sel_b;
    reg [7:0] m1_slave_sel_w;

    wire [7:0] m1_active_r = {
        m1_has_active_ddr_r,
        m1_has_active_npu_r,
        m1_has_active_plic_r,
        m1_has_active_clint_r,
        m1_has_active_apb_r,
        m1_has_active_dm_r,
        m1_has_active_dmem_r,
        m1_has_active_imem_r
    };
    wire [7:0] m1_active_w = {
        m1_has_active_ddr_w,
        m1_has_active_npu_w,
        m1_has_active_plic_w,
        m1_has_active_clint_w,
        m1_has_active_apb_w,
        m1_has_active_dm_w,
        m1_has_active_dmem_w,
        m1_has_active_imem_w
    };
    wire [7:0] m1_active_b = {
        m1_has_active_ddr_b,
        m1_has_active_npu_b,
        m1_has_active_plic_b,
        m1_has_active_clint_b,
        m1_has_active_apb_b,
        m1_has_active_dm_b,
        m1_has_active_dmem_b,
        m1_has_active_imem_b
    };

    // Kept as next-state observability for the directed interconnect testbench.
    // Routing uses the handshake-captured selector tokens below rather than
    // feeding this wide arithmetic cone into a selector register.
    wire [7:0] m1_active_r_nxt = {
        (m1_ddr_r_outstanding_cnt_nxt   > 0),
        (m1_npu_r_outstanding_cnt_nxt   > 0),
        (m1_plic_r_outstanding_cnt_nxt  > 0),
        (m1_clint_r_outstanding_cnt_nxt > 0),
        (m1_apb_r_outstanding_cnt_nxt   > 0),
        (m1_dm_r_outstanding_cnt_nxt    > 0),
        (m1_dmem_r_outstanding_cnt_nxt  > 0),
        (m1_imem_r_outstanding_cnt_nxt  > 0)
    };
    wire [7:0] m1_active_w_nxt = {
        (m1_ddr_w_outstanding_cnt_nxt   > 0),
        (m1_npu_w_outstanding_cnt_nxt   > 0),
        (m1_plic_w_outstanding_cnt_nxt  > 0),
        (m1_clint_w_outstanding_cnt_nxt > 0),
        (m1_apb_w_outstanding_cnt_nxt   > 0),
        (m1_dm_w_outstanding_cnt_nxt    > 0),
        (m1_dmem_w_outstanding_cnt_nxt  > 0),
        (m1_imem_w_outstanding_cnt_nxt  > 0)
    };
    wire [7:0] m1_active_b_nxt = {
        (m1_ddr_b_outstanding_cnt_nxt   > 0),
        (m1_npu_b_outstanding_cnt_nxt   > 0),
        (m1_plic_b_outstanding_cnt_nxt  > 0),
        (m1_clint_b_outstanding_cnt_nxt > 0),
        (m1_apb_b_outstanding_cnt_nxt   > 0),
        (m1_dm_b_outstanding_cnt_nxt    > 0),
        (m1_dmem_b_outstanding_cnt_nxt  > 0),
        (m1_imem_b_outstanding_cnt_nxt  > 0)
    };

    // 读写地址准入只允许当前未完成事务所属的目标继续接收请求。
    // m1_slave_sel_* 已在接收首个事务时锁存目标；用这个窄 one-hot token
    // 做匹配，避免把每个未完成计数器的比较器重新接回 AXI 地址 READY 路径。
    // 当前没有同类未完成事务时，任意有效目标都可以开始新的事务。
    wire [7:0] m1_active_write_target = m1_active_w | m1_active_b;
    wire [7:0] m1_ar_target = {
        is_m1_ddr_r, is_m1_npu_r, is_m1_plic_r, is_m1_clint_r, is_m1_apb_r,
        is_m1_dm_r, is_m1_dmem_r, is_m1_imem_r
    };
    wire [7:0] m1_aw_target = {
        is_m1_ddr_w, is_m1_npu_w, is_m1_plic_w, is_m1_clint_w, is_m1_apb_w,
        is_m1_dm_w, is_m1_dmem_w, is_m1_imem_w
    };
    wire m1_ar_target_allowed =
        !(|m1_active_r) ||
        (|(m1_slave_sel_r & m1_ar_target));

    // 写地址同时锁定尚未发送 W 数据和等待 B 响应的目标；m1_slave_sel_b
    // 覆盖整个 AW 到 B 生命周期，因此同一窄 token 可安全复用为写目标锁。
    wire m1_aw_target_allowed =
        !(|m1_active_write_target) ||
        (|(m1_slave_sel_b & m1_aw_target));

    // 读、写目标已由 m1_{ar,aw}_target_allowed 串行化。因而选择寄存器
    // 仅需在地址握手时捕获 one-hot 目标；未完成计数清零后保留的旧值会被
    // m1_has_active_* 门控，既不会被用于响应路由，也不会限制下一笔请求。
    // 这避免让六个计数器的加减/比较逻辑反向驱动选择器触发器的 CE 路径。
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m1_slave_sel_r <= 8'b00000001;
        end else if (|m1_ar_trans_target) begin
            m1_slave_sel_r <= m1_ar_trans_target;
        end
    end

    // B/W 均由同一个 AW 握手目标锁定；写地址在所有 W 与 B 完成前不得
    // 切换目标，因此该 token 可安全覆盖整个写事务生命周期。
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m1_slave_sel_b <= 8'b00000001;
        end else if (|m1_aw_trans_target) begin
            m1_slave_sel_b <= m1_aw_trans_target;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m1_slave_sel_w <= 8'b00000001;
        end else if (|m1_aw_trans_target) begin
            m1_slave_sel_w <= m1_aw_trans_target;
        end
    end

    // 以下触发器组保存各从端当前未完成事务数，供下一周期选择目标从端并限制新的读地址、写地址和响应接收
    gnrl_dfflr #(.DW(4)) m0_imem_r_cnt_dfflr  (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m0_imem_r_outstanding_cnt_nxt),  .qout(m0_imem_r_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_imem_r_cnt_dfflr  (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_imem_r_outstanding_cnt_nxt),  .qout(m1_imem_r_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_dmem_r_cnt_dfflr  (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_dmem_r_outstanding_cnt_nxt),  .qout(m1_dmem_r_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_dm_r_cnt_dfflr    (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_dm_r_outstanding_cnt_nxt),    .qout(m1_dm_r_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_apb_r_cnt_dfflr   (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_apb_r_outstanding_cnt_nxt),   .qout(m1_apb_r_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_clint_r_cnt_dfflr (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_clint_r_outstanding_cnt_nxt), .qout(m1_clint_r_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_plic_r_cnt_dfflr  (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_plic_r_outstanding_cnt_nxt),  .qout(m1_plic_r_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_npu_r_cnt_dfflr   (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_npu_r_outstanding_cnt_nxt),   .qout(m1_npu_r_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_ddr_r_cnt_dfflr   (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_ddr_r_outstanding_cnt_nxt),   .qout(m1_ddr_r_outstanding_cnt));

    gnrl_dfflr #(.DW(4)) m1_imem_w_cnt_dfflr  (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_imem_w_outstanding_cnt_nxt),  .qout(m1_imem_w_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_dmem_w_cnt_dfflr  (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_dmem_w_outstanding_cnt_nxt),  .qout(m1_dmem_w_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_dm_w_cnt_dfflr    (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_dm_w_outstanding_cnt_nxt),    .qout(m1_dm_w_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_apb_w_cnt_dfflr   (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_apb_w_outstanding_cnt_nxt),   .qout(m1_apb_w_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_clint_w_cnt_dfflr (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_clint_w_outstanding_cnt_nxt), .qout(m1_clint_w_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_plic_w_cnt_dfflr  (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_plic_w_outstanding_cnt_nxt),  .qout(m1_plic_w_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_npu_w_cnt_dfflr   (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_npu_w_outstanding_cnt_nxt),   .qout(m1_npu_w_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_ddr_w_cnt_dfflr   (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_ddr_w_outstanding_cnt_nxt),   .qout(m1_ddr_w_outstanding_cnt));

    gnrl_dfflr #(.DW(4)) m1_imem_b_cnt_dfflr  (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_imem_b_outstanding_cnt_nxt),  .qout(m1_imem_b_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_dmem_b_cnt_dfflr  (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_dmem_b_outstanding_cnt_nxt),  .qout(m1_dmem_b_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_dm_b_cnt_dfflr    (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_dm_b_outstanding_cnt_nxt),    .qout(m1_dm_b_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_apb_b_cnt_dfflr   (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_apb_b_outstanding_cnt_nxt),   .qout(m1_apb_b_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_clint_b_cnt_dfflr (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_clint_b_outstanding_cnt_nxt), .qout(m1_clint_b_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_plic_b_cnt_dfflr  (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_plic_b_outstanding_cnt_nxt),  .qout(m1_plic_b_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_npu_b_cnt_dfflr   (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_npu_b_outstanding_cnt_nxt),   .qout(m1_npu_b_outstanding_cnt));
    gnrl_dfflr #(.DW(4)) m1_ddr_b_cnt_dfflr   (.clk(clk), .rst_n(rst_n), .lden(1'b1), .dnxt(m1_ddr_b_outstanding_cnt_nxt),   .qout(m1_ddr_b_outstanding_cnt));

    // M2/M3 use one explicit ownership bit per reachable target.  Ownership
    // is acquired on an address handshake and released only by RLAST or B.
    reg m2_dmem_r_active_q;
    reg m2_dmem_w_active_q;
    reg m2_ddr_r_active_q;
    reg m2_ddr_w_active_q;
    wire m2_dmem_ar_grant;
    wire m2_dmem_aw_grant;
    wire m2_ddr_ar_grant;
    wire m2_ddr_aw_grant;
    wire m2_dmem_ar_trans;
    wire m2_dmem_aw_trans;
    wire m2_ddr_ar_trans;
    wire m2_ddr_aw_trans;
    wire m2_dmem_r_owned;
    wire m2_dmem_w_owned;
    wire m2_ddr_r_owned;
    wire m2_ddr_w_owned;
    wire m2_dmem_r_trans;
    wire m2_dmem_b_trans;
    wire m2_ddr_r_trans;
    wire m2_ddr_b_trans;
    reg m3_dmem_r_active_q;
    reg m3_dmem_w_active_q;
    reg m3_ddr_r_active_q;
    reg m3_ddr_w_active_q;
    wire m3_dmem_ar_grant;
    wire m3_dmem_aw_grant;
    wire m3_ddr_ar_grant;
    wire m3_ddr_aw_grant;
    wire m3_dmem_ar_trans;
    wire m3_dmem_aw_trans;
    wire m3_ddr_ar_trans;
    wire m3_ddr_aw_trans;
    wire m3_dmem_r_owned;
    wire m3_dmem_w_owned;
    wire m3_ddr_r_owned;
    wire m3_ddr_w_owned;
    wire m3_dmem_r_trans;
    wire m3_dmem_b_trans;
    wire m3_ddr_r_trans;
    wire m3_ddr_b_trans;

    // m0_rdata_* 组成深度四的 M0 读响应 FIFO，用于在 IFU stall 时保存 IMEM 返回数据
    // FIFO 仅在上游暂不能消费 IMEM 返回时保存数据，避免把 M1 响应选择条件
    // 直接扇入 M0 的 RREADY；深度四可覆盖短暂仲裁冲突且面积很小
    localparam int RDATA_FIFO_DEPTH = 4;
    localparam int RDATA_FIFO_ADDR_WIDTH = $clog2(RDATA_FIFO_DEPTH);
    localparam [RDATA_FIFO_ADDR_WIDTH:0] RDATA_FIFO_FULL_COUNT =
        (RDATA_FIFO_ADDR_WIDTH+1)'(RDATA_FIFO_DEPTH);
    localparam [RDATA_FIFO_ADDR_WIDTH-1:0] RDATA_FIFO_LAST_INDEX =
        RDATA_FIFO_ADDR_WIDTH'(RDATA_FIFO_DEPTH - 1);

    reg [C_AXI_DATA_WIDTH-1:0] m0_rdata_rdata [RDATA_FIFO_DEPTH-1:0];
    reg [1:0]                  m0_rdata_rresp [RDATA_FIFO_DEPTH-1:0];
    reg [C_AXI_ID_WIDTH-1:0]   m0_rdata_rid   [RDATA_FIFO_DEPTH-1:0];
    reg                         m0_rdata_rlast [RDATA_FIFO_DEPTH-1:0];
    reg [RDATA_FIFO_ADDR_WIDTH-1:0] m0_rdata_wr_ptr;
    reg [RDATA_FIFO_ADDR_WIDTH-1:0] m0_rdata_rd_ptr;
    reg [RDATA_FIFO_ADDR_WIDTH:0]   m0_rdata_count;

    wire m0_rdata_empty = (m0_rdata_count == 0);
    wire m0_rdata_full  = (m0_rdata_count == RDATA_FIFO_FULL_COUNT);
    wire m0_rdata_all_cached = ({1'b0, m0_rdata_count} == m0_imem_r_outstanding_cnt);

    wire m0_rdata_push = imem_xbar_axi_RVALID && m0_select_imem_r &&
                         ((!m0_fabric_axi_rready) || (m0_rdata_count > 0));
    wire m0_rdata_pop = !m0_rdata_empty && m0_fabric_axi_rready;

    integer fifo_i;
    // FIFO 同拍推入和取出时两个指针前移，保持连续取指返回吞吐
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m0_rdata_wr_ptr <= '0;
            m0_rdata_rd_ptr <= '0;
            m0_rdata_count  <= '0;
            for (fifo_i = 0; fifo_i < RDATA_FIFO_DEPTH; fifo_i = fifo_i + 1) begin
                m0_rdata_rdata[fifo_i] <= '0;
                m0_rdata_rresp[fifo_i] <= '0;
                m0_rdata_rid[fifo_i] <= '0;
                m0_rdata_rlast[fifo_i] <= 1'b0;
            end
        end else begin
            if (m0_rdata_push && m0_rdata_pop) begin
                m0_rdata_rdata[m0_rdata_wr_ptr] <= imem_xbar_axi_RDATA;
                m0_rdata_rresp[m0_rdata_wr_ptr] <= imem_xbar_axi_RRESP;
                m0_rdata_rid[m0_rdata_wr_ptr] <= imem_xbar_axi_RID;
                m0_rdata_rlast[m0_rdata_wr_ptr] <= imem_xbar_axi_RLAST;
                m0_rdata_wr_ptr <= (m0_rdata_wr_ptr == RDATA_FIFO_LAST_INDEX) ? '0 : m0_rdata_wr_ptr + 1'b1;
                m0_rdata_rd_ptr <= (m0_rdata_rd_ptr == RDATA_FIFO_LAST_INDEX) ? '0 : m0_rdata_rd_ptr + 1'b1;
            end else if (m0_rdata_push && !m0_rdata_full) begin
                m0_rdata_rdata[m0_rdata_wr_ptr] <= imem_xbar_axi_RDATA;
                m0_rdata_rresp[m0_rdata_wr_ptr] <= imem_xbar_axi_RRESP;
                m0_rdata_rid[m0_rdata_wr_ptr] <= imem_xbar_axi_RID;
                m0_rdata_rlast[m0_rdata_wr_ptr] <= imem_xbar_axi_RLAST;
                m0_rdata_wr_ptr <= (m0_rdata_wr_ptr == RDATA_FIFO_LAST_INDEX) ? '0 : m0_rdata_wr_ptr + 1'b1;
                m0_rdata_count <= m0_rdata_count + 1'b1;
            end else if (m0_rdata_pop) begin
                m0_rdata_rd_ptr <= (m0_rdata_rd_ptr == RDATA_FIFO_LAST_INDEX) ? '0 : m0_rdata_rd_ptr + 1'b1;
                m0_rdata_count <= m0_rdata_count - 1'b1;
            end
        end
    end

    // 此处对 M0 和 M1 的 IMEM 读地址进行仲裁；M1 优先以避免数据访问等待取指返回
    assign m0_has_imem_ar_req = m0_fabric_axi_arvalid && is_m0_imem_r;
    assign m1_has_imem_ar_req = m1_fabric_axi_arvalid && is_m1_imem_r;

    // M1 优先；M0 仅在 M1 没有同目标请求且没有 IMEM 未完成读时才能发起
    assign m0_imem_ar_grant = m0_has_imem_ar_req && !m1_has_imem_ar_req && !m1_has_active_imem_r;
    assign m1_imem_ar_grant = m1_has_imem_ar_req && m1_ar_target_allowed;

    // 本块根据 M1 当前读地址生成从端请求和授权
    // 地址不属于任何从端窗口时，不发起读事务
    assign m1_has_dmem_ar_req  = m1_fabric_axi_arvalid && is_m1_dmem_r;
    assign m1_has_dm_ar_req    = m1_fabric_axi_arvalid && is_m1_dm_r;
    assign m1_has_apb_ar_req   = m1_fabric_axi_arvalid && is_m1_apb_r;
    assign m1_has_clint_ar_req = m1_fabric_axi_arvalid && is_m1_clint_r;
    assign m1_has_plic_ar_req  = m1_fabric_axi_arvalid && is_m1_plic_r;
    assign m1_has_npu_ar_req   = m1_fabric_axi_arvalid && is_m1_npu_r;
    assign m1_has_ddr_ar_req   = m1_fabric_axi_arvalid && is_m1_ddr_r;

    // Fixed priority for shared targets is M1 (CPU), M2 (NPU), then M3
    // (general DMA).  An accepted request retains ownership until its final
    // response, so backpressure cannot mix response channels.
    assign m1_dmem_ar_grant  = m1_has_dmem_ar_req  && m1_ar_target_allowed &&
                               !m2_dmem_r_active_q && !m3_dmem_r_active_q;
    assign m1_dm_ar_grant    = m1_has_dm_ar_req    && m1_ar_target_allowed;
    assign m1_apb_ar_grant   = m1_has_apb_ar_req   && m1_ar_target_allowed;
    assign m1_clint_ar_grant = m1_has_clint_ar_req && m1_ar_target_allowed;
    assign m1_plic_ar_grant  = m1_has_plic_ar_req  && m1_ar_target_allowed;
    assign m1_npu_ar_grant   = m1_has_npu_ar_req   && m1_ar_target_allowed;
    assign m1_ddr_ar_grant   = m1_has_ddr_ar_req   && m1_ar_target_allowed &&
                               !m2_ddr_r_active_q && !m3_ddr_r_active_q;

    assign m2_dmem_ar_grant = is_m2_dmem_r && M2_AXI_ARVALID &&
                               !m2_dmem_r_active_q &&
                               !m3_dmem_r_active_q &&
                               !m1_has_active_dmem_r && !m1_has_dmem_ar_req;
    assign m2_dmem_ar_trans = m2_dmem_ar_grant && dmem_xbar_axi_ARREADY;
    assign m2_dmem_r_owned  = m2_dmem_r_active_q || m2_dmem_ar_trans;
    assign m2_ddr_ar_grant = is_m2_ddr_r && M2_AXI_ARVALID &&
                              !m2_ddr_r_active_q &&
                              !m3_ddr_r_active_q &&
                              !m1_has_active_ddr_r && !m1_has_ddr_ar_req;
    assign m2_ddr_ar_trans = m2_ddr_ar_grant && om4_xbar_axi_ARREADY;
    assign m2_ddr_r_owned  = m2_ddr_r_active_q || m2_ddr_ar_trans;

    assign m3_dmem_ar_grant = is_m3_dmem_r && M3_AXI_ARVALID &&
                               !m3_dmem_r_active_q && !m2_dmem_r_active_q &&
                               !(is_m2_dmem_r && M2_AXI_ARVALID) &&
                               !m1_has_active_dmem_r && !m1_has_dmem_ar_req;
    assign m3_dmem_ar_trans = m3_dmem_ar_grant && dmem_xbar_axi_ARREADY;
    assign m3_dmem_r_owned  = m3_dmem_r_active_q || m3_dmem_ar_trans;
    assign m3_ddr_ar_grant = is_m3_ddr_r && M3_AXI_ARVALID &&
                              !m3_ddr_r_active_q && !m2_ddr_r_active_q &&
                              !(is_m2_ddr_r && M2_AXI_ARVALID) &&
                              !m1_has_active_ddr_r && !m1_has_ddr_ar_req;
    assign m3_ddr_ar_trans = m3_ddr_ar_grant && om4_xbar_axi_ARREADY;
    assign m3_ddr_r_owned  = m3_ddr_r_active_q || m3_ddr_ar_trans;

    // 本块从选中的从端取回 RDATA、RRESP 和 RVALID，只向该从端发送 RREADY
    // 全部 M0 指令响应已保存在本地 FIFO 时，外部 IMEM R 通道不再接收 M0 响应
    // 因此 M0 RREADY 不会与 IFU PC 的组合逻辑形成新的长路径
    wire m0_imem_response_eligible =
        m0_has_active_imem_r && !m0_rdata_all_cached;
    assign m0_select_imem_r = m0_imem_response_eligible;
    assign m1_select_imem_r = m1_slave_sel_r[0] && m1_has_active_imem_r && m0_rdata_all_cached;
    assign m1_select_dmem_r = m1_slave_sel_r[1] && m1_has_active_dmem_r;
    assign m1_select_dm_r   = m1_slave_sel_r[2] && m1_has_active_dm_r;
    assign m1_select_apb_r  = m1_slave_sel_r[3] && m1_has_active_apb_r;
    assign m1_select_clint_r= m1_slave_sel_r[4] && m1_has_active_clint_r;
    assign m1_select_plic_r = m1_slave_sel_r[5] && m1_has_active_plic_r;
    assign m1_select_npu_r  = m1_slave_sel_r[6] && m1_has_active_npu_r;
    assign m1_select_ddr_r  = m1_slave_sel_r[7] && m1_has_active_ddr_r;

    assign m0_imem_rready = ((m0_select_imem_r && m0_fabric_axi_rready) || m0_rdata_push) &&
                            !(m0_rdata_full && !m0_fabric_axi_rready);
    assign m1_imem_rready = m1_select_imem_r && m1_fabric_axi_rready;
    assign m1_dmem_rready = m1_select_dmem_r && m1_fabric_axi_rready;
    assign m1_dm_rready   = m1_select_dm_r   && m1_fabric_axi_rready;
    assign m1_apb_rready  = m1_select_apb_r  && m1_fabric_axi_rready;
    assign m1_clint_rready= m1_select_clint_r&& m1_fabric_axi_rready;
    assign m1_plic_rready = m1_select_plic_r && m1_fabric_axi_rready;
    assign m1_npu_rready  = m1_select_npu_r  && m1_fabric_axi_rready;
    assign m1_ddr_rready  = m1_select_ddr_r  && m1_fabric_axi_rready;

    // 此处根据 M1 当前写地址产生各从端 AW 授权，并保留写数据与写响应所需的目标选择
    assign m1_has_imem_aw_req  = m1_fabric_axi_awvalid && is_m1_imem_w;
    assign m1_has_dmem_aw_req  = m1_fabric_axi_awvalid && is_m1_dmem_w;
    assign m1_has_dm_aw_req    = m1_fabric_axi_awvalid && is_m1_dm_w;
    assign m1_has_apb_aw_req   = m1_fabric_axi_awvalid && is_m1_apb_w;
    assign m1_has_clint_aw_req = m1_fabric_axi_awvalid && is_m1_clint_w;
    assign m1_has_plic_aw_req  = m1_fabric_axi_awvalid && is_m1_plic_w;
    assign m1_has_npu_aw_req   = m1_fabric_axi_awvalid && is_m1_npu_w;
    assign m1_has_ddr_aw_req   = m1_fabric_axi_awvalid && is_m1_ddr_w;

    assign m1_imem_aw_grant  = m1_has_imem_aw_req  && m1_aw_target_allowed;
    assign m1_dmem_aw_grant  = m1_has_dmem_aw_req  && m1_aw_target_allowed &&
                               !m2_dmem_w_active_q && !m3_dmem_w_active_q;
    assign m1_dm_aw_grant    = m1_has_dm_aw_req    && m1_aw_target_allowed;
    assign m1_apb_aw_grant   = m1_has_apb_aw_req   && m1_aw_target_allowed;
    assign m1_clint_aw_grant = m1_has_clint_aw_req && m1_aw_target_allowed;
    assign m1_plic_aw_grant  = m1_has_plic_aw_req  && m1_aw_target_allowed;
    assign m1_npu_aw_grant   = m1_has_npu_aw_req   && m1_aw_target_allowed;
    assign m1_ddr_aw_grant   = m1_has_ddr_aw_req   && m1_aw_target_allowed &&
                               !m2_ddr_w_active_q && !m3_ddr_w_active_q;

    assign m2_dmem_aw_grant = is_m2_dmem_w && M2_AXI_AWVALID &&
                               !m2_dmem_w_active_q &&
                               !m3_dmem_w_active_q &&
                               !m1_has_active_dmem_w && !m1_has_active_dmem_b &&
                               !m1_has_dmem_aw_req;
    assign m2_dmem_aw_trans = m2_dmem_aw_grant && dmem_xbar_axi_AWREADY;
    assign m2_dmem_w_owned  = m2_dmem_w_active_q;
    assign m2_ddr_aw_grant = is_m2_ddr_w && M2_AXI_AWVALID &&
                              !m2_ddr_w_active_q &&
                              !m3_ddr_w_active_q &&
                              !m1_has_active_ddr_w && !m1_has_active_ddr_b &&
                              !m1_has_ddr_aw_req;
    assign m2_ddr_aw_trans = m2_ddr_aw_grant && om4_xbar_axi_AWREADY;
    assign m2_ddr_w_owned  = m2_ddr_w_active_q;

    assign m3_dmem_aw_grant = is_m3_dmem_w && M3_AXI_AWVALID &&
                               !m3_dmem_w_active_q && !m2_dmem_w_active_q &&
                               !(is_m2_dmem_w && M2_AXI_AWVALID) &&
                               !m1_has_active_dmem_w && !m1_has_active_dmem_b &&
                               !m1_has_dmem_aw_req;
    assign m3_dmem_aw_trans = m3_dmem_aw_grant && dmem_xbar_axi_AWREADY;
    assign m3_dmem_w_owned  = m3_dmem_w_active_q;
    assign m3_ddr_aw_grant = is_m3_ddr_w && M3_AXI_AWVALID &&
                              !m3_ddr_w_active_q && !m2_ddr_w_active_q &&
                              !(is_m2_ddr_w && M2_AXI_AWVALID) &&
                              !m1_has_active_ddr_w && !m1_has_active_ddr_b &&
                              !m1_has_ddr_aw_req;
    assign m3_ddr_aw_trans = m3_ddr_aw_grant && om4_xbar_axi_AWREADY;
    assign m3_ddr_w_owned  = m3_ddr_w_active_q;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m2_dmem_r_active_q <= 1'b0;
            m2_dmem_w_active_q <= 1'b0;
            m2_ddr_r_active_q <= 1'b0;
            m2_ddr_w_active_q <= 1'b0;
            m3_dmem_r_active_q <= 1'b0;
            m3_dmem_w_active_q <= 1'b0;
            m3_ddr_r_active_q <= 1'b0;
            m3_ddr_w_active_q <= 1'b0;
        end else begin
            if (m2_dmem_ar_trans)
                m2_dmem_r_active_q <= 1'b1;
            else if (m2_dmem_r_trans)
                m2_dmem_r_active_q <= 1'b0;

            if (m2_dmem_aw_trans)
                m2_dmem_w_active_q <= 1'b1;
            else if (m2_dmem_b_trans)
                m2_dmem_w_active_q <= 1'b0;

            if (m2_ddr_ar_trans)
                m2_ddr_r_active_q <= 1'b1;
            else if (m2_ddr_r_trans)
                m2_ddr_r_active_q <= 1'b0;

            if (m2_ddr_aw_trans)
                m2_ddr_w_active_q <= 1'b1;
            else if (m2_ddr_b_trans)
                m2_ddr_w_active_q <= 1'b0;

            if (m3_dmem_ar_trans)
                m3_dmem_r_active_q <= 1'b1;
            else if (m3_dmem_r_trans)
                m3_dmem_r_active_q <= 1'b0;

            if (m3_dmem_aw_trans)
                m3_dmem_w_active_q <= 1'b1;
            else if (m3_dmem_b_trans)
                m3_dmem_w_active_q <= 1'b0;

            if (m3_ddr_ar_trans)
                m3_ddr_r_active_q <= 1'b1;
            else if (m3_ddr_r_trans)
                m3_ddr_r_active_q <= 1'b0;

            if (m3_ddr_aw_trans)
                m3_ddr_w_active_q <= 1'b1;
            else if (m3_ddr_b_trans)
                m3_ddr_w_active_q <= 1'b0;
        end
    end

    // m1_select_*_w 使用实际 AW 握手事件而非单纯授权，防止 AW 尚未被从端接收而 W 先到达时错误减少计数
    assign m1_select_imem_w  = (m1_slave_sel_w[0] && m1_has_active_imem_w)  || ((~|m1_active_w) && m1_imem_aw_trans);
    assign m1_select_dmem_w  = (m1_slave_sel_w[1] && m1_has_active_dmem_w)  || ((~|m1_active_w) && m1_dmem_aw_trans);
    assign m1_select_dm_w    = (m1_slave_sel_w[2] && m1_has_active_dm_w)    || ((~|m1_active_w) && m1_dm_aw_trans);
    assign m1_select_apb_w   = (m1_slave_sel_w[3] && m1_has_active_apb_w)   || ((~|m1_active_w) && m1_apb_aw_trans);
    assign m1_select_clint_w = (m1_slave_sel_w[4] && m1_has_active_clint_w) || ((~|m1_active_w) && m1_clint_aw_trans);
    assign m1_select_plic_w  = (m1_slave_sel_w[5] && m1_has_active_plic_w)  || ((~|m1_active_w) && m1_plic_aw_trans);
    assign m1_select_npu_w   = (m1_slave_sel_w[6] && m1_has_active_npu_w)   || ((~|m1_active_w) && m1_npu_aw_trans);
    assign m1_select_ddr_w   = (m1_slave_sel_w[7] && m1_has_active_ddr_w)   || ((~|m1_active_w) && m1_ddr_aw_trans);

    assign m1_select_imem_b  = m1_slave_sel_b[0] && m1_has_active_imem_b;
    assign m1_select_dmem_b  = m1_slave_sel_b[1] && m1_has_active_dmem_b;
    assign m1_select_dm_b    = m1_slave_sel_b[2] && m1_has_active_dm_b;
    assign m1_select_apb_b   = m1_slave_sel_b[3] && m1_has_active_apb_b;
    assign m1_select_clint_b = m1_slave_sel_b[4] && m1_has_active_clint_b;
    assign m1_select_plic_b  = m1_slave_sel_b[5] && m1_has_active_plic_b;
    assign m1_select_npu_b   = m1_slave_sel_b[6] && m1_has_active_npu_b;
    assign m1_select_ddr_b   = m1_slave_sel_b[7] && m1_has_active_ddr_b;

    // 以下赋值将内部选择结果连接到各 AXI4-Full 从端端口，所有从端均使用系统时钟和复位
    assign OM0_AXI_ACLK    = clk;
    assign OM0_AXI_ARESETN = rst_n;
    assign OM1_AXI_ACLK    = clk;
    assign OM1_AXI_ARESETN = rst_n;
    assign OM2_AXI_ACLK    = clk;
    assign OM2_AXI_ARESETN = rst_n;
    assign OM3_AXI_ACLK    = clk;
    assign OM3_AXI_ARESETN = rst_n;

    // 读地址通道将获准的 M0 或 M1 请求送到目标从端，并仅向发起端返回对应 ARREADY
    assign imem_xbar_axi_ARADDR  = m1_imem_ar_grant ? m1_fabric_axi_araddr : (m0_imem_ar_grant ? m0_fabric_axi_araddr : '0);
    assign imem_xbar_axi_ARID    = m1_imem_ar_grant ? m1_fabric_axi_arid    : (m0_imem_ar_grant ? m0_fabric_axi_arid    : '0);
    assign imem_xbar_axi_ARLEN   = m1_imem_ar_grant ? m1_fabric_axi_arlen   : (m0_imem_ar_grant ? m0_fabric_axi_arlen   : '0);
    assign imem_xbar_axi_ARSIZE  = m1_imem_ar_grant ? m1_fabric_axi_arsize  : (m0_imem_ar_grant ? m0_fabric_axi_arsize  : '0);
    assign imem_xbar_axi_ARBURST = m1_imem_ar_grant ? m1_fabric_axi_arburst : (m0_imem_ar_grant ? m0_fabric_axi_arburst : '0);
    assign imem_xbar_axi_ARLOCK  = m1_imem_ar_grant ? m1_fabric_axi_arlock  : (m0_imem_ar_grant ? m0_fabric_axi_arlock  : 1'b0);
    assign imem_xbar_axi_ARCACHE = m1_imem_ar_grant ? m1_fabric_axi_arcache : (m0_imem_ar_grant ? m0_fabric_axi_arcache : '0);
    assign imem_xbar_axi_ARPROT  = m1_imem_ar_grant ? m1_fabric_axi_arprot : (m0_imem_ar_grant ? m0_fabric_axi_arprot : '0);
    assign imem_xbar_axi_ARQOS   = m1_imem_ar_grant ? m1_fabric_axi_arqos   : (m0_imem_ar_grant ? m0_fabric_axi_arqos   : '0);
    assign imem_xbar_axi_ARVALID = m1_imem_ar_grant ? m1_fabric_axi_arvalid : (m0_imem_ar_grant ? m0_fabric_axi_arvalid : 1'b0);

    assign dmem_xbar_axi_ARADDR  = m2_dmem_ar_grant ? M2_AXI_ARADDR  :
                                    m3_dmem_ar_grant ? M3_AXI_ARADDR  : m1_fabric_axi_araddr;
    assign dmem_xbar_axi_ARID    = m2_dmem_ar_grant ? M2_AXI_ARID    :
                                    m3_dmem_ar_grant ? M3_AXI_ARID    : m1_fabric_axi_arid;
    assign dmem_xbar_axi_ARLEN   = m2_dmem_ar_grant ? M2_AXI_ARLEN   :
                                    m3_dmem_ar_grant ? M3_AXI_ARLEN   : m1_fabric_axi_arlen;
    assign dmem_xbar_axi_ARSIZE  = m2_dmem_ar_grant ? M2_AXI_ARSIZE  :
                                    m3_dmem_ar_grant ? M3_AXI_ARSIZE  : m1_fabric_axi_arsize;
    assign dmem_xbar_axi_ARBURST = m2_dmem_ar_grant ? M2_AXI_ARBURST :
                                    m3_dmem_ar_grant ? M3_AXI_ARBURST : m1_fabric_axi_arburst;
    assign dmem_xbar_axi_ARLOCK  = m2_dmem_ar_grant ? M2_AXI_ARLOCK  :
                                    m3_dmem_ar_grant ? M3_AXI_ARLOCK  : m1_fabric_axi_arlock;
    assign dmem_xbar_axi_ARCACHE = m2_dmem_ar_grant ? M2_AXI_ARCACHE :
                                    m3_dmem_ar_grant ? M3_AXI_ARCACHE : m1_fabric_axi_arcache;
    assign dmem_xbar_axi_ARPROT  = m2_dmem_ar_grant ? M2_AXI_ARPROT  :
                                    m3_dmem_ar_grant ? M3_AXI_ARPROT  : m1_fabric_axi_arprot;
    assign dmem_xbar_axi_ARQOS   = m2_dmem_ar_grant ? M2_AXI_ARQOS   :
                                    m3_dmem_ar_grant ? M3_AXI_ARQOS   : m1_fabric_axi_arqos;
    assign dmem_xbar_axi_ARVALID = m1_dmem_ar_grant || m2_dmem_ar_grant || m3_dmem_ar_grant;

    assign dm_xbar_axi_ARADDR    = m1_fabric_axi_araddr;
    assign dm_xbar_axi_ARID      = m1_fabric_axi_arid;
    assign dm_xbar_axi_ARLEN     = m1_fabric_axi_arlen;
    assign dm_xbar_axi_ARSIZE    = m1_fabric_axi_arsize;
    assign dm_xbar_axi_ARBURST   = m1_fabric_axi_arburst;
    assign dm_xbar_axi_ARLOCK    = m1_fabric_axi_arlock;
    assign dm_xbar_axi_ARCACHE   = m1_fabric_axi_arcache;
    assign dm_xbar_axi_ARPROT    = m1_fabric_axi_arprot;
    assign dm_xbar_axi_ARQOS     = m1_fabric_axi_arqos;
    assign dm_xbar_axi_ARVALID   = m1_dm_ar_grant;

    assign om0_xbar_axi_ARADDR   = m1_fabric_axi_araddr;
    assign om0_xbar_axi_ARID     = m1_fabric_axi_arid;
    assign om0_xbar_axi_ARLEN    = m1_fabric_axi_arlen;
    assign om0_xbar_axi_ARSIZE   = m1_fabric_axi_arsize;
    assign om0_xbar_axi_ARBURST  = m1_fabric_axi_arburst;
    assign om0_xbar_axi_ARLOCK   = m1_fabric_axi_arlock;
    assign om0_xbar_axi_ARCACHE  = m1_fabric_axi_arcache;
    assign om0_xbar_axi_ARPROT   = m1_fabric_axi_arprot;
    assign om0_xbar_axi_ARQOS    = m1_fabric_axi_arqos;
    assign om0_xbar_axi_ARVALID  = m1_apb_ar_grant;

    assign om1_xbar_axi_ARADDR   = m1_fabric_axi_araddr;
    assign om1_xbar_axi_ARID     = m1_fabric_axi_arid;
    assign om1_xbar_axi_ARLEN    = m1_fabric_axi_arlen;
    assign om1_xbar_axi_ARSIZE   = m1_fabric_axi_arsize;
    assign om1_xbar_axi_ARBURST  = m1_fabric_axi_arburst;
    assign om1_xbar_axi_ARLOCK   = m1_fabric_axi_arlock;
    assign om1_xbar_axi_ARCACHE  = m1_fabric_axi_arcache;
    assign om1_xbar_axi_ARPROT   = m1_fabric_axi_arprot;
    assign om1_xbar_axi_ARQOS    = m1_fabric_axi_arqos;
    assign om1_xbar_axi_ARVALID  = m1_clint_ar_grant;

    assign om2_xbar_axi_ARADDR   = m1_fabric_axi_araddr;
    assign om2_xbar_axi_ARID     = m1_fabric_axi_arid;
    assign om2_xbar_axi_ARLEN    = m1_fabric_axi_arlen;
    assign om2_xbar_axi_ARSIZE   = m1_fabric_axi_arsize;
    assign om2_xbar_axi_ARBURST  = m1_fabric_axi_arburst;
    assign om2_xbar_axi_ARLOCK   = m1_fabric_axi_arlock;
    assign om2_xbar_axi_ARCACHE  = m1_fabric_axi_arcache;
    assign om2_xbar_axi_ARPROT   = m1_fabric_axi_arprot;
    assign om2_xbar_axi_ARQOS    = m1_fabric_axi_arqos;
    assign om2_xbar_axi_ARVALID  = m1_plic_ar_grant;

    assign om3_xbar_axi_ARADDR   = m1_fabric_axi_araddr;
    assign om3_xbar_axi_ARID     = m1_fabric_axi_arid;
    assign om3_xbar_axi_ARLEN    = m1_fabric_axi_arlen;
    assign om3_xbar_axi_ARSIZE   = m1_fabric_axi_arsize;
    assign om3_xbar_axi_ARBURST  = m1_fabric_axi_arburst;
    assign om3_xbar_axi_ARLOCK   = m1_fabric_axi_arlock;
    assign om3_xbar_axi_ARCACHE  = m1_fabric_axi_arcache;
    assign om3_xbar_axi_ARPROT   = m1_fabric_axi_arprot;
    assign om3_xbar_axi_ARQOS    = m1_fabric_axi_arqos;
    assign om3_xbar_axi_ARVALID  = m1_npu_ar_grant;

    assign om4_xbar_axi_ARADDR   = m2_ddr_ar_grant ? M2_AXI_ARADDR  :
                                    m3_ddr_ar_grant ? M3_AXI_ARADDR  : m1_fabric_axi_araddr;
    assign om4_xbar_axi_ARID     = m2_ddr_ar_grant ? M2_AXI_ARID    :
                                    m3_ddr_ar_grant ? M3_AXI_ARID    : m1_fabric_axi_arid;
    assign om4_xbar_axi_ARLEN    = m2_ddr_ar_grant ? M2_AXI_ARLEN   :
                                    m3_ddr_ar_grant ? M3_AXI_ARLEN   : m1_fabric_axi_arlen;
    assign om4_xbar_axi_ARSIZE   = m2_ddr_ar_grant ? M2_AXI_ARSIZE  :
                                    m3_ddr_ar_grant ? M3_AXI_ARSIZE  : m1_fabric_axi_arsize;
    assign om4_xbar_axi_ARBURST  = m2_ddr_ar_grant ? M2_AXI_ARBURST :
                                    m3_ddr_ar_grant ? M3_AXI_ARBURST : m1_fabric_axi_arburst;
    assign om4_xbar_axi_ARLOCK   = m2_ddr_ar_grant ? M2_AXI_ARLOCK  :
                                    m3_ddr_ar_grant ? M3_AXI_ARLOCK  : m1_fabric_axi_arlock;
    assign om4_xbar_axi_ARCACHE  = m2_ddr_ar_grant ? M2_AXI_ARCACHE :
                                    m3_ddr_ar_grant ? M3_AXI_ARCACHE : m1_fabric_axi_arcache;
    assign om4_xbar_axi_ARPROT   = m2_ddr_ar_grant ? M2_AXI_ARPROT  :
                                    m3_ddr_ar_grant ? M3_AXI_ARPROT  : m1_fabric_axi_arprot;
    assign om4_xbar_axi_ARQOS    = m2_ddr_ar_grant ? M2_AXI_ARQOS   :
                                    m3_ddr_ar_grant ? M3_AXI_ARQOS   : m1_fabric_axi_arqos;
    assign om4_xbar_axi_ARVALID  = m1_ddr_ar_grant || m2_ddr_ar_grant || m3_ddr_ar_grant;

    assign m0_fabric_axi_arready = is_m0_imem_r ? (imem_xbar_axi_ARREADY && m0_imem_ar_grant) : 1'b0;
    assign m1_fabric_axi_arready = (m1_imem_ar_grant  && imem_xbar_axi_ARREADY) ||
                            (m1_dmem_ar_grant  && dmem_xbar_axi_ARREADY) ||
                            (m1_dm_ar_grant    && dm_xbar_axi_ARREADY)   ||
                            (m1_apb_ar_grant   && om0_xbar_axi_ARREADY)  ||
                            (m1_clint_ar_grant && om1_xbar_axi_ARREADY)  ||
                            (m1_plic_ar_grant  && om2_xbar_axi_ARREADY)  ||
                            (m1_npu_ar_grant   && om3_xbar_axi_ARREADY)  ||
                            (m1_ddr_ar_grant   && om4_xbar_axi_ARREADY);
    assign M2_AXI_ARREADY =
        (m2_dmem_ar_grant && dmem_xbar_axi_ARREADY) ||
        (m2_ddr_ar_grant && om4_xbar_axi_ARREADY);
    assign M3_AXI_ARREADY =
        (m3_dmem_ar_grant && dmem_xbar_axi_ARREADY) ||
        (m3_ddr_ar_grant && om4_xbar_axi_ARREADY);

    // 读响应通道从当前选中的从端返回数据，M0 优先读取本地 FIFO。没有
    // slave 边界时保留 IMEM 的本地读数据旁路；启用边界后必须读取封包后的
    // xbar 链路，避免 FIFO 已捕获的 RVALID 与旁路数据失配。
    assign m0_fabric_axi_rdata  = !m0_rdata_empty ?
                              m0_rdata_rdata[m0_rdata_rd_ptr] :
                           (AXI_PINGPONG_SLAVE_STAGES == 0) ?
                              (IMEM_AXI_RDATA_FIFO_NONEMPTY ?
                                  IMEM_AXI_RDATA_FIFO_HEAD : IMEM_AXI_RDATA_RAW) :
                              imem_xbar_axi_RDATA;
    assign m0_fabric_axi_rresp  = !m0_rdata_empty ? m0_rdata_rresp[m0_rdata_rd_ptr] : imem_xbar_axi_RRESP;
    assign m0_fabric_axi_rvalid = !m0_rdata_empty || (imem_xbar_axi_RVALID && m0_select_imem_r);

    assign imem_xbar_axi_RREADY = m0_imem_rready || m1_imem_rready;
    assign dmem_xbar_axi_RREADY = m1_dmem_rready ||
                                  (m2_dmem_r_owned && M2_AXI_RREADY) ||
                                  (m3_dmem_r_owned && M3_AXI_RREADY);
    assign dm_xbar_axi_RREADY   = m1_dm_rready;
    assign om0_xbar_axi_RREADY  = m1_apb_rready;
    assign om1_xbar_axi_RREADY  = m1_clint_rready;
    assign om2_xbar_axi_RREADY  = m1_plic_rready;
    assign om3_xbar_axi_RREADY  = m1_npu_rready;
    assign om4_xbar_axi_RREADY  = m1_ddr_rready ||
                                  (m2_ddr_r_owned && M2_AXI_RREADY) ||
                                  (m3_ddr_r_owned && M3_AXI_RREADY);

    assign M2_AXI_RID    = m2_dmem_r_owned ? dmem_xbar_axi_RID :
                           m2_ddr_r_owned  ? om4_xbar_axi_RID  : '0;
    assign M2_AXI_RDATA  = m2_dmem_r_owned ? dmem_xbar_axi_RDATA :
                           m2_ddr_r_owned  ? om4_xbar_axi_RDATA  : '0;
    assign M2_AXI_RRESP  = m2_dmem_r_owned ? dmem_xbar_axi_RRESP :
                           m2_ddr_r_owned  ? om4_xbar_axi_RRESP  : 2'b00;
    assign M2_AXI_RLAST  = m2_dmem_r_owned ? dmem_xbar_axi_RLAST :
                           m2_ddr_r_owned  ? om4_xbar_axi_RLAST  : 1'b0;
    assign M2_AXI_RVALID = (m2_dmem_r_owned && dmem_xbar_axi_RVALID) ||
                           (m2_ddr_r_owned && om4_xbar_axi_RVALID);
    assign m2_dmem_r_trans = m2_dmem_r_owned && M2_AXI_RVALID &&
                             M2_AXI_RREADY && M2_AXI_RLAST;
    assign m2_ddr_r_trans = m2_ddr_r_owned && M2_AXI_RVALID &&
                            M2_AXI_RREADY && M2_AXI_RLAST;

    assign M3_AXI_RID    = m3_dmem_r_owned ? dmem_xbar_axi_RID :
                           m3_ddr_r_owned  ? om4_xbar_axi_RID  : '0;
    assign M3_AXI_RDATA  = m3_dmem_r_owned ? dmem_xbar_axi_RDATA :
                           m3_ddr_r_owned  ? om4_xbar_axi_RDATA  : '0;
    assign M3_AXI_RRESP  = m3_dmem_r_owned ? dmem_xbar_axi_RRESP :
                           m3_ddr_r_owned  ? om4_xbar_axi_RRESP  : 2'b00;
    assign M3_AXI_RLAST  = m3_dmem_r_owned ? dmem_xbar_axi_RLAST :
                           m3_ddr_r_owned  ? om4_xbar_axi_RLAST  : 1'b0;
    assign M3_AXI_RVALID = (m3_dmem_r_owned && dmem_xbar_axi_RVALID) ||
                           (m3_ddr_r_owned && om4_xbar_axi_RVALID);
    assign m3_dmem_r_trans = m3_dmem_r_owned && M3_AXI_RVALID &&
                             M3_AXI_RREADY && M3_AXI_RLAST;
    assign m3_ddr_r_trans = m3_ddr_r_owned && M3_AXI_RVALID &&
                            M3_AXI_RREADY && M3_AXI_RLAST;

    assign m1_fabric_axi_rdata = m1_select_dmem_r  ? dmem_xbar_axi_RDATA :
                          m1_select_imem_r  ? imem_xbar_axi_RDATA :
                          m1_select_dm_r    ? dm_xbar_axi_RDATA :
                          m1_select_apb_r   ? om0_xbar_axi_RDATA :
                          m1_select_clint_r ? om1_xbar_axi_RDATA :
                          m1_select_plic_r  ? om2_xbar_axi_RDATA :
                          m1_select_npu_r   ? om3_xbar_axi_RDATA :
                          m1_select_ddr_r   ? om4_xbar_axi_RDATA : '0;

    assign m1_fabric_axi_rresp = m1_select_dmem_r  ? dmem_xbar_axi_RRESP :
                          m1_select_imem_r  ? imem_xbar_axi_RRESP :
                          m1_select_dm_r    ? dm_xbar_axi_RRESP :
                          m1_select_apb_r   ? om0_xbar_axi_RRESP :
                          m1_select_clint_r ? om1_xbar_axi_RRESP :
                          m1_select_plic_r  ? om2_xbar_axi_RRESP :
                          m1_select_npu_r   ? om3_xbar_axi_RRESP :
                          m1_select_ddr_r   ? om4_xbar_axi_RRESP : 2'b00;

    assign m1_fabric_axi_rvalid = m1_select_dmem_r  ? dmem_xbar_axi_RVALID :
                           m1_select_imem_r  ? imem_xbar_axi_RVALID :
                           m1_select_dm_r    ? dm_xbar_axi_RVALID :
                           m1_select_apb_r   ? om0_xbar_axi_RVALID :
                           m1_select_clint_r ? om1_xbar_axi_RVALID :
                           m1_select_plic_r  ? om2_xbar_axi_RVALID :
                           m1_select_npu_r   ? om3_xbar_axi_RVALID :
                           m1_select_ddr_r   ? om4_xbar_axi_RVALID : 1'b0;

    // 写地址通道把 M1 的 AW 字段广播到从端，仅由目标从端的 AWVALID 接收请求
    assign imem_xbar_axi_AWADDR  = m1_fabric_axi_awaddr;
    assign imem_xbar_axi_AWID    = m1_fabric_axi_awid;
    assign imem_xbar_axi_AWLEN   = m1_fabric_axi_awlen;
    assign imem_xbar_axi_AWSIZE  = m1_fabric_axi_awsize;
    assign imem_xbar_axi_AWBURST = m1_fabric_axi_awburst;
    assign imem_xbar_axi_AWLOCK  = m1_fabric_axi_awlock;
    assign imem_xbar_axi_AWCACHE = m1_fabric_axi_awcache;
    assign imem_xbar_axi_AWPROT  = m1_fabric_axi_awprot;
    assign imem_xbar_axi_AWQOS   = m1_fabric_axi_awqos;
    assign imem_xbar_axi_AWVALID = m1_imem_aw_grant;

    assign dmem_xbar_axi_AWADDR  = m2_dmem_aw_grant ? M2_AXI_AWADDR  :
                                    m3_dmem_aw_grant ? M3_AXI_AWADDR  : m1_fabric_axi_awaddr;
    assign dmem_xbar_axi_AWID    = m2_dmem_aw_grant ? M2_AXI_AWID    :
                                    m3_dmem_aw_grant ? M3_AXI_AWID    : m1_fabric_axi_awid;
    assign dmem_xbar_axi_AWLEN   = m2_dmem_aw_grant ? M2_AXI_AWLEN   :
                                    m3_dmem_aw_grant ? M3_AXI_AWLEN   : m1_fabric_axi_awlen;
    assign dmem_xbar_axi_AWSIZE  = m2_dmem_aw_grant ? M2_AXI_AWSIZE  :
                                    m3_dmem_aw_grant ? M3_AXI_AWSIZE  : m1_fabric_axi_awsize;
    assign dmem_xbar_axi_AWBURST = m2_dmem_aw_grant ? M2_AXI_AWBURST :
                                    m3_dmem_aw_grant ? M3_AXI_AWBURST : m1_fabric_axi_awburst;
    assign dmem_xbar_axi_AWLOCK  = m2_dmem_aw_grant ? M2_AXI_AWLOCK  :
                                    m3_dmem_aw_grant ? M3_AXI_AWLOCK  : m1_fabric_axi_awlock;
    assign dmem_xbar_axi_AWCACHE = m2_dmem_aw_grant ? M2_AXI_AWCACHE :
                                    m3_dmem_aw_grant ? M3_AXI_AWCACHE : m1_fabric_axi_awcache;
    assign dmem_xbar_axi_AWPROT  = m2_dmem_aw_grant ? M2_AXI_AWPROT  :
                                    m3_dmem_aw_grant ? M3_AXI_AWPROT  : m1_fabric_axi_awprot;
    assign dmem_xbar_axi_AWQOS   = m2_dmem_aw_grant ? M2_AXI_AWQOS   :
                                    m3_dmem_aw_grant ? M3_AXI_AWQOS   : m1_fabric_axi_awqos;
    assign dmem_xbar_axi_AWVALID = m1_dmem_aw_grant || m2_dmem_aw_grant || m3_dmem_aw_grant;

    assign dm_xbar_axi_AWADDR    = m1_fabric_axi_awaddr;
    assign dm_xbar_axi_AWID      = m1_fabric_axi_awid;
    assign dm_xbar_axi_AWLEN     = m1_fabric_axi_awlen;
    assign dm_xbar_axi_AWSIZE    = m1_fabric_axi_awsize;
    assign dm_xbar_axi_AWBURST   = m1_fabric_axi_awburst;
    assign dm_xbar_axi_AWLOCK    = m1_fabric_axi_awlock;
    assign dm_xbar_axi_AWCACHE   = m1_fabric_axi_awcache;
    assign dm_xbar_axi_AWPROT    = m1_fabric_axi_awprot;
    assign dm_xbar_axi_AWQOS     = m1_fabric_axi_awqos;
    assign dm_xbar_axi_AWVALID   = m1_dm_aw_grant;

    assign om0_xbar_axi_AWADDR   = m1_fabric_axi_awaddr;
    assign om0_xbar_axi_AWID     = m1_fabric_axi_awid;
    assign om0_xbar_axi_AWLEN    = m1_fabric_axi_awlen;
    assign om0_xbar_axi_AWSIZE   = m1_fabric_axi_awsize;
    assign om0_xbar_axi_AWBURST  = m1_fabric_axi_awburst;
    assign om0_xbar_axi_AWLOCK   = m1_fabric_axi_awlock;
    assign om0_xbar_axi_AWCACHE  = m1_fabric_axi_awcache;
    assign om0_xbar_axi_AWPROT   = m1_fabric_axi_awprot;
    assign om0_xbar_axi_AWQOS    = m1_fabric_axi_awqos;
    assign om0_xbar_axi_AWVALID  = m1_apb_aw_grant;

    assign om1_xbar_axi_AWADDR   = m1_fabric_axi_awaddr;
    assign om1_xbar_axi_AWID     = m1_fabric_axi_awid;
    assign om1_xbar_axi_AWLEN    = m1_fabric_axi_awlen;
    assign om1_xbar_axi_AWSIZE   = m1_fabric_axi_awsize;
    assign om1_xbar_axi_AWBURST  = m1_fabric_axi_awburst;
    assign om1_xbar_axi_AWLOCK   = m1_fabric_axi_awlock;
    assign om1_xbar_axi_AWCACHE  = m1_fabric_axi_awcache;
    assign om1_xbar_axi_AWPROT   = m1_fabric_axi_awprot;
    assign om1_xbar_axi_AWQOS    = m1_fabric_axi_awqos;
    assign om1_xbar_axi_AWVALID  = m1_clint_aw_grant;

    assign om2_xbar_axi_AWADDR   = m1_fabric_axi_awaddr;
    assign om2_xbar_axi_AWID     = m1_fabric_axi_awid;
    assign om2_xbar_axi_AWLEN    = m1_fabric_axi_awlen;
    assign om2_xbar_axi_AWSIZE   = m1_fabric_axi_awsize;
    assign om2_xbar_axi_AWBURST  = m1_fabric_axi_awburst;
    assign om2_xbar_axi_AWLOCK   = m1_fabric_axi_awlock;
    assign om2_xbar_axi_AWCACHE  = m1_fabric_axi_awcache;
    assign om2_xbar_axi_AWPROT   = m1_fabric_axi_awprot;
    assign om2_xbar_axi_AWQOS    = m1_fabric_axi_awqos;
    assign om2_xbar_axi_AWVALID  = m1_plic_aw_grant;

    assign om3_xbar_axi_AWADDR   = m1_fabric_axi_awaddr;
    assign om3_xbar_axi_AWID     = m1_fabric_axi_awid;
    assign om3_xbar_axi_AWLEN    = m1_fabric_axi_awlen;
    assign om3_xbar_axi_AWSIZE   = m1_fabric_axi_awsize;
    assign om3_xbar_axi_AWBURST  = m1_fabric_axi_awburst;
    assign om3_xbar_axi_AWLOCK   = m1_fabric_axi_awlock;
    assign om3_xbar_axi_AWCACHE  = m1_fabric_axi_awcache;
    assign om3_xbar_axi_AWPROT   = m1_fabric_axi_awprot;
    assign om3_xbar_axi_AWQOS    = m1_fabric_axi_awqos;
    assign om3_xbar_axi_AWVALID  = m1_npu_aw_grant;

    assign om4_xbar_axi_AWADDR   = m2_ddr_aw_grant ? M2_AXI_AWADDR  :
                                    m3_ddr_aw_grant ? M3_AXI_AWADDR  : m1_fabric_axi_awaddr;
    assign om4_xbar_axi_AWID     = m2_ddr_aw_grant ? M2_AXI_AWID    :
                                    m3_ddr_aw_grant ? M3_AXI_AWID    : m1_fabric_axi_awid;
    assign om4_xbar_axi_AWLEN    = m2_ddr_aw_grant ? M2_AXI_AWLEN   :
                                    m3_ddr_aw_grant ? M3_AXI_AWLEN   : m1_fabric_axi_awlen;
    assign om4_xbar_axi_AWSIZE   = m2_ddr_aw_grant ? M2_AXI_AWSIZE  :
                                    m3_ddr_aw_grant ? M3_AXI_AWSIZE  : m1_fabric_axi_awsize;
    assign om4_xbar_axi_AWBURST  = m2_ddr_aw_grant ? M2_AXI_AWBURST :
                                    m3_ddr_aw_grant ? M3_AXI_AWBURST : m1_fabric_axi_awburst;
    assign om4_xbar_axi_AWLOCK   = m2_ddr_aw_grant ? M2_AXI_AWLOCK  :
                                    m3_ddr_aw_grant ? M3_AXI_AWLOCK  : m1_fabric_axi_awlock;
    assign om4_xbar_axi_AWCACHE  = m2_ddr_aw_grant ? M2_AXI_AWCACHE :
                                    m3_ddr_aw_grant ? M3_AXI_AWCACHE : m1_fabric_axi_awcache;
    assign om4_xbar_axi_AWPROT   = m2_ddr_aw_grant ? M2_AXI_AWPROT  :
                                    m3_ddr_aw_grant ? M3_AXI_AWPROT  : m1_fabric_axi_awprot;
    assign om4_xbar_axi_AWQOS    = m2_ddr_aw_grant ? M2_AXI_AWQOS   :
                                    m3_ddr_aw_grant ? M3_AXI_AWQOS   : m1_fabric_axi_awqos;
    assign om4_xbar_axi_AWVALID  = m1_ddr_aw_grant || m2_ddr_aw_grant || m3_ddr_aw_grant;

    assign m1_fabric_axi_awready = (m1_imem_aw_grant  && imem_xbar_axi_AWREADY) ||
                            (m1_dmem_aw_grant  && dmem_xbar_axi_AWREADY) ||
                            (m1_dm_aw_grant    && dm_xbar_axi_AWREADY)   ||
                            (m1_apb_aw_grant   && om0_xbar_axi_AWREADY)  ||
                            (m1_clint_aw_grant && om1_xbar_axi_AWREADY)  ||
                            (m1_plic_aw_grant  && om2_xbar_axi_AWREADY)  ||
                            (m1_npu_aw_grant   && om3_xbar_axi_AWREADY)  ||
                            (m1_ddr_aw_grant   && om4_xbar_axi_AWREADY);
    assign M2_AXI_AWREADY =
        (m2_dmem_aw_grant && dmem_xbar_axi_AWREADY) ||
        (m2_ddr_aw_grant && om4_xbar_axi_AWREADY);
    assign M3_AXI_AWREADY =
        (m3_dmem_aw_grant && dmem_xbar_axi_AWREADY) ||
        (m3_ddr_aw_grant && om4_xbar_axi_AWREADY);

    // 写数据通道使用已保存的写目标，将 M1 的 W 字段只发送到对应从端
    assign imem_xbar_axi_WDATA  = m1_fabric_axi_wdata;
    assign imem_xbar_axi_WSTRB  = m1_fabric_axi_wstrb;
    assign imem_xbar_axi_WLAST  = m1_fabric_axi_wlast;
    assign imem_xbar_axi_WVALID = m1_fabric_axi_wvalid && m1_select_imem_w;

    assign dmem_xbar_axi_WDATA  = m2_dmem_w_owned ? M2_AXI_WDATA :
                                   m3_dmem_w_owned ? M3_AXI_WDATA : m1_fabric_axi_wdata;
    assign dmem_xbar_axi_WSTRB  = m2_dmem_w_owned ? M2_AXI_WSTRB :
                                   m3_dmem_w_owned ? M3_AXI_WSTRB : m1_fabric_axi_wstrb;
    assign dmem_xbar_axi_WLAST  = m2_dmem_w_owned ? M2_AXI_WLAST :
                                   m3_dmem_w_owned ? M3_AXI_WLAST : m1_fabric_axi_wlast;
    assign dmem_xbar_axi_WVALID = m2_dmem_w_owned ? M2_AXI_WVALID :
                                   m3_dmem_w_owned ? M3_AXI_WVALID :
                                                    (m1_fabric_axi_wvalid && m1_select_dmem_w);

    assign dm_xbar_axi_WDATA    = m1_fabric_axi_wdata;
    assign dm_xbar_axi_WSTRB    = m1_fabric_axi_wstrb;
    assign dm_xbar_axi_WLAST    = m1_fabric_axi_wlast;
    assign dm_xbar_axi_WVALID   = m1_fabric_axi_wvalid && m1_select_dm_w;

    assign om0_xbar_axi_WDATA   = m1_fabric_axi_wdata;
    assign om0_xbar_axi_WSTRB   = m1_fabric_axi_wstrb;
    assign om0_xbar_axi_WLAST   = m1_fabric_axi_wlast;
    assign om0_xbar_axi_WVALID  = m1_fabric_axi_wvalid && m1_select_apb_w;

    assign om1_xbar_axi_WDATA   = m1_fabric_axi_wdata;
    assign om1_xbar_axi_WSTRB   = m1_fabric_axi_wstrb;
    assign om1_xbar_axi_WLAST   = m1_fabric_axi_wlast;
    assign om1_xbar_axi_WVALID  = m1_fabric_axi_wvalid && m1_select_clint_w;

    assign om2_xbar_axi_WDATA   = m1_fabric_axi_wdata;
    assign om2_xbar_axi_WSTRB   = m1_fabric_axi_wstrb;
    assign om2_xbar_axi_WLAST   = m1_fabric_axi_wlast;
    assign om2_xbar_axi_WVALID  = m1_fabric_axi_wvalid && m1_select_plic_w;

    assign om3_xbar_axi_WDATA   = m1_fabric_axi_wdata;
    assign om3_xbar_axi_WSTRB   = m1_fabric_axi_wstrb;
    assign om3_xbar_axi_WLAST   = m1_fabric_axi_wlast;
    assign om3_xbar_axi_WVALID  = m1_fabric_axi_wvalid && m1_select_npu_w;

    assign om4_xbar_axi_WDATA   = m2_ddr_w_owned ? M2_AXI_WDATA :
                                   m3_ddr_w_owned ? M3_AXI_WDATA : m1_fabric_axi_wdata;
    assign om4_xbar_axi_WSTRB   = m2_ddr_w_owned ? M2_AXI_WSTRB :
                                   m3_ddr_w_owned ? M3_AXI_WSTRB : m1_fabric_axi_wstrb;
    assign om4_xbar_axi_WLAST   = m2_ddr_w_owned ? M2_AXI_WLAST :
                                   m3_ddr_w_owned ? M3_AXI_WLAST : m1_fabric_axi_wlast;
    assign om4_xbar_axi_WVALID  = m2_ddr_w_owned ? M2_AXI_WVALID :
                                   m3_ddr_w_owned ? M3_AXI_WVALID :
                                                   (m1_fabric_axi_wvalid && m1_select_ddr_w);

    assign m1_fabric_axi_wready = (m1_select_imem_w  && imem_xbar_axi_WREADY) ||
                           (m1_select_dmem_w  && dmem_xbar_axi_WREADY) ||
                           (m1_select_dm_w    && dm_xbar_axi_WREADY)   ||
                           (m1_select_apb_w   && om0_xbar_axi_WREADY)  ||
                           (m1_select_clint_w && om1_xbar_axi_WREADY)  ||
                           (m1_select_plic_w  && om2_xbar_axi_WREADY)  ||
                           (m1_select_npu_w   && om3_xbar_axi_WREADY)  ||
                           (m1_select_ddr_w   && om4_xbar_axi_WREADY);
    assign M2_AXI_WREADY =
        (m2_dmem_w_owned && dmem_xbar_axi_WREADY) ||
        (m2_ddr_w_owned && om4_xbar_axi_WREADY);
    assign M3_AXI_WREADY =
        (m3_dmem_w_owned && dmem_xbar_axi_WREADY) ||
        (m3_ddr_w_owned && om4_xbar_axi_WREADY);

    // 写响应通道只允许当前写目标与 M1 进行 B 通道握手，并把该从端的响应码返回 M1
    assign imem_xbar_axi_BREADY = m1_fabric_axi_bready && m1_select_imem_b;
    assign dmem_xbar_axi_BREADY = (m1_fabric_axi_bready && m1_select_dmem_b) ||
                                  (m2_dmem_w_active_q && M2_AXI_BREADY) ||
                                  (m3_dmem_w_active_q && M3_AXI_BREADY);
    assign dm_xbar_axi_BREADY   = m1_fabric_axi_bready && m1_select_dm_b;
    assign om0_xbar_axi_BREADY  = m1_fabric_axi_bready && m1_select_apb_b;
    assign om1_xbar_axi_BREADY  = m1_fabric_axi_bready && m1_select_clint_b;
    assign om2_xbar_axi_BREADY  = m1_fabric_axi_bready && m1_select_plic_b;
    assign om3_xbar_axi_BREADY  = m1_fabric_axi_bready && m1_select_npu_b;
    assign om4_xbar_axi_BREADY  =
        (m1_fabric_axi_bready && m1_select_ddr_b) ||
        (m2_ddr_w_active_q && M2_AXI_BREADY) ||
        (m3_ddr_w_active_q && M3_AXI_BREADY);

    assign M2_AXI_BID    = m2_dmem_w_active_q ? dmem_xbar_axi_BID :
                           m2_ddr_w_active_q  ? om4_xbar_axi_BID  : '0;
    assign M2_AXI_BRESP  = m2_dmem_w_active_q ? dmem_xbar_axi_BRESP :
                           m2_ddr_w_active_q  ? om4_xbar_axi_BRESP  : 2'b00;
    assign M2_AXI_BVALID =
        (m2_dmem_w_active_q && dmem_xbar_axi_BVALID) ||
        (m2_ddr_w_active_q && om4_xbar_axi_BVALID);
    assign m2_dmem_b_trans = m2_dmem_w_active_q &&
                             M2_AXI_BVALID && M2_AXI_BREADY;
    assign m2_ddr_b_trans = m2_ddr_w_active_q &&
                            M2_AXI_BVALID && M2_AXI_BREADY;

    assign M3_AXI_BID    = m3_dmem_w_active_q ? dmem_xbar_axi_BID :
                           m3_ddr_w_active_q  ? om4_xbar_axi_BID  : '0;
    assign M3_AXI_BRESP  = m3_dmem_w_active_q ? dmem_xbar_axi_BRESP :
                           m3_ddr_w_active_q  ? om4_xbar_axi_BRESP  : 2'b00;
    assign M3_AXI_BVALID =
        (m3_dmem_w_active_q && dmem_xbar_axi_BVALID) ||
        (m3_ddr_w_active_q && om4_xbar_axi_BVALID);
    assign m3_dmem_b_trans = m3_dmem_w_active_q &&
                             M3_AXI_BVALID && M3_AXI_BREADY;
    assign m3_ddr_b_trans = m3_ddr_w_active_q &&
                            M3_AXI_BVALID && M3_AXI_BREADY;

    assign m1_fabric_axi_bresp = m1_select_imem_b  ? imem_xbar_axi_BRESP :
                          m1_select_dmem_b  ? dmem_xbar_axi_BRESP :
                          m1_select_dm_b    ? dm_xbar_axi_BRESP :
                          m1_select_apb_b   ? om0_xbar_axi_BRESP :
                          m1_select_clint_b ? om1_xbar_axi_BRESP :
                          m1_select_plic_b  ? om2_xbar_axi_BRESP :
                          m1_select_npu_b   ? om3_xbar_axi_BRESP :
                          m1_select_ddr_b   ? om4_xbar_axi_BRESP : 2'b00;

    assign m1_fabric_axi_bvalid = m1_select_imem_b  ? imem_xbar_axi_BVALID :
                           m1_select_dmem_b  ? dmem_xbar_axi_BVALID :
                           m1_select_dm_b    ? dm_xbar_axi_BVALID :
                           m1_select_apb_b   ? om0_xbar_axi_BVALID :
                           m1_select_clint_b ? om1_xbar_axi_BVALID :
                           m1_select_plic_b  ? om2_xbar_axi_BVALID :
                           m1_select_npu_b   ? om3_xbar_axi_BVALID :
                           m1_select_ddr_b   ? om4_xbar_axi_BVALID : 1'b0;

    // IDs and RLAST always originate at the native target response; they are
    // never reconstructed from the current address channel.  The cache and
    // ping-pong wrappers then transport them together with the response.
    assign m0_fabric_axi_rid   = !m0_rdata_empty ? m0_rdata_rid[m0_rdata_rd_ptr] : imem_xbar_axi_RID;
    assign m0_fabric_axi_rlast = !m0_rdata_empty ? m0_rdata_rlast[m0_rdata_rd_ptr] : imem_xbar_axi_RLAST;
    assign m1_fabric_axi_bid   = m1_select_imem_b  ? imem_xbar_axi_BID :
                          m1_select_dmem_b  ? dmem_xbar_axi_BID :
                          m1_select_dm_b    ? dm_xbar_axi_BID :
                          m1_select_apb_b   ? om0_xbar_axi_BID :
                          m1_select_clint_b ? om1_xbar_axi_BID :
                          m1_select_plic_b  ? om2_xbar_axi_BID :
                          m1_select_npu_b   ? om3_xbar_axi_BID :
                          m1_select_ddr_b   ? om4_xbar_axi_BID : '0;
    assign m1_fabric_axi_rid   = m1_select_dmem_r  ? dmem_xbar_axi_RID :
                          m1_select_imem_r  ? imem_xbar_axi_RID :
                          m1_select_dm_r    ? dm_xbar_axi_RID :
                          m1_select_apb_r   ? om0_xbar_axi_RID :
                          m1_select_clint_r ? om1_xbar_axi_RID :
                          m1_select_plic_r  ? om2_xbar_axi_RID :
                          m1_select_npu_r   ? om3_xbar_axi_RID :
                          m1_select_ddr_r   ? om4_xbar_axi_RID : '0;
    assign m1_fabric_axi_rlast = m1_select_dmem_r  ? dmem_xbar_axi_RLAST :
                          m1_select_imem_r  ? imem_xbar_axi_RLAST :
                          m1_select_dm_r    ? dm_xbar_axi_RLAST :
                          m1_select_apb_r   ? om0_xbar_axi_RLAST :
                          m1_select_clint_r ? om1_xbar_axi_RLAST :
                          m1_select_plic_r  ? om2_xbar_axi_RLAST :
                          m1_select_npu_r   ? om3_xbar_axi_RLAST :
                          m1_select_ddr_r   ? om4_xbar_axi_RLAST : 1'b0;

    // Keep the model behind the same five-channel FIFO boundary as the real
    // peripheral targets.  ENABLE_DDR_SIM only affects address decode; the
    // dormant model is otherwise isolated from CPU timing and synthesis paths.
    generate
`ifndef SYNTHESIS
    if (ENABLE_DDR_SIM) begin : gen_ddr_sim_target
    ddr_sim_axi_controller #(
        .C_S_AXI_ID_WIDTH  (C_AXI_ID_WIDTH),
        .C_S_AXI_DATA_WIDTH(C_AXI_DATA_WIDTH),
        .C_S_AXI_ADDR_WIDTH(C_AXI_ADDR_WIDTH),
        .BASE_ADDR         (DDR_SIM_BASE_ADDR),
        .MEMORY_BYTES      (DDR_SIM_SIZE_BYTES),
        .ENABLE_DDR_TIMING (DDR_SIM_ENABLE_TIMING),
        .BANK_COUNT        (DDR_SIM_BANK_COUNT),
        .ROW_BYTES         (DDR_SIM_ROW_BYTES),
        .DDR_T_RCD         (DDR_SIM_T_RCD),
        .DDR_T_CL          (DDR_SIM_T_CL),
        .DDR_T_RP          (DDR_SIM_T_RP),
        .DDR_T_CCD         (DDR_SIM_T_CCD)
    ) u_ddr_sim_axi_controller (
        .S_AXI_ACLK(clk), .S_AXI_ARESETN(rst_n),
        .S_AXI_AWID(ddr_sim_AXI_AWID), .S_AXI_AWADDR(ddr_sim_AXI_AWADDR),
        .S_AXI_AWLEN(ddr_sim_AXI_AWLEN), .S_AXI_AWSIZE(ddr_sim_AXI_AWSIZE),
        .S_AXI_AWBURST(ddr_sim_AXI_AWBURST), .S_AXI_AWLOCK(ddr_sim_AXI_AWLOCK),
        .S_AXI_AWCACHE(ddr_sim_AXI_AWCACHE), .S_AXI_AWPROT(ddr_sim_AXI_AWPROT),
        .S_AXI_AWQOS(ddr_sim_AXI_AWQOS), .S_AXI_AWVALID(ddr_sim_AXI_AWVALID),
        .S_AXI_AWREADY(ddr_sim_AXI_AWREADY), .S_AXI_WDATA(ddr_sim_AXI_WDATA),
        .S_AXI_WSTRB(ddr_sim_AXI_WSTRB), .S_AXI_WLAST(ddr_sim_AXI_WLAST),
        .S_AXI_WVALID(ddr_sim_AXI_WVALID), .S_AXI_WREADY(ddr_sim_AXI_WREADY),
        .S_AXI_BID(ddr_sim_AXI_BID), .S_AXI_BRESP(ddr_sim_AXI_BRESP),
        .S_AXI_BVALID(ddr_sim_AXI_BVALID), .S_AXI_BREADY(ddr_sim_AXI_BREADY),
        .S_AXI_ARID(ddr_sim_AXI_ARID), .S_AXI_ARADDR(ddr_sim_AXI_ARADDR),
        .S_AXI_ARLEN(ddr_sim_AXI_ARLEN), .S_AXI_ARSIZE(ddr_sim_AXI_ARSIZE),
        .S_AXI_ARBURST(ddr_sim_AXI_ARBURST), .S_AXI_ARLOCK(ddr_sim_AXI_ARLOCK),
        .S_AXI_ARCACHE(ddr_sim_AXI_ARCACHE), .S_AXI_ARPROT(ddr_sim_AXI_ARPROT),
        .S_AXI_ARQOS(ddr_sim_AXI_ARQOS), .S_AXI_ARVALID(ddr_sim_AXI_ARVALID),
        .S_AXI_ARREADY(ddr_sim_AXI_ARREADY), .S_AXI_RID(ddr_sim_AXI_RID),
        .S_AXI_RDATA(ddr_sim_AXI_RDATA), .S_AXI_RRESP(ddr_sim_AXI_RRESP),
        .S_AXI_RLAST(ddr_sim_AXI_RLAST), .S_AXI_RVALID(ddr_sim_AXI_RVALID),
        .S_AXI_RREADY(ddr_sim_AXI_RREADY)
    );
    end else if (!ENABLE_EXTERNAL_DDR) begin : gen_no_ddr_sim_target
        assign ddr_sim_AXI_AWREADY = 1'b0;
        assign ddr_sim_AXI_WREADY  = 1'b0;
        assign ddr_sim_AXI_BID     = '0;
        assign ddr_sim_AXI_BRESP   = 2'b00;
        assign ddr_sim_AXI_BVALID  = 1'b0;
        assign ddr_sim_AXI_ARREADY = 1'b0;
        assign ddr_sim_AXI_RID     = '0;
        assign ddr_sim_AXI_RDATA   = '0;
        assign ddr_sim_AXI_RRESP   = 2'b00;
    assign ddr_sim_AXI_RLAST   = 1'b1;
    assign ddr_sim_AXI_RVALID  = 1'b0;
    end
`else
    if (!ENABLE_EXTERNAL_DDR) begin : gen_no_ddr_sim_target
        assign ddr_sim_AXI_AWREADY = 1'b0;
        assign ddr_sim_AXI_WREADY  = 1'b0;
        assign ddr_sim_AXI_BID     = '0;
        assign ddr_sim_AXI_BRESP   = 2'b00;
        assign ddr_sim_AXI_BVALID  = 1'b0;
        assign ddr_sim_AXI_ARREADY = 1'b0;
        assign ddr_sim_AXI_RID     = '0;
        assign ddr_sim_AXI_RDATA   = '0;
        assign ddr_sim_AXI_RRESP   = 2'b00;
        assign ddr_sim_AXI_RLAST   = 1'b1;
        assign ddr_sim_AXI_RVALID  = 1'b0;
    end
`endif
    endgenerate

    // The same target-side FIFO boundary is used for a real MIG and the
    // sparse simulation controller.  Only one target is enabled at a time;
    // keeping the mapping explicit makes the board link easy to inspect and
    // prevents a disabled external port from influencing the default netlist.
    generate
        if (ENABLE_EXTERNAL_DDR) begin : gen_external_ddr_link
            assign DDR_AXI_AWID    = ddr_sim_AXI_AWID;
            assign DDR_AXI_AWADDR  = ddr_sim_AXI_AWADDR;
            assign DDR_AXI_AWLEN   = ddr_sim_AXI_AWLEN;
            assign DDR_AXI_AWSIZE  = ddr_sim_AXI_AWSIZE;
            assign DDR_AXI_AWBURST = ddr_sim_AXI_AWBURST;
            assign DDR_AXI_AWLOCK  = ddr_sim_AXI_AWLOCK;
            assign DDR_AXI_AWCACHE = ddr_sim_AXI_AWCACHE;
            assign DDR_AXI_AWPROT  = ddr_sim_AXI_AWPROT;
            assign DDR_AXI_AWQOS   = ddr_sim_AXI_AWQOS;
            assign DDR_AXI_AWVALID = ddr_sim_AXI_AWVALID;
            assign ddr_sim_AXI_AWREADY = DDR_AXI_AWREADY;
            assign DDR_AXI_WDATA   = ddr_sim_AXI_WDATA;
            assign DDR_AXI_WSTRB   = ddr_sim_AXI_WSTRB;
            assign DDR_AXI_WLAST   = ddr_sim_AXI_WLAST;
            assign DDR_AXI_WVALID  = ddr_sim_AXI_WVALID;
            assign ddr_sim_AXI_WREADY = DDR_AXI_WREADY;
            assign ddr_sim_AXI_BID    = DDR_AXI_BID;
            assign ddr_sim_AXI_BRESP  = DDR_AXI_BRESP;
            assign ddr_sim_AXI_BVALID = DDR_AXI_BVALID;
            assign DDR_AXI_BREADY     = ddr_sim_AXI_BREADY;
            assign DDR_AXI_ARID    = ddr_sim_AXI_ARID;
            assign DDR_AXI_ARADDR  = ddr_sim_AXI_ARADDR;
            assign DDR_AXI_ARLEN   = ddr_sim_AXI_ARLEN;
            assign DDR_AXI_ARSIZE  = ddr_sim_AXI_ARSIZE;
            assign DDR_AXI_ARBURST = ddr_sim_AXI_ARBURST;
            assign DDR_AXI_ARLOCK  = ddr_sim_AXI_ARLOCK;
            assign DDR_AXI_ARCACHE = ddr_sim_AXI_ARCACHE;
            assign DDR_AXI_ARPROT  = ddr_sim_AXI_ARPROT;
            assign DDR_AXI_ARQOS   = ddr_sim_AXI_ARQOS;
            assign DDR_AXI_ARVALID = ddr_sim_AXI_ARVALID;
            assign ddr_sim_AXI_ARREADY = DDR_AXI_ARREADY;
            assign ddr_sim_AXI_RID    = DDR_AXI_RID;
            assign ddr_sim_AXI_RDATA  = DDR_AXI_RDATA;
            assign ddr_sim_AXI_RRESP  = DDR_AXI_RRESP;
            assign ddr_sim_AXI_RLAST  = DDR_AXI_RLAST;
            assign ddr_sim_AXI_RVALID = DDR_AXI_RVALID;
            assign DDR_AXI_RREADY     = ddr_sim_AXI_RREADY;
        end else begin : gen_no_external_ddr_link
            assign DDR_AXI_AWID = '0;
            assign DDR_AXI_AWADDR = '0;
            assign DDR_AXI_AWLEN = '0;
            assign DDR_AXI_AWSIZE = '0;
            assign DDR_AXI_AWBURST = '0;
            assign DDR_AXI_AWLOCK = 1'b0;
            assign DDR_AXI_AWCACHE = '0;
            assign DDR_AXI_AWPROT = '0;
            assign DDR_AXI_AWQOS = '0;
            assign DDR_AXI_AWVALID = 1'b0;
            assign DDR_AXI_WDATA = '0;
            assign DDR_AXI_WSTRB = '0;
            assign DDR_AXI_WLAST = 1'b0;
            assign DDR_AXI_WVALID = 1'b0;
            assign DDR_AXI_BREADY = 1'b0;
            assign DDR_AXI_ARID = '0;
            assign DDR_AXI_ARADDR = '0;
            assign DDR_AXI_ARLEN = '0;
            assign DDR_AXI_ARSIZE = '0;
            assign DDR_AXI_ARBURST = '0;
            assign DDR_AXI_ARLOCK = 1'b0;
            assign DDR_AXI_ARCACHE = '0;
            assign DDR_AXI_ARPROT = '0;
            assign DDR_AXI_ARQOS = '0;
            assign DDR_AXI_ARVALID = 1'b0;
            assign DDR_AXI_RREADY = 1'b0;
        end
    endgenerate

    // Every crossbar target gets the same complete AXI4-Full boundary.  The
    // master side above isolates M0/M1 before arbitration; these eight wrappers
    // isolate the routed target ports from that arbitration and selection cone.
    `ALKAID_AXI_TARGET_PINGPONG(imem, imem_xbar_axi, IMEM)
    `ALKAID_AXI_TARGET_PINGPONG(dmem, dmem_xbar_axi, DMEM)
    `ALKAID_AXI_TARGET_PINGPONG(dm, dm_xbar_axi, DM)
    `ALKAID_AXI_TARGET_PINGPONG(om0, om0_xbar_axi, OM0)
    `ALKAID_AXI_TARGET_PINGPONG(om1, om1_xbar_axi, OM1)
    `ALKAID_AXI_TARGET_PINGPONG(om2, om2_xbar_axi, OM2)
    `ALKAID_AXI_TARGET_PINGPONG(om3, om3_xbar_axi, OM3)
    `ALKAID_AXI_TARGET_PINGPONG(ddr_sim, om4_xbar_axi, ddr_sim)

`undef ALKAID_AXI_TARGET_PINGPONG
`undef ALKAID_DECLARE_AXI_LINK

endmodule
