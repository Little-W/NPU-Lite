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

// LSU DTCM/AXI 路由模块（2-deep 时序优化版）
// 功能：
//   1. 位于 u_exu 的 M1 AXI 主端与外部 M1 AXI 总线之间，按访存地址将读写请求分流至
//      单周期零气泡 DTCM 直连口或外部 AXI4-Full 通道；
//   2. 严格维护跨通路保序（DTCM 与外部 AXI 在途读写互斥），确保存储器访问顺序一致；
//   3. 内置 2 项移位队头 DTCM 读 skid 队列与 2 项 B 响应队列，使 dtcm_r_can_issue /
//      dtcm_w_can_issue 成为纯寄存器判定（完全解耦 S_AXI_RREADY/S_AXI_BREADY 组合路径，
//      并彻底切断 S_AXI_ARADDR -> M_AXI_AWVALID 跨通道关键路径）。
module lsu_dtcm_router #(
    parameter int ID_WIDTH   = `BUS_ID_WIDTH,   // AXI 事务 ID 位宽
    parameter int ADDR_WIDTH = `BUS_ADDR_WIDTH, // AXI 地址总线位宽
    parameter int DATA_WIDTH = `BUS_DATA_WIDTH  // AXI 数据总线位宽
) (
    input  wire                        clk,
    input  wire                        rst_n,

    // 上游 AXI4-Full 从端接口（连接 u_exu）
    input  wire [ID_WIDTH-1:0]         S_AXI_AWID,
    input  wire [ADDR_WIDTH-1:0]       S_AXI_AWADDR,
    input  wire [7:0]                  S_AXI_AWLEN,
    input  wire [2:0]                  S_AXI_AWSIZE,
    input  wire [1:0]                  S_AXI_AWBURST,
    input  wire                        S_AXI_AWLOCK,
    input  wire [3:0]                  S_AXI_AWCACHE,
    input  wire [2:0]                  S_AXI_AWPROT,
    input  wire [3:0]                  S_AXI_AWQOS,
    input  wire                        S_AXI_AWVALID,
    output wire                        S_AXI_AWREADY,

    input  wire [DATA_WIDTH-1:0]       S_AXI_WDATA,
    input  wire [(DATA_WIDTH/8)-1:0]   S_AXI_WSTRB,
    input  wire                        S_AXI_WLAST,
    input  wire                        S_AXI_WVALID,
    output wire                        S_AXI_WREADY,

    output wire [ID_WIDTH-1:0]         S_AXI_BID,
    output wire [1:0]                  S_AXI_BRESP,
    output wire                        S_AXI_BVALID,
    input  wire                        S_AXI_BREADY,

    input  wire [ID_WIDTH-1:0]         S_AXI_ARID,
    input  wire [ADDR_WIDTH-1:0]       S_AXI_ARADDR,
    input  wire [7:0]                  S_AXI_ARLEN,
    input  wire [2:0]                  S_AXI_ARSIZE,
    input  wire [1:0]                  S_AXI_ARBURST,
    input  wire                        S_AXI_ARLOCK,
    input  wire [3:0]                  S_AXI_ARCACHE,
    input  wire [2:0]                  S_AXI_ARPROT,
    input  wire [3:0]                  S_AXI_ARQOS,
    input  wire                        S_AXI_ARVALID,
    output wire                        S_AXI_ARREADY,

    output wire [ID_WIDTH-1:0]         S_AXI_RID,
    output wire [DATA_WIDTH-1:0]       S_AXI_RDATA,
    output wire [1:0]                  S_AXI_RRESP,
    output wire                        S_AXI_RLAST,
    output wire                        S_AXI_RVALID,
    input  wire                        S_AXI_RREADY,

    // 下游 AXI4-Full 主端接口（连接外部系统总线）
    output wire [ID_WIDTH-1:0]         M_AXI_AWID,
    output wire [ADDR_WIDTH-1:0]       M_AXI_AWADDR,
    output wire [7:0]                  M_AXI_AWLEN,
    output wire [2:0]                  M_AXI_AWSIZE,
    output wire [1:0]                  M_AXI_AWBURST,
    output wire                        M_AXI_AWLOCK,
    output wire [3:0]                  M_AXI_AWCACHE,
    output wire [2:0]                  M_AXI_AWPROT,
    output wire [3:0]                  M_AXI_AWQOS,
    output wire                        M_AXI_AWVALID,
    input  wire                        M_AXI_AWREADY,

    output wire [DATA_WIDTH-1:0]       M_AXI_WDATA,
    output wire [(DATA_WIDTH/8)-1:0]   M_AXI_WSTRB,
    output wire                        M_AXI_WLAST,
    output wire                        M_AXI_WVALID,
    input  wire                        M_AXI_WREADY,

    input  wire [ID_WIDTH-1:0]         M_AXI_BID,
    input  wire [1:0]                  M_AXI_BRESP,
    input  wire                        M_AXI_BVALID,
    output wire                        M_AXI_BREADY,

    output wire [ID_WIDTH-1:0]         M_AXI_ARID,
    output wire [ADDR_WIDTH-1:0]       M_AXI_ARADDR,
    output wire [7:0]                  M_AXI_ARLEN,
    output wire [2:0]                  M_AXI_ARSIZE,
    output wire [1:0]                  M_AXI_ARBURST,
    output wire                        M_AXI_ARLOCK,
    output wire [3:0]                  M_AXI_ARCACHE,
    output wire [2:0]                  M_AXI_ARPROT,
    output wire [3:0]                  M_AXI_ARQOS,
    output wire                        M_AXI_ARVALID,
    input  wire                        M_AXI_ARREADY,

    input  wire [ID_WIDTH-1:0]         M_AXI_RID,
    input  wire [DATA_WIDTH-1:0]       M_AXI_RDATA,
    input  wire [1:0]                  M_AXI_RRESP,
    input  wire                        M_AXI_RLAST,
    input  wire                        M_AXI_RVALID,
    output wire                        M_AXI_RREADY,

    // DTCM 直连读写端口
    output wire                        dtcm_re_o,     // DTCM 读使能
    output wire [`DTCM_ADDR_WIDTH-1:0] dtcm_raddr_o,  // DTCM 读局部字节地址
    input  wire [DATA_WIDTH-1:0]       dtcm_rdata_i,  // DTCM 读返回数据
    input  wire                        dtcm_rvalid_i, // DTCM 读返回有效
    output wire                        dtcm_we_o,     // DTCM 写使能
    output wire [(DATA_WIDTH/8)-1:0]   dtcm_wstrb_o,  // DTCM 写字节掩码
    output wire [`DTCM_ADDR_WIDTH-1:0] dtcm_waddr_o,  // DTCM 写局部字节地址
    output wire [DATA_WIDTH-1:0]       dtcm_wdata_o,  // DTCM 写数据
    input  wire                        dtcm_gnt_i     // DTCM 访存授权
);

    localparam logic [ADDR_WIDTH-1:0] DTCM_BASE_PADDED = ADDR_WIDTH'(`DTCM_BASE_ADDR);

    // 读写地址译码
    logic hit_dtcm_r;
    logic hit_dtcm_w;
    assign hit_dtcm_r = (S_AXI_ARADDR[ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                         DTCM_BASE_PADDED[ADDR_WIDTH-1:`DTCM_ADDR_WIDTH]);
    assign hit_dtcm_w = (S_AXI_AWADDR[ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                         DTCM_BASE_PADDED[ADDR_WIDTH-1:`DTCM_ADDR_WIDTH]);

    // 外部 AXI 在途跟踪寄存器（同步预寄存 1-bit 状态标志以压缩组合 LUT 级数，零额外周期）
    logic [2:0] axi_r_cnt_q;
    logic       axi_r_pending_q;       // 预寄存 (axi_r_cnt_q != 3'd0)
    logic       axi_r_full_q;          // 预寄存 (axi_r_cnt_q == 3'd7)
    logic [2:0] axi_w_cnt_q;
    logic       axi_w_pending_q;       // 预寄存 (axi_w_cnt_q != 3'd0)
    logic       axi_w_full_q;          // 预寄存 (axi_w_cnt_q == 3'd7)
    logic [2:0] axi_w_need_data_cnt_q; // 已发 AW 尚未发完 WLAST 的 AXI 写事务数
    logic       axi_w_need_data_q;     // 预寄存 (axi_w_need_data_cnt_q != 3'd0)
    logic       axi_w_ahead_q;         // 外部 AXI 写数据先于写地址完成标志

    // DTCM 读路径跟踪与 2 项移位队头 skid 队列
    logic [1:0]            dtcm_r_cnt_q;
    logic                  dtcm_r_pending_q;      // 预寄存 (dtcm_r_cnt_q != 2'd0)
    logic [ID_WIDTH-1:0]   dtcm_rid_q;
    logic [1:0]            dtcm_skid_cnt_q;
    logic                  dtcm_skid_valid_q;     // 预寄存 (dtcm_skid_cnt_q != 2'd0)
    logic [DATA_WIDTH-1:0] dtcm_skid_data0_q;
    logic [ID_WIDTH-1:0]   dtcm_skid_id0_q;
    logic [DATA_WIDTH-1:0] dtcm_skid_data1_q;
    logic [ID_WIDTH-1:0]   dtcm_skid_id1_q;

    // DTCM 写路径跟踪（支持 AW/W 同拍或 AW 先行）与 2 项移位队头 B 响应队列
    logic                        dtcm_aw_pend_q;
    logic [`DTCM_ADDR_WIDTH-1:0] dtcm_aw_addr_q;
    logic [ID_WIDTH-1:0]         dtcm_aw_id_q;
    logic [1:0]                  dtcm_b_cnt_q;
    logic                        dtcm_b_valid_q;  // 预寄存 (dtcm_b_cnt_q != 2'd0)
    logic [ID_WIDTH-1:0]         dtcm_bid0_q;
    logic [ID_WIDTH-1:0]         dtcm_bid1_q;

    // 跨通路忙状态预寄存标志（零额外周期，将 dtcm_re_o/M_AXI_AWVALID/S_AXI_WREADY 发射判定压至单级 LUT）
    logic axi_busy;
    logic dtcm_busy_q;
    logic dtcm_skid_has_data;
    logic dtcm_b_valid;

    assign dtcm_skid_has_data = dtcm_skid_valid_q;
    assign dtcm_b_valid       = dtcm_b_valid_q;
    assign axi_busy           = axi_r_pending_q || axi_w_pending_q ||
                                axi_w_need_data_q || axi_w_ahead_q;

    // 各通路发射允许信号（零额外周期）：
    //   - axi_w_can_issue：双比特纯寄存器判定（单级 LUT2），彻底移除对 S_AXI_ARVALID 的跨通道依赖，
    //     避免将 exu_lsu 读路径 RAW 冲突链引入 M_AXI_AWVALID/WVALID 及外部写计数控制
    //   - dtcm_r_can_issue：空闲态下若同拍存在外部 AXI 写（S_AXI_AWVALID && !hit_dtcm_w）则由 DTCM 读避让，
    //     在保持通用 AXI 跨通路严格互斥且无死锁的同时将组合判定压至单级 LUT5
    //   - axi_r_can_issue：空闲态下若同拍存在 DTCM 写（S_AXI_AWVALID && hit_dtcm_w）则由外部读避让
    logic dtcm_r_can_issue;
    logic dtcm_w_can_issue;
    logic axi_r_can_issue;
    logic axi_w_can_issue;

    assign dtcm_r_can_issue = !axi_busy && !dtcm_r_cnt_q[1] &&
                              (dtcm_busy_q || !S_AXI_AWVALID || hit_dtcm_w);
    assign dtcm_w_can_issue = !axi_busy && !dtcm_aw_pend_q && !dtcm_b_cnt_q[1];
    assign axi_w_can_issue  = !dtcm_busy_q && !axi_w_full_q;
    assign axi_r_can_issue  = !dtcm_busy_q && !axi_r_full_q &&
                              (axi_busy || !S_AXI_AWVALID || !hit_dtcm_w);

    // ---------------- 读通路控制 ----------------
    logic dtcm_re_comb;
    logic dtcm_r_fire;
    logic axi_ar_valid_comb;
    logic axi_ar_fire;
    logic resp_from_dtcm;
    logic dtcm_r_retire;
    logic axi_r_last_fire;

    assign dtcm_re_comb      = S_AXI_ARVALID && hit_dtcm_r && dtcm_r_can_issue;
    assign dtcm_r_fire       = dtcm_re_comb && dtcm_gnt_i;
    assign axi_ar_valid_comb = S_AXI_ARVALID && !hit_dtcm_r && axi_r_can_issue;
    assign axi_ar_fire       = axi_ar_valid_comb && M_AXI_ARREADY;

    assign resp_from_dtcm  = dtcm_skid_has_data || dtcm_rvalid_i;
    assign dtcm_r_retire   = resp_from_dtcm && S_AXI_RREADY;
    assign axi_r_last_fire = !resp_from_dtcm && axi_r_pending_q &&
                             M_AXI_RVALID && S_AXI_RREADY && M_AXI_RLAST;

    // ---------------- 写通路控制 ----------------
    logic dtcm_w_same_cycle_req;
    logic dtcm_aw_only_accept;
    logic dtcm_w_from_pend_req;
    logic dtcm_we_comb;
    logic dtcm_w_fire;
    logic dtcm_b_retire;

    logic axi_aw_valid_comb;
    logic axi_aw_fire;
    logic axi_w_route_active;
    logic axi_w_valid_comb;
    logic axi_w_last_fire;
    logic axi_b_fire;

    // DTCM 写：同拍 AW+W 直接写入；若仅 AW 到达则先锁存地址等待 W
    assign dtcm_w_same_cycle_req = S_AXI_AWVALID && S_AXI_WVALID && hit_dtcm_w && dtcm_w_can_issue;
    assign dtcm_aw_only_accept   = S_AXI_AWVALID && !S_AXI_WVALID && hit_dtcm_w && dtcm_w_can_issue;
    assign dtcm_w_from_pend_req  = dtcm_aw_pend_q && S_AXI_WVALID && !dtcm_b_cnt_q[1];
    assign dtcm_we_comb          = dtcm_w_from_pend_req || dtcm_w_same_cycle_req;
    assign dtcm_w_fire           = dtcm_we_comb && dtcm_gnt_i;
    assign dtcm_b_retire         = dtcm_b_valid && S_AXI_BREADY;

    // 外部 AXI 写（axi_w_can_issue 已隐含 !dtcm_aw_pend_q，直接使用预寄存 1-bit 标志简化逻辑）
    assign axi_aw_valid_comb  = S_AXI_AWVALID && !hit_dtcm_w && axi_w_can_issue;
    assign axi_aw_fire        = axi_aw_valid_comb && M_AXI_AWREADY;
    assign axi_w_route_active = !axi_w_ahead_q && (axi_w_need_data_q || axi_aw_valid_comb);
    assign axi_w_valid_comb   = S_AXI_WVALID && axi_w_route_active;
    assign axi_w_last_fire    = axi_w_valid_comb && M_AXI_WREADY && S_AXI_WLAST;
    assign axi_b_fire         = !dtcm_b_valid_q && axi_w_pending_q &&
                                M_AXI_BVALID && S_AXI_BREADY;

    // ---------------- 组合输出驱动 ----------------
    logic                        s_arready_comb;
    logic [ID_WIDTH-1:0]         s_rid_comb;
    logic [DATA_WIDTH-1:0]       s_rdata_comb;
    logic [1:0]                  s_rresp_comb;
    logic                        s_rlast_comb;
    logic                        s_rvalid_comb;
    logic                        m_rready_comb;

    logic                        s_awready_comb;
    logic                        s_wready_comb;
    logic [ID_WIDTH-1:0]         s_bid_comb;
    logic [1:0]                  s_bresp_comb;
    logic                        s_bvalid_comb;
    logic                        m_bready_comb;
    logic [`DTCM_ADDR_WIDTH-1:0] dtcm_waddr_comb;

    assign s_arready_comb = hit_dtcm_r ? (dtcm_r_can_issue && dtcm_gnt_i) :
                                         (axi_r_can_issue && M_AXI_ARREADY);
    assign s_rvalid_comb  = resp_from_dtcm || (axi_r_pending_q && M_AXI_RVALID);
    assign s_rdata_comb   = dtcm_skid_has_data ? dtcm_skid_data0_q :
                            dtcm_rvalid_i      ? dtcm_rdata_i      : M_AXI_RDATA;
    assign s_rid_comb     = dtcm_skid_has_data ? dtcm_skid_id0_q   :
                            dtcm_rvalid_i      ? dtcm_rid_q        : M_AXI_RID;
    assign s_rresp_comb   = resp_from_dtcm ? 2'b00 : M_AXI_RRESP;
    assign s_rlast_comb   = resp_from_dtcm ? 1'b1  : M_AXI_RLAST;
    assign m_rready_comb  = resp_from_dtcm ? 1'b0  : S_AXI_RREADY;

    assign s_awready_comb = dtcm_aw_pend_q ? 1'b0 :
                            hit_dtcm_w     ? (dtcm_w_can_issue && (S_AXI_WVALID ? dtcm_gnt_i : 1'b1)) :
                                             (axi_w_can_issue && M_AXI_AWREADY);
    assign s_wready_comb  = dtcm_aw_pend_q ? (!dtcm_b_cnt_q[1] && dtcm_gnt_i) :
                            (S_AXI_AWVALID && hit_dtcm_w && dtcm_w_can_issue) ? dtcm_gnt_i :
                            axi_w_route_active ? M_AXI_WREADY : 1'b0;

    assign s_bvalid_comb  = dtcm_b_valid_q || (axi_w_pending_q && M_AXI_BVALID);
    assign s_bid_comb     = dtcm_b_valid ? dtcm_bid0_q : M_AXI_BID;
    assign s_bresp_comb   = dtcm_b_valid ? 2'b00 : M_AXI_BRESP;
    assign m_bready_comb  = dtcm_b_valid ? 1'b0 : S_AXI_BREADY;

    assign dtcm_waddr_comb = dtcm_aw_pend_q ? dtcm_aw_addr_q : S_AXI_AWADDR[`DTCM_ADDR_WIDTH-1:0];

    // 上游 AXI 从端输出连接
    assign S_AXI_AWREADY = s_awready_comb;
    assign S_AXI_WREADY  = s_wready_comb;
    assign S_AXI_BID     = s_bid_comb;
    assign S_AXI_BRESP   = s_bresp_comb;
    assign S_AXI_BVALID  = s_bvalid_comb;
    assign S_AXI_ARREADY = s_arready_comb;
    assign S_AXI_RID     = s_rid_comb;
    assign S_AXI_RDATA   = s_rdata_comb;
    assign S_AXI_RRESP   = s_rresp_comb;
    assign S_AXI_RLAST   = s_rlast_comb;
    assign S_AXI_RVALID  = s_rvalid_comb;

    // 下游 AXI 主端输出连接
    assign M_AXI_AWID    = S_AXI_AWID;
    assign M_AXI_AWADDR  = S_AXI_AWADDR;
    assign M_AXI_AWLEN   = S_AXI_AWLEN;
    assign M_AXI_AWSIZE  = S_AXI_AWSIZE;
    assign M_AXI_AWBURST = S_AXI_AWBURST;
    assign M_AXI_AWLOCK  = S_AXI_AWLOCK;
    assign M_AXI_AWCACHE = S_AXI_AWCACHE;
    assign M_AXI_AWPROT  = S_AXI_AWPROT;
    assign M_AXI_AWQOS   = S_AXI_AWQOS;
    assign M_AXI_AWVALID = axi_aw_valid_comb;
    assign M_AXI_WDATA   = S_AXI_WDATA;
    assign M_AXI_WSTRB   = S_AXI_WSTRB;
    assign M_AXI_WLAST   = S_AXI_WLAST;
    assign M_AXI_WVALID  = axi_w_valid_comb;
    assign M_AXI_BREADY  = m_bready_comb;

    assign M_AXI_ARID    = S_AXI_ARID;
    assign M_AXI_ARADDR  = S_AXI_ARADDR;
    assign M_AXI_ARLEN   = S_AXI_ARLEN;
    assign M_AXI_ARSIZE  = S_AXI_ARSIZE;
    assign M_AXI_ARBURST = S_AXI_ARBURST;
    assign M_AXI_ARLOCK  = S_AXI_ARLOCK;
    assign M_AXI_ARCACHE = S_AXI_ARCACHE;
    assign M_AXI_ARPROT  = S_AXI_ARPROT;
    assign M_AXI_ARQOS   = S_AXI_ARQOS;
    assign M_AXI_ARVALID = axi_ar_valid_comb;
    assign M_AXI_RREADY  = m_rready_comb;

    // DTCM 直连输出连接
    assign dtcm_re_o    = dtcm_re_comb;
    assign dtcm_raddr_o = S_AXI_ARADDR[`DTCM_ADDR_WIDTH-1:0];
    assign dtcm_we_o    = dtcm_we_comb;
    assign dtcm_wstrb_o = S_AXI_WSTRB;
    assign dtcm_waddr_o = dtcm_waddr_comb;
    assign dtcm_wdata_o = S_AXI_WDATA;

    // 下一拍忙状态预计算（与各独立在途标志严格等价）
    logic dtcm_r_pending_d;
    logic dtcm_aw_pend_d;
    logic dtcm_b_valid_d;
    logic dtcm_busy_d;

    assign dtcm_r_pending_d  = (dtcm_r_fire && !dtcm_r_retire) ? 1'b1 :
                               (!dtcm_r_fire && dtcm_r_retire) ? (dtcm_r_cnt_q != 2'd1) :
                               dtcm_r_pending_q;
    assign dtcm_aw_pend_d    = dtcm_aw_only_accept ? 1'b1 :
                               (dtcm_w_from_pend_req && dtcm_gnt_i) ? 1'b0 :
                               dtcm_aw_pend_q;
    assign dtcm_b_valid_d    = (dtcm_b_cnt_q == 2'd0) ? dtcm_w_fire :
                               (dtcm_b_cnt_q == 2'd1) ? (dtcm_w_fire || !dtcm_b_retire) :
                               1'b1;
    assign dtcm_busy_d       = dtcm_r_pending_d || dtcm_b_valid_d || dtcm_aw_pend_d;

    // 时序状态更新
    logic [ID_WIDTH-1:0] dtcm_w_bid_in;
    assign dtcm_w_bid_in = dtcm_aw_pend_q ? dtcm_aw_id_q : S_AXI_AWID;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dtcm_busy_q           <= 1'b0;
            axi_r_cnt_q           <= 3'd0;
            axi_r_pending_q       <= 1'b0;
            axi_r_full_q          <= 1'b0;
            axi_w_cnt_q           <= 3'd0;
            axi_w_pending_q       <= 1'b0;
            axi_w_full_q          <= 1'b0;
            axi_w_need_data_cnt_q <= 3'd0;
            axi_w_need_data_q     <= 1'b0;
            axi_w_ahead_q         <= 1'b0;
            dtcm_r_cnt_q          <= 2'd0;
            dtcm_r_pending_q      <= 1'b0;
            dtcm_rid_q            <= {ID_WIDTH{1'b0}};
            dtcm_skid_cnt_q       <= 2'd0;
            dtcm_skid_valid_q     <= 1'b0;
            dtcm_skid_data0_q     <= {DATA_WIDTH{1'b0}};
            dtcm_skid_id0_q       <= {ID_WIDTH{1'b0}};
            dtcm_skid_data1_q     <= {DATA_WIDTH{1'b0}};
            dtcm_skid_id1_q       <= {ID_WIDTH{1'b0}};
            dtcm_aw_pend_q        <= 1'b0;
            dtcm_aw_addr_q        <= {`DTCM_ADDR_WIDTH{1'b0}};
            dtcm_aw_id_q          <= {ID_WIDTH{1'b0}};
            dtcm_b_cnt_q          <= 2'd0;
            dtcm_b_valid_q        <= 1'b0;
            dtcm_bid0_q           <= {ID_WIDTH{1'b0}};
            dtcm_bid1_q           <= {ID_WIDTH{1'b0}};
        end else begin
            dtcm_busy_q <= dtcm_busy_d;

            // 外部 AXI 读在途计数与 1-bit 非零/满标志
            case ({axi_ar_fire, axi_r_last_fire})
                2'b10: begin
                    axi_r_cnt_q     <= axi_r_cnt_q + 3'd1;
                    axi_r_pending_q <= 1'b1;
                    axi_r_full_q    <= (axi_r_cnt_q == 3'd6);
                end
                2'b01: begin
                    axi_r_cnt_q     <= axi_r_cnt_q - 3'd1;
                    axi_r_pending_q <= (axi_r_cnt_q != 3'd1);
                    axi_r_full_q    <= 1'b0;
                end
                default: begin
                    axi_r_cnt_q     <= axi_r_cnt_q;
                    axi_r_pending_q <= axi_r_pending_q;
                    axi_r_full_q    <= axi_r_full_q;
                end
            endcase

            // 外部 AXI 写在途计数与 1-bit 非零/满标志
            case ({axi_aw_fire, axi_b_fire})
                2'b10: begin
                    axi_w_cnt_q     <= axi_w_cnt_q + 3'd1;
                    axi_w_pending_q <= 1'b1;
                    axi_w_full_q    <= (axi_w_cnt_q == 3'd6);
                end
                2'b01: begin
                    axi_w_cnt_q     <= axi_w_cnt_q - 3'd1;
                    axi_w_pending_q <= (axi_w_cnt_q != 3'd1);
                    axi_w_full_q    <= 1'b0;
                end
                default: begin
                    axi_w_cnt_q     <= axi_w_cnt_q;
                    axi_w_pending_q <= axi_w_pending_q;
                    axi_w_full_q    <= axi_w_full_q;
                end
            endcase

            // 外部 AXI AW 与 WLAST 配对跟踪
            if (axi_aw_fire && !axi_w_last_fire) begin
                if (axi_w_ahead_q) begin
                    axi_w_ahead_q <= 1'b0;
                end else begin
                    axi_w_need_data_cnt_q <= axi_w_need_data_cnt_q + 3'd1;
                    axi_w_need_data_q     <= 1'b1;
                end
            end else if (!axi_aw_fire && axi_w_last_fire) begin
                if (axi_w_need_data_q) begin
                    axi_w_need_data_cnt_q <= axi_w_need_data_cnt_q - 3'd1;
                    axi_w_need_data_q     <= (axi_w_need_data_cnt_q != 3'd1);
                end else begin
                    axi_w_ahead_q <= 1'b1;
                end
            end

            // DTCM 读在途计数与 1-bit 非零标志
            case ({dtcm_r_fire, dtcm_r_retire})
                2'b10: begin
                    dtcm_r_cnt_q     <= dtcm_r_cnt_q + 2'd1;
                    dtcm_r_pending_q <= 1'b1;
                end
                2'b01: begin
                    dtcm_r_cnt_q     <= dtcm_r_cnt_q - 2'd1;
                    dtcm_r_pending_q <= (dtcm_r_cnt_q != 2'd1);
                end
                default: begin
                    dtcm_r_cnt_q     <= dtcm_r_cnt_q;
                    dtcm_r_pending_q <= dtcm_r_pending_q;
                end
            endcase

            if (dtcm_r_fire) begin
                dtcm_rid_q <= S_AXI_ARID;
            end

            // 2 项移位队头 DTCM 读响应 skid 队列
            case (dtcm_skid_cnt_q)
                2'd0: begin
                    if (dtcm_rvalid_i && !S_AXI_RREADY) begin
                        dtcm_skid_cnt_q   <= 2'd1;
                        dtcm_skid_valid_q <= 1'b1;
                        dtcm_skid_data0_q <= dtcm_rdata_i;
                        dtcm_skid_id0_q   <= dtcm_rid_q;
                    end
                end
                2'd1: begin
                    if (S_AXI_RREADY && dtcm_rvalid_i) begin
                        dtcm_skid_cnt_q   <= 2'd1;
                        dtcm_skid_valid_q <= 1'b1;
                        dtcm_skid_data0_q <= dtcm_rdata_i;
                        dtcm_skid_id0_q   <= dtcm_rid_q;
                    end else if (S_AXI_RREADY && !dtcm_rvalid_i) begin
                        dtcm_skid_cnt_q   <= 2'd0;
                        dtcm_skid_valid_q <= 1'b0;
                    end else if (!S_AXI_RREADY && dtcm_rvalid_i) begin
                        dtcm_skid_cnt_q   <= 2'd2;
                        dtcm_skid_valid_q <= 1'b1;
                        dtcm_skid_data1_q <= dtcm_rdata_i;
                        dtcm_skid_id1_q   <= dtcm_rid_q;
                    end
                end
                default: begin // 2'd2
                    if (S_AXI_RREADY) begin
                        dtcm_skid_data0_q <= dtcm_skid_data1_q;
                        dtcm_skid_id0_q   <= dtcm_skid_id1_q;
                        dtcm_skid_valid_q <= 1'b1;
                        if (dtcm_rvalid_i) begin
                            dtcm_skid_cnt_q   <= 2'd2;
                            dtcm_skid_data1_q <= dtcm_rdata_i;
                            dtcm_skid_id1_q   <= dtcm_rid_q;
                        end else begin
                            dtcm_skid_cnt_q   <= 2'd1;
                        end
                    end
                end
            endcase

            // DTCM 写地址缓存（仅 AW 先于 W 到达时置位）
            if (dtcm_aw_only_accept) begin
                dtcm_aw_pend_q <= 1'b1;
                dtcm_aw_addr_q <= S_AXI_AWADDR[`DTCM_ADDR_WIDTH-1:0];
                dtcm_aw_id_q   <= S_AXI_AWID;
            end else if (dtcm_w_from_pend_req && dtcm_gnt_i) begin
                dtcm_aw_pend_q <= 1'b0;
            end

            // 2 项移位队头 DTCM B 响应队列
            case (dtcm_b_cnt_q)
                2'd0: begin
                    if (dtcm_w_fire) begin
                        dtcm_b_cnt_q   <= 2'd1;
                        dtcm_b_valid_q <= 1'b1;
                        dtcm_bid0_q    <= dtcm_w_bid_in;
                    end
                end
                2'd1: begin
                    if (dtcm_w_fire && dtcm_b_retire) begin
                        dtcm_b_cnt_q   <= 2'd1;
                        dtcm_b_valid_q <= 1'b1;
                        dtcm_bid0_q    <= dtcm_w_bid_in;
                    end else if (dtcm_w_fire && !dtcm_b_retire) begin
                        dtcm_b_cnt_q   <= 2'd2;
                        dtcm_b_valid_q <= 1'b1;
                        dtcm_bid1_q    <= dtcm_w_bid_in;
                    end else if (!dtcm_w_fire && dtcm_b_retire) begin
                        dtcm_b_cnt_q   <= 2'd0;
                        dtcm_b_valid_q <= 1'b0;
                    end
                end
                default: begin // 2'd2
                    if (dtcm_b_retire) begin
                        dtcm_bid0_q    <= dtcm_bid1_q;
                        dtcm_b_valid_q <= 1'b1;
                        if (dtcm_w_fire) begin
                            dtcm_b_cnt_q <= 2'd2;
                            dtcm_bid1_q  <= dtcm_w_bid_in;
                        end else begin
                            dtcm_b_cnt_q <= 2'd1;
                        end
                    end
                end
            endcase
        end
    end

endmodule
