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

// IFU ITCM/AXI 路由模块（零气泡 2-deep 时序优化版）
// 功能：
//   1. 位于 u_ifu_axi_master 与外部 M0 AXI 总线之间，根据取指地址将请求分流至
//      单周期零气泡 ITCM 直连读口或外部 AXI4-Full 读通道；
//   2. 严格维护跨通路保序（ITCM 与 AXI 在途请求互斥），防止跨边界响应乱序；
//   3. 内置 2 项移位队头 ITCM 响应 skid 队列，使 itcm_can_issue 成为纯寄存器判定
//      （完全解耦 S_AXI_RREADY -> S_AXI_ARREADY/itcm_req_o 组合路径，并消除背压恢复气泡）。
module ifu_tcm_router #(
    parameter int ID_WIDTH   = `BUS_ID_WIDTH,    // AXI 事务 ID 位宽
    parameter int ADDR_WIDTH = `INST_ADDR_WIDTH, // AXI 地址总线位宽
    parameter int DATA_WIDTH = `BUS_DATA_WIDTH   // AXI 数据总线位宽
) (
    input  wire                        clk,
    input  wire                        rst_n,

    // 上游 AXI4-Full 读通道（连接 u_ifu_axi_master）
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

    // 下游 AXI4-Full 读通道（连接外部系统总线）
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

    // ITCM 直连只读端口
    output wire                        itcm_req_o,    // ITCM 读请求有效
    output wire [`ITCM_ADDR_WIDTH-1:0] itcm_addr_o,   // ITCM 局部字节地址
    input  wire                        itcm_gnt_i,    // ITCM 读请求授权
    input  wire [DATA_WIDTH-1:0]       itcm_rdata_i,  // ITCM 读返回数据
    input  wire                        itcm_rvalid_i  // ITCM 读返回有效
);

    localparam logic [ADDR_WIDTH-1:0] ITCM_BASE_PADDED = ADDR_WIDTH'(`ITCM_BASE_ADDR);

    // 地址译码：命中 ITCM 地址窗口则走直连通路
    logic hit_itcm;
    assign hit_itcm = (S_AXI_ARADDR[ADDR_WIDTH-1:`ITCM_ADDR_WIDTH] ==
                       ITCM_BASE_PADDED[ADDR_WIDTH-1:`ITCM_ADDR_WIDTH]);

    // 在途计数、预寄存发射/有效标志与 2 项移位队头 ITCM 响应队列
    logic [2:0]            axi_inflight_cnt_q;
    logic [1:0]            itcm_inflight_cnt_q;
    logic                  itcm_can_issue_q;      // 预寄存 (axi_inflight_cnt_q == 3'd0) && !itcm_inflight_cnt_q[1]
    logic                  axi_can_issue_q;       // 预寄存 (itcm_inflight_cnt_q == 2'd0) && (axi_inflight_cnt_q != 3'd7)
    logic                  axi_r_pending_q;       // 预寄存 (axi_inflight_cnt_q != 3'd0)
    logic                  itcm_skid_valid_q;     // 预寄存 (itcm_skid_cnt_q != 2'd0)
    logic [ID_WIDTH-1:0]   itcm_req_id_q;
    logic [1:0]            itcm_skid_cnt_q;
    logic [DATA_WIDTH-1:0] itcm_skid_data0_q;
    logic [ID_WIDTH-1:0]   itcm_skid_id0_q;
    logic [DATA_WIDTH-1:0] itcm_skid_data1_q;
    logic [ID_WIDTH-1:0]   itcm_skid_id1_q;

    // 跨通路互斥与纯寄存器发射判定（不依赖 S_AXI_RREADY，支持最多 2 笔 ITCM 在途）
    logic itcm_skid_has_data;
    logic itcm_can_issue;
    logic axi_can_issue;
    logic itcm_req_comb;
    logic itcm_fire;
    logic axi_ar_valid_comb;
    logic axi_ar_fire;
    logic resp_from_itcm;
    logic itcm_r_retire;
    logic axi_r_last_fire;

    assign itcm_skid_has_data = itcm_skid_valid_q;

    // 单 bit 预寄存判定：无 AXI 在途且 ITCM 总在途数 < 2 时即可零气泡发射
    assign itcm_can_issue = itcm_can_issue_q;

    // 单 bit 预寄存判定：无 ITCM 在途且 AXI 未满时允许发射外部 AXI 请求
    assign axi_can_issue  = axi_can_issue_q;

    // 下游请求驱动
    assign itcm_req_comb     = S_AXI_ARVALID && hit_itcm && itcm_can_issue;
    assign itcm_fire         = itcm_req_comb && itcm_gnt_i;
    assign axi_ar_valid_comb = S_AXI_ARVALID && !hit_itcm && axi_can_issue;
    assign axi_ar_fire       = axi_ar_valid_comb && M_AXI_ARREADY;

    // 读响应来源判定与握手事件
    assign resp_from_itcm  = itcm_skid_has_data || itcm_rvalid_i;
    assign itcm_r_retire   = resp_from_itcm && S_AXI_RREADY;
    assign axi_r_last_fire = !resp_from_itcm && axi_r_pending_q &&
                             M_AXI_RVALID && S_AXI_RREADY && M_AXI_RLAST;

    // 上游/下游输出信号（统一由内部 logic 连续赋值驱动 output wire）
    logic                        s_arready_comb;
    logic [ID_WIDTH-1:0]         s_rid_comb;
    logic [DATA_WIDTH-1:0]       s_rdata_comb;
    logic [1:0]                  s_rresp_comb;
    logic                        s_rlast_comb;
    logic                        s_rvalid_comb;
    logic                        m_rready_comb;

    assign s_arready_comb = hit_itcm ? (itcm_can_issue_q && itcm_gnt_i) :
                                       (axi_can_issue_q && M_AXI_ARREADY);

    assign s_rvalid_comb = resp_from_itcm || (axi_r_pending_q && M_AXI_RVALID);
    assign s_rdata_comb  = itcm_skid_has_data ? itcm_skid_data0_q :
                           itcm_rvalid_i      ? itcm_rdata_i      : M_AXI_RDATA;
    assign s_rid_comb    = itcm_skid_has_data ? itcm_skid_id0_q   :
                           itcm_rvalid_i      ? itcm_req_id_q     : M_AXI_RID;
    assign s_rresp_comb  = resp_from_itcm ? 2'b00 : M_AXI_RRESP;
    assign s_rlast_comb  = resp_from_itcm ? 1'b1  : M_AXI_RLAST;
    assign m_rready_comb = resp_from_itcm ? 1'b0  : S_AXI_RREADY;

    assign S_AXI_ARREADY = s_arready_comb;
    assign S_AXI_RID     = s_rid_comb;
    assign S_AXI_RDATA   = s_rdata_comb;
    assign S_AXI_RRESP   = s_rresp_comb;
    assign S_AXI_RLAST   = s_rlast_comb;
    assign S_AXI_RVALID  = s_rvalid_comb;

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

    assign itcm_req_o    = itcm_req_comb;
    assign itcm_addr_o   = S_AXI_ARADDR[`ITCM_ADDR_WIDTH-1:0];

    // 次态计数器组合计算，用于同步预寄存 1-bit 发射允许与非零标志（覆盖同拍推入+弹出）
    logic [2:0] axi_inflight_cnt_next;
    logic [1:0] itcm_inflight_cnt_next;

    always_comb begin
        case ({axi_ar_fire, axi_r_last_fire})
            2'b10:   axi_inflight_cnt_next = axi_inflight_cnt_q + 3'd1;
            2'b01:   axi_inflight_cnt_next = axi_inflight_cnt_q - 3'd1;
            default: axi_inflight_cnt_next = axi_inflight_cnt_q;
        endcase

        case ({itcm_fire, itcm_r_retire})
            2'b10:   itcm_inflight_cnt_next = itcm_inflight_cnt_q + 2'd1;
            2'b01:   itcm_inflight_cnt_next = itcm_inflight_cnt_q - 2'd1;
            default: itcm_inflight_cnt_next = itcm_inflight_cnt_q;
        endcase
    end

    // 时序状态更新：在途计数器、预寄存标志、ITCM 事务 ID 锁存与 2 项移位队头 skid 队列
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            axi_inflight_cnt_q  <= 3'd0;
            itcm_inflight_cnt_q <= 2'd0;
            itcm_can_issue_q    <= 1'b1;
            axi_can_issue_q     <= 1'b1;
            axi_r_pending_q     <= 1'b0;
            itcm_skid_valid_q   <= 1'b0;
            itcm_req_id_q       <= {ID_WIDTH{1'b0}};
            itcm_skid_cnt_q     <= 2'd0;
            itcm_skid_data0_q   <= {DATA_WIDTH{1'b0}};
            itcm_skid_id0_q     <= {ID_WIDTH{1'b0}};
            itcm_skid_data1_q   <= {DATA_WIDTH{1'b0}};
            itcm_skid_id1_q     <= {ID_WIDTH{1'b0}};
        end else begin
            // 外部 AXI 与 ITCM 在途读请求计数及 1-bit 预寄存标志更新
            axi_inflight_cnt_q  <= axi_inflight_cnt_next;
            itcm_inflight_cnt_q <= itcm_inflight_cnt_next;
            itcm_can_issue_q    <= (axi_inflight_cnt_next == 3'd0) && !itcm_inflight_cnt_next[1];
            axi_can_issue_q     <= (itcm_inflight_cnt_next == 2'd0) && (axi_inflight_cnt_next != 3'd7);
            axi_r_pending_q     <= (axi_inflight_cnt_next != 3'd0);

            // ITCM 请求握手时锁存 ARID，供下一拍返回时匹配 RID
            if (itcm_fire) begin
                itcm_req_id_q <= S_AXI_ARID;
            end

            // 2 项移位队头 skid 队列维护：始终保证最老未消费数据位于 slot0
            case (itcm_skid_cnt_q)
                2'd0: begin
                    if (itcm_rvalid_i && !S_AXI_RREADY) begin
                        itcm_skid_cnt_q   <= 2'd1;
                        itcm_skid_valid_q <= 1'b1;
                        itcm_skid_data0_q <= itcm_rdata_i;
                        itcm_skid_id0_q   <= itcm_req_id_q;
                    end
                end
                2'd1: begin
                    if (S_AXI_RREADY && itcm_rvalid_i) begin
                        // 队头 slot0 退休，同时新返回数据补入 slot0
                        itcm_skid_cnt_q   <= 2'd1;
                        itcm_skid_valid_q <= 1'b1;
                        itcm_skid_data0_q <= itcm_rdata_i;
                        itcm_skid_id0_q   <= itcm_req_id_q;
                    end else if (S_AXI_RREADY && !itcm_rvalid_i) begin
                        itcm_skid_cnt_q   <= 2'd0;
                        itcm_skid_valid_q <= 1'b0;
                    end else if (!S_AXI_RREADY && itcm_rvalid_i) begin
                        // 背压期间新返回数据入队至 slot1
                        itcm_skid_cnt_q   <= 2'd2;
                        itcm_skid_valid_q <= 1'b1;
                        itcm_skid_data1_q <= itcm_rdata_i;
                        itcm_skid_id1_q   <= itcm_req_id_q;
                    end
                end
                default: begin // 2'd2
                    if (S_AXI_RREADY) begin
                        // 队头退休，slot1 上移至 slot0
                        itcm_skid_data0_q <= itcm_skid_data1_q;
                        itcm_skid_id0_q   <= itcm_skid_id1_q;
                        itcm_skid_valid_q <= 1'b1;
                        if (itcm_rvalid_i) begin
                            itcm_skid_cnt_q   <= 2'd2;
                            itcm_skid_data1_q <= itcm_rdata_i;
                            itcm_skid_id1_q   <= itcm_req_id_q;
                        end else begin
                            itcm_skid_cnt_q   <= 2'd1;
                        end
                    end
                end
            endcase
        end
    end

endmodule
