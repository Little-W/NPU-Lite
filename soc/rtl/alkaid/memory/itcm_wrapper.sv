/*
 The MIT License (MIT)

 Copyright © 2025 Yusen Wang @yusen.w@qq.com
 */

`include "config.svh"

// ============================================================================
// 模块名称：itcm_wrapper
// 功能说明：指令紧耦合存储器（ITCM）双通道封装模块
//   1. 内部例化伪双端口 RAM（ram_inst），便于测试平台直接访问 u_itcm.ram_inst.mem_r
//   2. RAM 写端口独占给 AXI4-Full 后门写通道（支持单拍与 INCR 突发、字节写掩码），不阻塞 IFU 取指
//   3. RAM 读端口在内核 IFU 直连读与 AXI4 后门读之间进行 2:1 仲裁：
//      默认 IFU 优先，同时配备 2-bit 防饥饿计数器，保证 AXI 后门读不会被持续饿死
//   4. IFU 读响应 itcm_rvalid_o 严格为 (itcm_req_i && itcm_gnt_o) 寄存一拍；
//      AXI 后门读将地址/计数推进后移至寄存态 axi_rd_issued_q 阶段，解耦 itcm_req_i 关键路径
// ============================================================================
module itcm_wrapper #(
    parameter int    ADDR_WIDTH         = `ITCM_ADDR_WIDTH,  // 字节地址宽度（默认 15 位 = 32 KB）
    parameter int    DATA_WIDTH         = `BUS_DATA_WIDTH,   // 数据位宽（32 或 64）
    parameter int    C_S_AXI_ID_WIDTH   = `BUS_ID_WIDTH,     // AXI4 事务 ID 位宽
    parameter int    C_S_AXI_ADDR_WIDTH = `BUS_ADDR_WIDTH,   // AXI4 地址位宽
    parameter bit    INIT_MEM           = 1'b0,              // 是否通过 $readmemh 初始化存储
    parameter string INIT_FILE          = "main_itcm.mem"    // 初始化镜像文件名
) (
    input  wire                              clk,            // 系统时钟
    input  wire                              rst_n,          // 低有效异步复位

    // ---------------- 内核 IFU 直连取指端口 ----------------
    input  wire                              itcm_req_i,     // IFU 读请求有效
    input  wire [ADDR_WIDTH-1:0]             itcm_addr_i,    // IFU 读字节地址
    output wire                              itcm_gnt_o,     // IFU 读请求授权
    output wire [DATA_WIDTH-1:0]             itcm_rdata_o,   // IFU 读返回数据（同步一拍）
    output wire                              itcm_rvalid_o,  // IFU 读数据有效（同步一拍）

    // ---------------- AXI4-Full 从端后门写通道 ----------------
    input  wire [C_S_AXI_ID_WIDTH-1:0]       S_AXI_AWID,     // 写地址 ID
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     S_AXI_AWADDR,   // 写起始字节地址
    input  wire [7:0]                        S_AXI_AWLEN,    // 写突发长度（拍数 - 1）
    input  wire [2:0]                        S_AXI_AWSIZE,   // 写单拍字节数编码
    input  wire [1:0]                        S_AXI_AWBURST,  // 写突发类型（支持 FIXED / INCR）
    input  wire                              S_AXI_AWVALID,  // 写地址有效
    output wire                              S_AXI_AWREADY,  // 写地址就绪

    input  wire [DATA_WIDTH-1:0]             S_AXI_WDATA,    // 写数据
    input  wire [(DATA_WIDTH/8)-1:0]         S_AXI_WSTRB,    // 写字节使能掩码
    input  wire                              S_AXI_WLAST,    // 写突发末拍标志
    input  wire                              S_AXI_WVALID,   // 写数据有效
    output wire                              S_AXI_WREADY,   // 写数据就绪

    output wire [C_S_AXI_ID_WIDTH-1:0]       S_AXI_BID,      // 写响应 ID
    output wire [1:0]                        S_AXI_BRESP,    // 写响应状态（固定 OKAY）
    output wire                              S_AXI_BVALID,   // 写响应有效
    input  wire                              S_AXI_BREADY,   // 写响应就绪

    // ---------------- AXI4-Full 从端后门读通道 ----------------
    input  wire [C_S_AXI_ID_WIDTH-1:0]       S_AXI_ARID,     // 读地址 ID
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     S_AXI_ARADDR,   // 读起始字节地址
    input  wire [7:0]                        S_AXI_ARLEN,    // 读突发长度（拍数 - 1）
    input  wire [2:0]                        S_AXI_ARSIZE,   // 读单拍字节数编码
    input  wire [1:0]                        S_AXI_ARBURST,  // 读突发类型（支持 FIXED / INCR）
    input  wire                              S_AXI_ARVALID,  // 读地址有效
    output wire                              S_AXI_ARREADY,  // 读地址就绪

    output wire [C_S_AXI_ID_WIDTH-1:0]       S_AXI_RID,      // 读数据 ID
    output wire [DATA_WIDTH-1:0]             S_AXI_RDATA,    // 读返回数据
    output wire [1:0]                        S_AXI_RRESP,    // 读响应状态（固定 OKAY）
    output wire                              S_AXI_RLAST,    // 读突发末拍标志
    output wire                              S_AXI_RVALID,   // 读数据有效
    input  wire                              S_AXI_RREADY    // 读数据就绪
);

    localparam int STRB_WIDTH = DATA_WIDTH / 8;
    localparam logic [1:0] AXI_RESP_OKAY   = 2'b00;
    localparam logic [1:0] AXI_BURST_FIXED = 2'b00;
    localparam logic [ADDR_WIDTH-1:0] ADDR_ONE = {{(ADDR_WIDTH - 1){1'b0}}, 1'b1};

    // ========================================================================
    // 1. AXI4 后门写通道状态机（独占 RAM 写端口，完全不阻塞 IFU 读）
    // ========================================================================
    typedef enum logic [1:0] {
        W_IDLE = 2'd0,
        W_DATA = 2'd1,
        W_RESP = 2'd2
    } w_state_t;

    w_state_t                        w_state_q;
    logic [C_S_AXI_ID_WIDTH-1:0]     aw_id_q;
    logic [ADDR_WIDTH-1:0]           aw_addr_q;
    logic [7:0]                      aw_len_q;
    logic [3:0]                      aw_step_q;
    logic [1:0]                      aw_burst_q;
    logic [7:0]                      w_beat_cnt_q;
    // 两段进位选择低 8 位和，缩短写突发地址递增进位链
    wire  [8:0]                      aw_addr_lo_sum = {1'b0, aw_addr_q[7:0]} + {5'd0, aw_step_q};

    logic                            aw_ready_comb;
    logic                            w_ready_comb;
    logic                            b_valid_comb;
    logic                            ram_we;
    logic [STRB_WIDTH-1:0]           ram_we_mask;
    logic [ADDR_WIDTH-1:0]           ram_waddr;
    logic [DATA_WIDTH-1:0]           ram_wdata;

    assign aw_ready_comb = (w_state_q == W_IDLE);
    assign w_ready_comb  = (w_state_q == W_DATA);
    assign b_valid_comb  = (w_state_q == W_RESP);

    assign ram_we      = (w_state_q == W_DATA) && S_AXI_WVALID;
    assign ram_we_mask = S_AXI_WSTRB;
    assign ram_waddr   = aw_addr_q;
    assign ram_wdata   = S_AXI_WDATA;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_state_q    <= W_IDLE;
            aw_id_q      <= '0;
            aw_addr_q    <= '0;
            aw_len_q     <= 8'd0;
            aw_step_q    <= 4'd0;
            aw_burst_q   <= 2'd0;
            w_beat_cnt_q <= 8'd0;
        end else begin
            case (w_state_q)
                W_IDLE: begin
                    if (S_AXI_AWVALID) begin
                        aw_id_q      <= S_AXI_AWID;
                        aw_addr_q    <= S_AXI_AWADDR[ADDR_WIDTH-1:0];
                        aw_len_q     <= S_AXI_AWLEN;
                        aw_step_q    <= (4'd1 << S_AXI_AWSIZE[1:0]);
                        aw_burst_q   <= S_AXI_AWBURST;
                        w_beat_cnt_q <= 8'd0;
                        w_state_q    <= W_DATA;
                    end
                end

                W_DATA: begin
                    if (S_AXI_WVALID) begin
                        if (S_AXI_WLAST || (w_beat_cnt_q == aw_len_q)) begin
                            w_state_q <= W_RESP;
                        end else begin
                            w_beat_cnt_q <= w_beat_cnt_q + 8'd1;
                            if (aw_burst_q != AXI_BURST_FIXED) begin
                                aw_addr_q <= {
                                    (aw_addr_lo_sum[8] ? (aw_addr_q[ADDR_WIDTH-1:8] + {{(ADDR_WIDTH-9){1'b0}}, 1'b1})
                                                       : aw_addr_q[ADDR_WIDTH-1:8]),
                                    aw_addr_lo_sum[7:0]
                                };
                            end
                        end
                    end
                end

                W_RESP: begin
                    if (S_AXI_BREADY) begin
                        w_state_q <= W_IDLE;
                    end
                end

                default: begin
                    w_state_q <= W_IDLE;
                end
            endcase
        end
    end

    assign S_AXI_AWREADY = aw_ready_comb;
    assign S_AXI_WREADY  = w_ready_comb;
    assign S_AXI_BID     = aw_id_q;
    assign S_AXI_BRESP   = AXI_RESP_OKAY;
    assign S_AXI_BVALID  = b_valid_comb;

    // ========================================================================
    // 2. 读端口 2:1 仲裁与 AXI4 后门读通道（含防饥饿计数与 1 项输出保持寄存器）
    // ========================================================================
    typedef enum logic [0:0] {
        R_IDLE   = 1'b0,
        R_ACTIVE = 1'b1
    } r_state_t;

    r_state_t                        r_state_q;
    logic [C_S_AXI_ID_WIDTH-1:0]     ar_id_q;
    logic [ADDR_WIDTH-1:0]           ar_addr_q;
    logic [7:0]                      ar_len_q;
    logic [3:0]                      ar_step_q;
    logic [1:0]                      ar_burst_q;
    logic [7:0]                      ar_beat_cnt_q;
    // 两段进位选择低 8 位和，缩短读突发地址递增进位链
    wire  [8:0]                      ar_addr_lo_sum = {1'b0, ar_addr_q[7:0]} + {5'd0, ar_step_q};

    // 防饥饿计数：当 AXI 等待读且 IFU 占用读端口时递增，达到阈值后强制让出 1 拍给 AXI
    logic [1:0]                      axi_rd_wait_cnt_q;

    // AXI 读请求待发标志、已发流水标志与 1 项输出保持寄存器
    logic                            axi_rd_want_q;
    logic                            axi_rd_issued_q;
    logic                            r_hold_valid_q;
    logic [DATA_WIDTH-1:0]           r_hold_data_q;
    logic                            r_hold_last_q;

    // IFU 读响应寄存
    logic                            itcm_rvalid_q;

    logic                            ar_ready_comb;
    logic                            axi_rd_ready;
    logic                            axi_rd_force;
    logic                            axi_rd_grant;
    logic                            itcm_gnt_comb;
    logic [ADDR_WIDTH-1:0]           ram_raddr;
    wire  [DATA_WIDTH-1:0]           ram_rdata;

    assign ar_ready_comb = (r_state_q == R_IDLE);
    assign axi_rd_ready  = axi_rd_want_q && !axi_rd_issued_q;
    assign axi_rd_force  = (axi_rd_wait_cnt_q >= 2'd2);
    assign axi_rd_grant  = axi_rd_ready && (!itcm_req_i || axi_rd_force);
    assign itcm_gnt_comb = !(axi_rd_ready && axi_rd_force);
    assign ram_raddr     = axi_rd_grant ? ar_addr_q : itcm_addr_i;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_state_q         <= R_IDLE;
            ar_id_q           <= '0;
            ar_addr_q         <= '0;
            ar_len_q          <= 8'd0;
            ar_step_q         <= 4'd0;
            ar_burst_q        <= 2'd0;
            ar_beat_cnt_q     <= 8'd0;
            axi_rd_wait_cnt_q <= 2'd0;
            axi_rd_want_q     <= 1'b0;
            axi_rd_issued_q   <= 1'b0;
            r_hold_valid_q    <= 1'b0;
            r_hold_data_q     <= '0;
            r_hold_last_q     <= 1'b0;
            itcm_rvalid_q     <= 1'b0;
        end else begin
            // IFU 读有效严格为授权请求寄存一拍
            itcm_rvalid_q <= itcm_req_i && itcm_gnt_comb;

            // 单比特记录本拍 AXI 读是否发出，解耦 itcm_req_i 到多比特地址/计数寄存器 CE
            axi_rd_issued_q <= axi_rd_grant;

            // 下一拍（axi_rd_issued_q 为寄存态）捕获 RAM 返回数据并推进突发地址与拍计数
            if (axi_rd_issued_q) begin
                axi_rd_want_q  <= 1'b0;
                r_hold_valid_q <= 1'b1;
                r_hold_data_q  <= ram_rdata;
                r_hold_last_q  <= (ar_beat_cnt_q == ar_len_q);
                if (ar_beat_cnt_q != ar_len_q) begin
                    ar_beat_cnt_q <= ar_beat_cnt_q + 8'd1;
                    if (ar_burst_q != AXI_BURST_FIXED) begin
                        ar_addr_q <= {
                            (ar_addr_lo_sum[8] ? (ar_addr_q[ADDR_WIDTH-1:8] + {{(ADDR_WIDTH-9){1'b0}}, 1'b1})
                                               : ar_addr_q[ADDR_WIDTH-1:8]),
                            ar_addr_lo_sum[7:0]
                        };
                    end
                end
            end else if (r_hold_valid_q && S_AXI_RREADY) begin
                r_hold_valid_q <= 1'b0;
                if (!r_hold_last_q) begin
                    axi_rd_want_q <= 1'b1;
                end
            end

            // 防饥饿计数器更新
            if (axi_rd_issued_q || !axi_rd_want_q) begin
                axi_rd_wait_cnt_q <= 2'd0;
            end else if (itcm_req_i && !axi_rd_force) begin
                axi_rd_wait_cnt_q <= axi_rd_wait_cnt_q + 2'd1;
            end

            // AXI 读通道主状态机（与 itcm_req_i 完全解耦）
            case (r_state_q)
                R_IDLE: begin
                    if (S_AXI_ARVALID) begin
                        ar_id_q       <= S_AXI_ARID;
                        ar_addr_q     <= S_AXI_ARADDR[ADDR_WIDTH-1:0];
                        ar_len_q      <= S_AXI_ARLEN;
                        ar_step_q     <= (4'd1 << S_AXI_ARSIZE[1:0]);
                        ar_burst_q    <= S_AXI_ARBURST;
                        ar_beat_cnt_q <= 8'd0;
                        axi_rd_want_q <= 1'b1;
                        r_state_q     <= R_ACTIVE;
                    end
                end

                R_ACTIVE: begin
                    // 末拍数据被 AXI 主端握手接收后返回空闲态
                    if (r_hold_valid_q && S_AXI_RREADY && r_hold_last_q) begin
                        r_state_q <= R_IDLE;
                    end
                end

                default: begin
                    r_state_q <= R_IDLE;
                end
            endcase
        end
    end

    assign itcm_gnt_o    = itcm_gnt_comb;
    assign itcm_rdata_o  = ram_rdata;
    assign itcm_rvalid_o = itcm_rvalid_q;

    assign S_AXI_ARREADY = ar_ready_comb;
    assign S_AXI_RID     = ar_id_q;
    assign S_AXI_RDATA   = r_hold_data_q;
    assign S_AXI_RRESP   = AXI_RESP_OKAY;
    assign S_AXI_RLAST   = r_hold_last_q;
    assign S_AXI_RVALID  = r_hold_valid_q;

    // ========================================================================
    // 3. 伪双端口存储体例化（gnrl_ram_pseudo_dual 内部自动按字节地址换算字索引）
    // ========================================================================
    gnrl_ram_pseudo_dual #(
        .ADDR_WIDTH (ADDR_WIDTH),
        .DATA_WIDTH (DATA_WIDTH),
        .INIT_MEM   (INIT_MEM),
        .INIT_FILE  (INIT_FILE)
    ) ram_inst (
        .clk       (clk),
        .rst_n     (rst_n),
        .we_i      (ram_we),
        .we_mask_i (ram_we_mask),
        .waddr_i   (ram_waddr),
        .data_i    (ram_wdata),
        .raddr_i   (ram_raddr),
        .data_o    (ram_rdata)
    );

endmodule
