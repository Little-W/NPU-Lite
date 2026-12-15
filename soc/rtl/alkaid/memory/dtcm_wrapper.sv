/*
 The MIT License (MIT)

 Copyright © 2025 Yusen Wang @yusen.w@qq.com
 */

`include "config.svh"

// ============================================================================
// 模块名称：dtcm_wrapper
// 功能说明：数据紧耦合存储器（DTCM）双通道封装模块
//   1. 内部例化伪双端口 RAM（ram_inst），便于测试平台直接访问 u_dtcm.ram_inst.mem_r
//   2. 内核 LSU 直连读写端口拥有绝对优先级（dtcm_gnt_o 恒为 1'b1）：
//      仅在 !dtcm_re_i 时响应 AXI 后门读，仅在 !dtcm_we_i 时响应 AXI 后门写（通过 WREADY 反压）
//   3. 支持内核 LSU 同拍同字 RAW 旁路：当 dtcm_we_i 且读写字地址相同时，
//      寄存写掩码与写数据并在下一拍按字节合入 dtcm_rdata_o，保证直连读与投机提前读均获取最新写入字节
//   4. 读端口默认投机指向 dtcm_raddr_i，仅在 axi_rd_grant 有效时切至 ar_addr_q，
//      并通过纯寄存器输出 dtcm_axi_rd_busy_o（axi_rd_want_q）在 AXI 后门读期间抑制核内提前读；
//      dtcm_rvalid_o 严格为 dtcm_re_i 寄存一拍，AXI 读地址/计数推进位于寄存态 axi_rd_issued_q 阶段
// ============================================================================
module dtcm_wrapper #(
    parameter int    ADDR_WIDTH         = `DTCM_ADDR_WIDTH,  // 字节地址宽度（默认 16 位 = 64 KB）
    parameter int    DATA_WIDTH         = `BUS_DATA_WIDTH,   // 数据位宽（32 或 64）
    parameter int    C_S_AXI_ID_WIDTH   = `BUS_ID_WIDTH,     // AXI4 事务 ID 位宽
    parameter int    C_S_AXI_ADDR_WIDTH = `BUS_ADDR_WIDTH,   // AXI4 地址位宽
    parameter bit    INIT_MEM           = 1'b0,              // 是否通过 $readmemh 初始化存储
    parameter string INIT_FILE          = "main_dtcm.mem"    // 初始化镜像文件名
) (
    input  wire                              clk,            // 系统时钟
    input  wire                              rst_n,          // 低有效异步复位

    // ---------------- 内核 LSU 直连读写端口 ----------------
    input  wire                              dtcm_re_i,      // LSU 读使能
    input  wire [ADDR_WIDTH-1:0]             dtcm_raddr_i,   // LSU 读字节地址
    output wire [DATA_WIDTH-1:0]             dtcm_rdata_o,   // LSU 读返回数据（含同拍 RAW 旁路）
    output wire                              dtcm_rvalid_o,  // LSU 读数据有效（同步一拍）
    input  wire                              dtcm_we_i,      // LSU 写使能
    input  wire [(DATA_WIDTH/8)-1:0]         dtcm_wstrb_i,   // LSU 写字节掩码
    input  wire [ADDR_WIDTH-1:0]             dtcm_waddr_i,   // LSU 写字节地址
    input  wire [DATA_WIDTH-1:0]             dtcm_wdata_i,   // LSU 写数据
    output wire                              dtcm_gnt_o,     // LSU 授权信号（恒为 1'b1）
    output wire                              dtcm_axi_rd_busy_o, // AXI 后门读待发标志（纯寄存器输出）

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
    localparam int ADDR_LSB   = $clog2(STRB_WIDTH);
    localparam logic [1:0] AXI_RESP_OKAY   = 2'b00;
    localparam logic [1:0] AXI_BURST_FIXED = 2'b00;
    localparam logic [ADDR_WIDTH-1:0] ADDR_ONE = {{(ADDR_WIDTH - 1){1'b0}}, 1'b1};

    // 内核 LSU 始终享有绝对优先级
    assign dtcm_gnt_o = 1'b1;

    // ========================================================================
    // 1. 写端口仲裁（LSU 绝对优先）与 AXI4 后门写状态机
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
    logic                            axi_w_fire;
    logic                            ram_we;
    logic [STRB_WIDTH-1:0]           ram_we_mask;
    logic [ADDR_WIDTH-1:0]           ram_waddr;
    logic [DATA_WIDTH-1:0]           ram_wdata;

    assign aw_ready_comb = (w_state_q == W_IDLE);
    // LSU 写使能有效时通过 WREADY 对 AXI 后门写施加反压
    assign w_ready_comb  = (w_state_q == W_DATA) && !dtcm_we_i;
    assign b_valid_comb  = (w_state_q == W_RESP);
    assign axi_w_fire    = w_ready_comb && S_AXI_WVALID;

    assign ram_we      = dtcm_we_i || axi_w_fire;
    assign ram_we_mask = dtcm_we_i ? dtcm_wstrb_i : S_AXI_WSTRB;
    assign ram_waddr   = dtcm_we_i ? dtcm_waddr_i : aw_addr_q;
    assign ram_wdata   = dtcm_we_i ? dtcm_wdata_i : S_AXI_WDATA;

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
                    if (axi_w_fire) begin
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
    // 2. 读端口仲裁（LSU 绝对优先）、LSU 同拍 RAW 旁路与 AXI4 后门读状态机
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

    // AXI 读请求待发标志、已发流水标志与 1 项输出保持寄存器
    logic                            axi_rd_want_q;
    logic                            axi_rd_issued_q;
    logic                            r_hold_valid_q;
    logic [DATA_WIDTH-1:0]           r_hold_data_q;
    logic                            r_hold_last_q;

    // 内核 LSU 读有效与同拍同字 RAW 旁路寄存器
    logic                            dtcm_rvalid_q;
    logic                            raw_hit_q;
    logic [STRB_WIDTH-1:0]           raw_wstrb_q;
    logic [DATA_WIDTH-1:0]           raw_wdata_q;

    logic                            ar_ready_comb;
    logic                            axi_rd_grant;
    logic [ADDR_WIDTH-1:0]           ram_raddr;
    wire  [DATA_WIDTH-1:0]           ram_rdata;

    logic [ADDR_WIDTH-ADDR_LSB-1:0]  core_rword;
    logic [ADDR_WIDTH-ADDR_LSB-1:0]  core_wword;
    logic                            raw_hit_d;
    logic [DATA_WIDTH-1:0]           dtcm_rdata_mux;

    assign core_rword    = dtcm_raddr_i[ADDR_WIDTH-1:ADDR_LSB];
    assign core_wword    = dtcm_waddr_i[ADDR_WIDTH-1:ADDR_LSB];
    // 只要同拍写使能有效且读写字地址匹配即触发 RAW 旁路，解耦对 dtcm_re_i 的依赖
    assign raw_hit_d     = dtcm_we_i && (core_rword == core_wword);

    assign ar_ready_comb = (r_state_q == R_IDLE);
    // 仅当 AXI 有待发拍、上一拍未发出且 LSU 不读时授权 AXI 读
    assign axi_rd_grant  = axi_rd_want_q && !axi_rd_issued_q && !dtcm_re_i;
    // 默认投机读内核地址，仅在 AXI 获授权拍切换至 ar_addr_q，彻底移除提前读使能对 BRAM 地址的依赖
    assign ram_raddr     = axi_rd_grant ? ar_addr_q : dtcm_raddr_i;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r_state_q       <= R_IDLE;
            ar_id_q         <= '0;
            ar_addr_q       <= '0;
            ar_len_q        <= 8'd0;
            ar_step_q       <= 4'd0;
            ar_burst_q      <= 2'd0;
            ar_beat_cnt_q   <= 8'd0;
            axi_rd_want_q   <= 1'b0;
            axi_rd_issued_q <= 1'b0;
            r_hold_valid_q  <= 1'b0;
            r_hold_data_q   <= '0;
            r_hold_last_q   <= 1'b0;
            dtcm_rvalid_q   <= 1'b0;
            raw_hit_q       <= 1'b0;
            raw_wstrb_q     <= '0;
            raw_wdata_q     <= '0;
        end else begin
            // LSU 读有效严格为 dtcm_re_i 寄存一拍，同时锁存同拍同字 RAW 旁路信息
            dtcm_rvalid_q <= dtcm_re_i;
            raw_hit_q     <= raw_hit_d;
            raw_wstrb_q   <= dtcm_wstrb_i;
            raw_wdata_q   <= dtcm_wdata_i;

            // 单比特记录本拍 AXI 读是否发出，避免 dtcm_re_i 进入多比特地址/计数寄存器 CE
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

            // AXI 读通道主状态机（与 dtcm_re_i 完全解耦）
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

    // 按字节执行同拍 RAW 旁路选择：命中的写入字节直接取自 raw_wdata_q
    always_comb begin
        for (int b = 0; b < STRB_WIDTH; b++) begin
            if (raw_hit_q && raw_wstrb_q[b]) begin
                dtcm_rdata_mux[b*8 +: 8] = raw_wdata_q[b*8 +: 8];
            end else begin
                dtcm_rdata_mux[b*8 +: 8] = ram_rdata[b*8 +: 8];
            end
        end
    end

    assign dtcm_rdata_o       = dtcm_rdata_mux;
    assign dtcm_rvalid_o      = dtcm_rvalid_q;
    assign dtcm_axi_rd_busy_o = axi_rd_want_q;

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
