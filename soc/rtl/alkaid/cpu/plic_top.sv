`timescale 1 ns / 1 ps
`include "defines.svh"

// PLIC 顶层连接 AXI4-Full 寄存器接口和中断汇聚逻辑
module plic_top #(
    parameter integer C_S_AXI_ID_WIDTH   = 2,
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_S_AXI_ADDR_WIDTH = 16
) (
    input  wire                                S_AXI_ACLK,
    input  wire                                S_AXI_ARESETN,
    input  wire [C_S_AXI_ID_WIDTH-1 : 0]       S_AXI_AWID,
    input  wire [    C_S_AXI_ADDR_WIDTH-1 : 0] S_AXI_AWADDR,
    input  wire [                       7 : 0] S_AXI_AWLEN,
    input  wire [                       2 : 0] S_AXI_AWSIZE,
    input  wire [                       1 : 0] S_AXI_AWBURST,
    input  wire                                S_AXI_AWLOCK,
    input  wire [                       3 : 0] S_AXI_AWCACHE,
    input  wire [                       2 : 0] S_AXI_AWPROT,
    input  wire [                       3 : 0] S_AXI_AWQOS,
    input  wire                                S_AXI_AWVALID,
    output wire                                S_AXI_AWREADY,
    input  wire [    C_S_AXI_DATA_WIDTH-1 : 0] S_AXI_WDATA,
    input  wire [(C_S_AXI_DATA_WIDTH/8)-1 : 0] S_AXI_WSTRB,
    input  wire                                S_AXI_WLAST,
    input  wire                                S_AXI_WVALID,
    output wire                                S_AXI_WREADY,
    output wire [C_S_AXI_ID_WIDTH-1 : 0]       S_AXI_BID,
    output wire [                       1 : 0] S_AXI_BRESP,
    output wire                                S_AXI_BVALID,
    input  wire                                S_AXI_BREADY,
    input  wire [C_S_AXI_ID_WIDTH-1 : 0]       S_AXI_ARID,
    input  wire [    C_S_AXI_ADDR_WIDTH-1 : 0] S_AXI_ARADDR,
    input  wire [                       7 : 0] S_AXI_ARLEN,
    input  wire [                       2 : 0] S_AXI_ARSIZE,
    input  wire [                       1 : 0] S_AXI_ARBURST,
    input  wire                                S_AXI_ARLOCK,
    input  wire [                       3 : 0] S_AXI_ARCACHE,
    input  wire [                       2 : 0] S_AXI_ARPROT,
    input  wire [                       3 : 0] S_AXI_ARQOS,
    input  wire                                S_AXI_ARVALID,
    output wire                                S_AXI_ARREADY,
    output wire [C_S_AXI_ID_WIDTH-1 : 0]       S_AXI_RID,
    output wire [    C_S_AXI_DATA_WIDTH-1 : 0] S_AXI_RDATA,
    output wire [                       1 : 0] S_AXI_RRESP,
    output wire                                S_AXI_RLAST,
    output wire                                S_AXI_RVALID,
    input  wire                                S_AXI_RREADY,
    // 外部中断源输入
    input  wire [       `PLIC_NUM_SOURCES-1:0] irq_sources,
    output wire                                irq_valid       // 有效中断输出
);

    reg  [C_S_AXI_ADDR_WIDTH-1 : 0] axi_awaddr;
    reg  [C_S_AXI_ID_WIDTH-1 : 0]   axi_awid;
    reg  [C_S_AXI_ID_WIDTH-1 : 0]   axi_arid;
    reg                             axi_awready;
    reg                             axi_wready;
    reg  [                   1 : 0] axi_bresp;
    reg                             axi_bvalid;
    reg  [C_S_AXI_ADDR_WIDTH-1 : 0] axi_araddr;
    reg                             axi_arready;
    reg  [                   1 : 0] axi_rresp;
    reg                             axi_rvalid;

    wire [C_S_AXI_ADDR_WIDTH-1 : 0] mem_waddr;
    wire [C_S_AXI_ADDR_WIDTH-1 : 0] mem_raddr;

    // AXI write address and data channels are independent.  Keep one
    // pending item from each channel so a W beat that arrives before AW
    // cannot be committed using a stale address.
    reg                             plic_aw_hold_valid;
    reg [C_S_AXI_ADDR_WIDTH-1 : 0]  plic_aw_hold_addr;
    reg                             plic_w_hold_valid;
    // Keep the complete SoC bus beat.  PLIC itself has a 32-bit register
    // interface, but an RV64 byte/word store may arrive in AXI lanes 4..7.
    // Truncating here would silently turn those writes into zeroes.
    reg [C_S_AXI_DATA_WIDTH-1:0]    plic_w_hold_data;
    reg [(C_S_AXI_DATA_WIDTH/8)-1:0] plic_w_hold_strb;
    wire                            plic_write_complete =
        plic_aw_hold_valid && plic_w_hold_valid;


    // === 定时器中断和软件中断信号 ===
    // assign timer_irq     = ({mtime_hi, mtime_lo} >= {mtimecmp_hi, mtimecmp_lo});
    // assign soft_irq      = msip;

    assign S_AXI_AWREADY = axi_awready && !plic_aw_hold_valid;
    assign S_AXI_WREADY  = axi_wready  && !plic_w_hold_valid;
    assign S_AXI_BID     = axi_awid;
    assign S_AXI_BRESP   = axi_bresp;
    assign S_AXI_BVALID  = axi_bvalid;
    assign S_AXI_ARREADY = axi_arready;
    assign S_AXI_RID     = axi_arid;
    assign S_AXI_RRESP   = axi_rresp;
    assign S_AXI_RVALID  = axi_rvalid;
    assign S_AXI_RLAST   = axi_rvalid;
    assign mem_waddr     = (S_AXI_AWVALID) ? S_AXI_AWADDR : axi_awaddr;
    assign mem_raddr     = (S_AXI_ARVALID) ? S_AXI_ARADDR : axi_araddr;

    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            axi_awid <= '0;
            axi_arid <= '0;
        end else begin
            if (S_AXI_AWVALID && S_AXI_AWREADY) axi_awid <= S_AXI_AWID;
            if (S_AXI_ARVALID && S_AXI_ARREADY) axi_arid <= S_AXI_ARID;
        end
    end

    reg [1:0] state_write;
    reg [1:0] state_read;
    localparam Idle = 2'b00, Raddr = 2'b10, Rdata = 2'b11, Waddr = 2'b10, Wdata = 2'b11;

    always @(posedge S_AXI_ACLK) begin
        if (S_AXI_ARESETN == 1'b0) begin
            axi_awready <= 0;
            axi_wready  <= 0;
            axi_bvalid  <= 0;
            axi_bresp   <= 0;
            axi_awaddr  <= 0;
            state_write <= Idle;
        end else begin
            case (state_write)
                Idle: begin
                    if (S_AXI_ARESETN == 1'b1) begin
                        axi_awready <= 1'b1;
                        axi_wready  <= 1'b1;
                        state_write <= Waddr;
                    end else state_write <= state_write;
                end
                Waddr: begin
                    if (S_AXI_AWVALID && S_AXI_AWREADY) begin
                        axi_awaddr <= S_AXI_AWADDR;
                        if (S_AXI_WVALID) begin
                            axi_awready <= 1'b1;
                            state_write <= Waddr;
                            axi_bvalid  <= 1'b1;
                        end else begin
                            axi_awready <= 1'b0;
                            state_write <= Wdata;
                            if (S_AXI_BREADY && axi_bvalid) axi_bvalid <= 1'b0;
                        end
                    end else begin
                        state_write <= state_write;
                        if (S_AXI_BREADY && axi_bvalid) axi_bvalid <= 1'b0;
                    end
                end
                Wdata: begin
                    if (S_AXI_WVALID) begin
                        state_write <= Waddr;
                        axi_bvalid  <= 1'b1;
                        axi_awready <= 1'b1;
                    end else begin
                        state_write <= state_write;
                        if (S_AXI_BREADY && axi_bvalid) axi_bvalid <= 1'b0;
                    end
                end
                default: begin
                    state_write <= Idle;
                    axi_awready <= 1'b0;
                    axi_wready  <= 1'b0;
                    axi_bvalid  <= 1'b0;
                end
            endcase
            // The hold registers may complete a write one or more cycles
            // after the state machine observed AW.  Generate the AXI B
            // response from that common completion point as well.
            if (plic_write_complete) begin
                axi_bvalid  <= 1'b1;
                state_write <= Waddr;
                axi_awready <= 1'b1;
                axi_wready  <= 1'b1;
            end
        end
    end

    always @(posedge S_AXI_ACLK) begin
        if (S_AXI_ARESETN == 1'b0) begin
            axi_arready <= 1'b0;
            axi_rvalid  <= 1'b0;
            axi_rresp   <= 2'b00;
            state_read  <= Idle;
        end else begin
            case (state_read)
                Idle: begin
                    if (S_AXI_ARESETN == 1'b1) begin
                        state_read  <= Raddr;
                        axi_arready <= 1'b1;
                    end else state_read <= state_read;
                end
                Raddr: begin
                    if (S_AXI_ARVALID && S_AXI_ARREADY) begin
                        state_read  <= Rdata;
                        axi_araddr  <= S_AXI_ARADDR;
                        axi_rvalid  <= 1'b0;
                        axi_arready <= 1'b0;
                    end else state_read <= state_read;
                end
                Rdata: begin
                    if (!axi_rvalid) begin
                        axi_rvalid <= 1'b1;
                    end else if (S_AXI_RVALID && S_AXI_RREADY) begin
                        axi_rvalid  <= 1'b0;
                        axi_arready <= 1'b1;
                        state_read  <= Raddr;
                    end else state_read <= state_read;
                end
                default: begin
                    state_read  <= Idle;
                    axi_arready <= 1'b0;
                    axi_rvalid  <= 1'b0;
                end
            endcase
        end
    end


    // === 伪双端口PLIC接口信号 ===
    wire [`PLIC_AXI_DATA_WIDTH-1:0] plic_rdata;
    wire [`PLIC_AXI_ADDR_WIDTH-1:0] plic_waddr_wire;
    wire [`PLIC_AXI_ADDR_WIDTH-1:0] plic_raddr;
    wire [`PLIC_AXI_DATA_WIDTH-1:0] plic_wdata_wire;
    wire [                     3:0] plic_wstrb_wire;
    wire                            plic_wen_wire;

    // 写端口（先组合出 wire，再寄存一拍）。只有 AW/W 都已握手，
    // 才产生一次 PLIC 写脉冲；两路可以在同一拍或不同拍到达。
    // Normalize the AXI lane selected by the byte address to the local
    // 32-bit PLIC port.  For example, a store to address 0x100c on a 64-bit
    // bus uses lane 4; shifting by four bytes presents it as local lane 0
    // while retaining the byte address used by the register decoder.
    wire [C_S_AXI_DATA_WIDTH-1:0] plic_wdata_lane_aligned =
        plic_w_hold_data >> (plic_aw_hold_addr[2:0] * 8);
    wire [(C_S_AXI_DATA_WIDTH/8)-1:0] plic_wstrb_lane_aligned =
        plic_w_hold_strb >> plic_aw_hold_addr[2:0];
    assign plic_waddr_wire = plic_aw_hold_addr[`PLIC_AXI_ADDR_WIDTH-1:0];
    assign plic_wdata_wire = plic_wdata_lane_aligned[`PLIC_AXI_DATA_WIDTH-1:0];
    assign plic_wstrb_wire = plic_wstrb_lane_aligned[3:0];
    assign plic_wen_wire   = plic_write_complete;

    reg [`PLIC_AXI_ADDR_WIDTH-1:0] plic_waddr;
    reg [`PLIC_AXI_DATA_WIDTH-1:0] plic_wdata;
    reg [3:0]                      plic_wstrb;
    reg                            plic_wen;

    wire plic_aw_capture = S_AXI_AWVALID && S_AXI_AWREADY;
    wire plic_w_capture  = S_AXI_WVALID  && S_AXI_WREADY;

    always @(posedge S_AXI_ACLK) begin
        if (!S_AXI_ARESETN) begin
            plic_aw_hold_valid <= 1'b0;
            plic_aw_hold_addr  <= {C_S_AXI_ADDR_WIDTH{1'b0}};
            plic_w_hold_valid  <= 1'b0;
            plic_w_hold_data   <= {C_S_AXI_DATA_WIDTH{1'b0}};
            plic_w_hold_strb   <= {(C_S_AXI_DATA_WIDTH/8){1'b0}};
        end else begin
            if (plic_aw_capture) begin
                plic_aw_hold_valid <= 1'b1;
                plic_aw_hold_addr  <= S_AXI_AWADDR;
            end
            if (plic_w_capture) begin
                plic_w_hold_valid <= 1'b1;
                plic_w_hold_data  <= S_AXI_WDATA;
                plic_w_hold_strb  <= S_AXI_WSTRB;
            end
            if (plic_wen_wire) begin
                plic_aw_hold_valid <= 1'b0;
                plic_w_hold_valid  <= 1'b0;
            end
        end
    end

    always @(posedge S_AXI_ACLK) begin
        if (!S_AXI_ARESETN) begin
            plic_waddr <= {`PLIC_AXI_ADDR_WIDTH{1'b0}};
            plic_wdata <= {`PLIC_AXI_DATA_WIDTH{1'b0}};
            plic_wstrb <= 4'b0;
            plic_wen   <= 1'b0;
        end else begin
            plic_waddr <= plic_waddr_wire;
            plic_wdata <= plic_wdata_wire;
            plic_wstrb <= plic_wstrb_wire;
            plic_wen   <= plic_wen_wire;
        end
    end

    // 读端口
    assign plic_raddr = axi_araddr[`PLIC_AXI_ADDR_WIDTH-1:0];

    // === 同步读取 ===
    reg [`PLIC_AXI_DATA_WIDTH-1:0] plic_rdata_reg;
    always @(posedge S_AXI_ACLK) begin
        if (!S_AXI_ARESETN) plic_rdata_reg <= {`PLIC_AXI_DATA_WIDTH{1'b0}};
        else if ((state_read == Rdata) && !axi_rvalid) plic_rdata_reg <= plic_rdata;
    end

    assign S_AXI_RDATA = {{(C_S_AXI_DATA_WIDTH-`PLIC_AXI_DATA_WIDTH){1'b0}}, plic_rdata_reg};

    // === 实例化 plic（伪双端口） ===
    plic u_plic (
        .clk        (S_AXI_ACLK),
        .rst_n      (S_AXI_ARESETN),
        .waddr      (plic_waddr),
        .wdata      (plic_wdata),
        .wstrb      (plic_wstrb),
        .wen        (plic_wen),
        .raddr      (plic_raddr),
        .rdata      (plic_rdata),
        .irq_sources(irq_sources),
        .irq_valid  (irq_valid)
    );

endmodule
