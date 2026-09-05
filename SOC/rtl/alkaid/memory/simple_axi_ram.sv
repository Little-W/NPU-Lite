// 简化 AXI4 RAM 从端：完成 AW+W 突发后返回 B；完成 AR 突发后依次返回 R 数据拍
`timescale 1ns/1ps

// 简化 AXI 存储模型，供验证与小型系统接入使用
module simple_axi_ram #(
    parameter integer ADDR_WIDTH = 32,
    parameter integer DATA_WIDTH = 32,
    parameter integer ID_WIDTH   = 4,
    parameter integer DEPTH_WORDS = 1 << 18
)(
    input wire aclk,
    input wire aresetn,
    input wire [ID_WIDTH-1:0]   s_axi_awid,
    input wire [ADDR_WIDTH-1:0] s_axi_awaddr,
    input wire [7:0]            s_axi_awlen,
    input wire [2:0]            s_axi_awsize,
    input wire [1:0]            s_axi_awburst,
    input wire                  s_axi_awvalid,
    output reg                  s_axi_awready,
    input wire [DATA_WIDTH-1:0] s_axi_wdata,
    input wire [DATA_WIDTH/8-1:0] s_axi_wstrb,
    input wire                  s_axi_wlast,
    input wire                  s_axi_wvalid,
    output reg                  s_axi_wready,
    output reg [ID_WIDTH-1:0]   s_axi_bid,
    output reg [1:0]            s_axi_bresp,
    output reg                  s_axi_bvalid,
    input wire                  s_axi_bready,
    input wire [ID_WIDTH-1:0]   s_axi_arid,
    input wire [ADDR_WIDTH-1:0] s_axi_araddr,
    input wire [7:0]            s_axi_arlen,
    input wire [2:0]            s_axi_arsize,
    input wire [1:0]            s_axi_arburst,
    input wire                  s_axi_arvalid,
    output reg                  s_axi_arready,
    output reg [ID_WIDTH-1:0]   s_axi_rid,
    output reg [DATA_WIDTH-1:0] s_axi_rdata,
    output reg [1:0]            s_axi_rresp,
    output reg                  s_axi_rlast,
    output reg                  s_axi_rvalid,
    input wire                  s_axi_rready
);

    reg [DATA_WIDTH-1:0] mem [0:DEPTH_WORDS-1];
    integer j;
    initial for (j = 0; j < DEPTH_WORDS; j = j + 1) mem[j] = 32'hC0FFEE00 + j[15:0];

    reg [ADDR_WIDTH-1:0] ar_qaddr;
    reg [7:0] ar_qlen;
    reg [ID_WIDTH-1:0] ar_qid;
    reg [7:0] ar_beat;
    reg ar_busy;

    reg [ADDR_WIDTH-1:0] aw_qaddr;
    reg [7:0] aw_qlen;
    reg [ID_WIDTH-1:0] aw_qid;
    reg [7:0] aw_beat;
    reg aw_busy;

    // 单个时序块保存 AW、W、AR 的握手状态并驱动同步 RAM 读写返回
    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            s_axi_awready <= 1'b1;
            s_axi_wready <= 1'b0;
            s_axi_bvalid <= 1'b0;
            s_axi_arready <= 1'b1;
            s_axi_rvalid <= 1'b0;
            s_axi_rlast <= 1'b0;
            ar_busy <= 1'b0;
            aw_busy <= 1'b0;
        end else begin
            if (s_axi_rvalid && s_axi_rready) begin
                s_axi_rvalid <= 1'b0;
                s_axi_rlast <= 1'b0;
            end
            if (s_axi_bvalid && s_axi_bready)
                s_axi_bvalid <= 1'b0;

            if (!ar_busy && s_axi_arvalid && s_axi_arready) begin
                ar_qaddr <= s_axi_araddr;
                ar_qlen <= s_axi_arlen;
                ar_qid <= s_axi_arid;
                ar_beat <= 0;
                ar_busy <= 1'b1;
                s_axi_arready <= 1'b0;
            end

            if (ar_busy && (!s_axi_rvalid || s_axi_rready)) begin
                s_axi_rid <= ar_qid;
                s_axi_rdata <= mem[ar_qaddr[ADDR_WIDTH-1:2]];
                s_axi_rresp <= 2'b00;
                s_axi_rlast <= (ar_beat == ar_qlen);
                s_axi_rvalid <= 1'b1;
                if (ar_beat == ar_qlen) begin
                    ar_busy <= 1'b0;
                    s_axi_arready <= 1'b1;
                end else begin
                    ar_beat <= ar_beat + 1;
                    ar_qaddr <= ar_qaddr + 4;
                end
            end

            if (!aw_busy && s_axi_awvalid && s_axi_awready) begin
                aw_qaddr <= s_axi_awaddr;
                aw_qlen <= s_axi_awlen;
                aw_qid <= s_axi_awid;
                aw_beat <= 0;
                aw_busy <= 1'b1;
                s_axi_awready <= 1'b0;
                s_axi_wready <= 1'b1;
            end

            if (aw_busy && s_axi_wvalid && s_axi_wready) begin
                if (s_axi_wstrb[0]) mem[aw_qaddr[ADDR_WIDTH-1:2]][7:0] <= s_axi_wdata[7:0];
                if (s_axi_wstrb[1]) mem[aw_qaddr[ADDR_WIDTH-1:2]][15:8] <= s_axi_wdata[15:8];
                if (s_axi_wstrb[2]) mem[aw_qaddr[ADDR_WIDTH-1:2]][23:16] <= s_axi_wdata[23:16];
                if (s_axi_wstrb[3]) mem[aw_qaddr[ADDR_WIDTH-1:2]][31:24] <= s_axi_wdata[31:24];
                if (aw_beat == aw_qlen) begin
                    aw_busy <= 1'b0;
                    s_axi_wready <= 1'b0;
                    s_axi_awready <= 1'b1;
                    s_axi_bid <= aw_qid;
                    s_axi_bresp <= 2'b00;
                    s_axi_bvalid <= 1'b1;
                end else begin
                    aw_beat <= aw_beat + 1;
                    aw_qaddr <= aw_qaddr + 4;
                end
            end
        end
    end
endmodule
