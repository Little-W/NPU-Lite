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

// AXI-Lite 可选缓存的通用入口顶层 generate 在 elaboration 时选择直通、
// 只读缓存或读写直写缓存，使关闭功能的配置不展开缓存状态和存储阵列
module axi_lite_cache #(
    parameter bit ENABLE_CACHE              = 1'b0,
    parameter bit READ_ONLY                 = 1'b0,
    parameter int CACHE_WAYS                = 2,
    parameter int CACHE_ENTRIES             = 64,
    parameter int READ_OUTSTANDING_DEPTH    = 2,
    parameter bit ENABLE_READ_PREFETCH      = 1'b0,
    parameter int C_AXI_DATA_WIDTH          = 32,
    parameter int C_AXI_ADDR_WIDTH          = 32,
    parameter int C_AXI_ID_WIDTH            = 1,
    parameter int CACHE_ADDR_WIDTH          = 18,
    parameter logic [C_AXI_ADDR_WIDTH-1:0] CACHE_BASE_ADDR = '0
) (
    input wire clk,
    input wire rst_n,
    // 未命中等待期间的返回仍会交付，但 invalidate 阻止其重新写入缓存
    input wire invalidate_i,

    input  wire [C_AXI_ID_WIDTH-1:0]       S_AXI_AWID,
    input  wire [C_AXI_ADDR_WIDTH-1:0]     S_AXI_AWADDR,
    input  wire [                 7:0]     S_AXI_AWLEN,
    input  wire [                 2:0]     S_AXI_AWSIZE,
    input  wire [                 1:0]     S_AXI_AWBURST,
    input  wire                           S_AXI_AWLOCK,
    input  wire [                 3:0]     S_AXI_AWCACHE,
    input  wire [                 2:0]     S_AXI_AWPROT,
    input  wire [                 3:0]     S_AXI_AWQOS,
    input  wire                           S_AXI_AWVALID,
    output wire                           S_AXI_AWREADY,
    input  wire [C_AXI_DATA_WIDTH-1:0]     S_AXI_WDATA,
    input  wire [(C_AXI_DATA_WIDTH/8)-1:0] S_AXI_WSTRB,
    input  wire                           S_AXI_WLAST,
    input  wire                           S_AXI_WVALID,
    output wire                           S_AXI_WREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       S_AXI_BID,
    output wire [                 1:0]     S_AXI_BRESP,
    output wire                           S_AXI_BVALID,
    input  wire                           S_AXI_BREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       S_AXI_ARID,
    input  wire [C_AXI_ADDR_WIDTH-1:0]     S_AXI_ARADDR,
    input  wire [                 7:0]     S_AXI_ARLEN,
    input  wire [                 2:0]     S_AXI_ARSIZE,
    input  wire [                 1:0]     S_AXI_ARBURST,
    input  wire                           S_AXI_ARLOCK,
    input  wire [                 3:0]     S_AXI_ARCACHE,
    input  wire [                 2:0]     S_AXI_ARPROT,
    input  wire [                 3:0]     S_AXI_ARQOS,
    input  wire                           S_AXI_ARVALID,
    output wire                           S_AXI_ARREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       S_AXI_RID,
    output wire [C_AXI_DATA_WIDTH-1:0]     S_AXI_RDATA,
    output wire [                 1:0]     S_AXI_RRESP,
    output wire                           S_AXI_RLAST,
    output wire                           S_AXI_RVALID,
    input  wire                           S_AXI_RREADY,

    output wire [C_AXI_ID_WIDTH-1:0]       M_AXI_AWID,
    output wire [C_AXI_ADDR_WIDTH-1:0]     M_AXI_AWADDR,
    output wire [                 7:0]     M_AXI_AWLEN,
    output wire [                 2:0]     M_AXI_AWSIZE,
    output wire [                 1:0]     M_AXI_AWBURST,
    output wire                           M_AXI_AWLOCK,
    output wire [                 3:0]     M_AXI_AWCACHE,
    output wire [                 2:0]     M_AXI_AWPROT,
    output wire [                 3:0]     M_AXI_AWQOS,
    output wire                           M_AXI_AWVALID,
    input  wire                           M_AXI_AWREADY,
    output wire [C_AXI_DATA_WIDTH-1:0]     M_AXI_WDATA,
    output wire [(C_AXI_DATA_WIDTH/8)-1:0] M_AXI_WSTRB,
    output wire                           M_AXI_WLAST,
    output wire                           M_AXI_WVALID,
    input  wire                           M_AXI_WREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       M_AXI_BID,
    input  wire [                 1:0]     M_AXI_BRESP,
    input  wire                           M_AXI_BVALID,
    output wire                           M_AXI_BREADY,
    output wire [C_AXI_ID_WIDTH-1:0]       M_AXI_ARID,
    output wire [C_AXI_ADDR_WIDTH-1:0]     M_AXI_ARADDR,
    output wire [                 7:0]     M_AXI_ARLEN,
    output wire [                 2:0]     M_AXI_ARSIZE,
    output wire [                 1:0]     M_AXI_ARBURST,
    output wire                           M_AXI_ARLOCK,
    output wire [                 3:0]     M_AXI_ARCACHE,
    output wire [                 2:0]     M_AXI_ARPROT,
    output wire [                 3:0]     M_AXI_ARQOS,
    output wire                           M_AXI_ARVALID,
    input  wire                           M_AXI_ARREADY,
    input  wire [C_AXI_ID_WIDTH-1:0]       M_AXI_RID,
    input  wire [C_AXI_DATA_WIDTH-1:0]     M_AXI_RDATA,
    input  wire [                 1:0]     M_AXI_RRESP,
    input  wire                           M_AXI_RLAST,
    input  wire                           M_AXI_RVALID,
    output wire                           M_AXI_RREADY
);
    generate
        if (!ENABLE_CACHE) begin : gen_bypass
            assign M_AXI_AWID    = S_AXI_AWID;
            assign M_AXI_AWADDR  = S_AXI_AWADDR;
            assign M_AXI_AWLEN   = S_AXI_AWLEN;
            assign M_AXI_AWSIZE  = S_AXI_AWSIZE;
            assign M_AXI_AWBURST = S_AXI_AWBURST;
            assign M_AXI_AWLOCK  = S_AXI_AWLOCK;
            assign M_AXI_AWCACHE = S_AXI_AWCACHE;
            assign M_AXI_AWPROT  = S_AXI_AWPROT;
            assign M_AXI_AWQOS   = S_AXI_AWQOS;
            assign M_AXI_AWVALID = S_AXI_AWVALID;
            assign S_AXI_AWREADY = M_AXI_AWREADY;
            assign M_AXI_WDATA   = S_AXI_WDATA;
            assign M_AXI_WSTRB   = S_AXI_WSTRB;
            assign M_AXI_WLAST   = S_AXI_WLAST;
            assign M_AXI_WVALID  = S_AXI_WVALID;
            assign S_AXI_WREADY  = M_AXI_WREADY;
            assign S_AXI_BID     = M_AXI_BID;
            assign S_AXI_BRESP   = M_AXI_BRESP;
            assign S_AXI_BVALID  = M_AXI_BVALID;
            assign M_AXI_BREADY  = S_AXI_BREADY;
            assign M_AXI_ARID    = S_AXI_ARID;
            assign M_AXI_ARADDR  = S_AXI_ARADDR;
            assign M_AXI_ARLEN   = S_AXI_ARLEN;
            assign M_AXI_ARSIZE  = S_AXI_ARSIZE;
            assign M_AXI_ARBURST = S_AXI_ARBURST;
            assign M_AXI_ARLOCK  = S_AXI_ARLOCK;
            assign M_AXI_ARCACHE = S_AXI_ARCACHE;
            assign M_AXI_ARPROT  = S_AXI_ARPROT;
            assign M_AXI_ARQOS   = S_AXI_ARQOS;
            assign M_AXI_ARVALID = S_AXI_ARVALID;
            assign S_AXI_ARREADY = M_AXI_ARREADY;
            assign S_AXI_RID     = M_AXI_RID;
            assign S_AXI_RDATA   = M_AXI_RDATA;
            assign S_AXI_RRESP   = M_AXI_RRESP;
            assign S_AXI_RLAST   = M_AXI_RLAST;
            assign S_AXI_RVALID  = M_AXI_RVALID;
            assign M_AXI_RREADY  = S_AXI_RREADY;
        end else if (READ_ONLY) begin : gen_read_only_cache
            // The cache may satisfy a read locally, so M_AXI_RID cannot be
            // forwarded as the response ID.  Keep the upstream IDs in the
            // same ordered window as the cache controller's response FIFO.
            // Cacheable accesses are single-beat by construction.
            localparam int ID_PTR_WIDTH =
                (READ_OUTSTANDING_DEPTH > 1) ?
                $clog2(READ_OUTSTANDING_DEPTH) : 1;
            localparam int ID_COUNT_WIDTH =
                $clog2(READ_OUTSTANDING_DEPTH + 1);

            logic [C_AXI_ID_WIDTH-1:0] response_id_q
                [0:READ_OUTSTANDING_DEPTH-1];
            logic [ID_PTR_WIDTH-1:0] response_id_read_ptr_q;
            logic [ID_PTR_WIDTH-1:0] response_id_write_ptr_q;
            logic [ID_COUNT_WIDTH-1:0] response_id_count_q;
            wire response_id_empty = response_id_count_q == '0;
            wire response_id_full =
                response_id_count_q ==
                ID_COUNT_WIDTH'(READ_OUTSTANDING_DEPTH);
            wire cache_s_arready;
            wire cache_s_arvalid = S_AXI_ARVALID && !response_id_full;
            wire cache_s_rvalid;
            wire response_id_push = cache_s_arvalid && cache_s_arready;
            wire response_id_pop = cache_s_rvalid && S_AXI_RREADY;
            wire response_id_direct = response_id_empty &&
                                      response_id_push && cache_s_rvalid;

            assign S_AXI_ARREADY = cache_s_arready && !response_id_full;
            assign S_AXI_RVALID = cache_s_rvalid;
            assign S_AXI_RID = response_id_direct ? S_AXI_ARID :
                               response_id_q[response_id_read_ptr_q];
            assign S_AXI_RLAST = 1'b1;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    response_id_read_ptr_q <= '0;
                    response_id_write_ptr_q <= '0;
                    response_id_count_q <= '0;
                end else begin
                    unique case ({response_id_push, response_id_pop})
                        2'b10: response_id_count_q <= response_id_count_q +
                                                     ID_COUNT_WIDTH'(1);
                        2'b01: response_id_count_q <= response_id_count_q -
                                                     ID_COUNT_WIDTH'(1);
                        default: begin
                        end
                    endcase
                    if (response_id_push) begin
                        response_id_q[response_id_write_ptr_q] <= S_AXI_ARID;
                        if (response_id_write_ptr_q ==
                            ID_PTR_WIDTH'(READ_OUTSTANDING_DEPTH - 1)) begin
                            response_id_write_ptr_q <= '0;
                        end else begin
                            response_id_write_ptr_q <=
                                response_id_write_ptr_q + ID_PTR_WIDTH'(1);
                        end
                    end
                    if (response_id_pop) begin
                        if (response_id_read_ptr_q ==
                            ID_PTR_WIDTH'(READ_OUTSTANDING_DEPTH - 1)) begin
                            response_id_read_ptr_q <= '0;
                        end else begin
                            response_id_read_ptr_q <=
                                response_id_read_ptr_q + ID_PTR_WIDTH'(1);
                        end
                    end
                end
            end

            // 只读缓存不持有写侧状态，所有写通道完整直通
            assign M_AXI_AWID    = S_AXI_AWID;
            assign M_AXI_AWADDR  = S_AXI_AWADDR;
            assign M_AXI_AWLEN   = S_AXI_AWLEN;
            assign M_AXI_AWSIZE  = S_AXI_AWSIZE;
            assign M_AXI_AWBURST = S_AXI_AWBURST;
            assign M_AXI_AWLOCK  = S_AXI_AWLOCK;
            assign M_AXI_AWCACHE = S_AXI_AWCACHE;
            assign M_AXI_AWPROT  = S_AXI_AWPROT;
            assign M_AXI_AWQOS   = S_AXI_AWQOS;
            assign M_AXI_AWVALID = S_AXI_AWVALID;
            assign S_AXI_AWREADY = M_AXI_AWREADY;
            assign M_AXI_WDATA   = S_AXI_WDATA;
            assign M_AXI_WSTRB   = S_AXI_WSTRB;
            assign M_AXI_WLAST   = S_AXI_WLAST;
            assign M_AXI_WVALID  = S_AXI_WVALID;
            assign S_AXI_WREADY  = M_AXI_WREADY;
            assign S_AXI_BID     = M_AXI_BID;
            assign S_AXI_BRESP   = M_AXI_BRESP;
            assign S_AXI_BVALID  = M_AXI_BVALID;
            assign M_AXI_BREADY  = S_AXI_BREADY;
            // Cache data arrays are single-beat.  Control traffic still
            // carries native metadata so locked/single-beat accesses retain
            // their ID and sidebands; burst traffic bypasses caching upstream.
            assign M_AXI_ARID    = S_AXI_ARID;
            assign M_AXI_ARLEN   = S_AXI_ARLEN;
            assign M_AXI_ARSIZE  = S_AXI_ARSIZE;
            assign M_AXI_ARBURST = S_AXI_ARBURST;
            assign M_AXI_ARLOCK  = S_AXI_ARLOCK;
            assign M_AXI_ARCACHE = S_AXI_ARCACHE;
            assign M_AXI_ARQOS   = S_AXI_ARQOS;
            axi_lite_ro_cache #(
                .CACHE_WAYS         (CACHE_WAYS),
                .CACHE_ENTRIES       (CACHE_ENTRIES),
                .OUTSTANDING_DEPTH   (READ_OUTSTANDING_DEPTH),
                .ENABLE_PREFETCH     (ENABLE_READ_PREFETCH),
                .C_AXI_DATA_WIDTH    (C_AXI_DATA_WIDTH),
                .C_AXI_ADDR_WIDTH    (C_AXI_ADDR_WIDTH),
                .CACHE_ADDR_WIDTH    (CACHE_ADDR_WIDTH),
                .CACHE_BASE_ADDR     (CACHE_BASE_ADDR)
            ) u_read_cache (
                .clk          (clk),
                .rst_n        (rst_n),
                .invalidate_i (invalidate_i),
                .S_AXI_ARADDR (S_AXI_ARADDR),
                .S_AXI_ARPROT (S_AXI_ARPROT),
                .S_AXI_ARVALID(cache_s_arvalid),
                .S_AXI_ARREADY(cache_s_arready),
                .S_AXI_RDATA  (S_AXI_RDATA),
                .S_AXI_RRESP  (S_AXI_RRESP),
                .S_AXI_RVALID (cache_s_rvalid),
                .S_AXI_RREADY (S_AXI_RREADY),
                .M_AXI_ARADDR (M_AXI_ARADDR),
                .M_AXI_ARPROT (M_AXI_ARPROT),
                .M_AXI_ARVALID(M_AXI_ARVALID),
                .M_AXI_ARREADY(M_AXI_ARREADY),
                .M_AXI_RDATA  (M_AXI_RDATA),
                .M_AXI_RRESP  (M_AXI_RRESP),
                .M_AXI_RVALID (M_AXI_RVALID),
                .M_AXI_RREADY (M_AXI_RREADY)
            );
        end else begin : gen_read_write_cache
            // Read responses can be supplied by the local DCache rather than
            // by M_AXI.  Preserve the upstream transaction ID in response
            // order so a warm hit cannot inherit an unrelated miss ID.
            localparam int ID_PTR_WIDTH =
                (READ_OUTSTANDING_DEPTH > 1) ?
                $clog2(READ_OUTSTANDING_DEPTH) : 1;
            localparam int ID_COUNT_WIDTH =
                $clog2(READ_OUTSTANDING_DEPTH + 1);

            logic [C_AXI_ID_WIDTH-1:0] response_id_q
                [0:READ_OUTSTANDING_DEPTH-1];
            logic [ID_PTR_WIDTH-1:0] response_id_read_ptr_q;
            logic [ID_PTR_WIDTH-1:0] response_id_write_ptr_q;
            logic [ID_COUNT_WIDTH-1:0] response_id_count_q;
            wire response_id_empty = response_id_count_q == '0;
            wire response_id_full =
                response_id_count_q ==
                ID_COUNT_WIDTH'(READ_OUTSTANDING_DEPTH);
            wire cache_s_arready;
            wire cache_s_arvalid = S_AXI_ARVALID && !response_id_full;
            wire cache_s_rvalid;
            wire response_id_push = cache_s_arvalid && cache_s_arready;
            wire response_id_pop = cache_s_rvalid && S_AXI_RREADY;
            wire response_id_direct = response_id_empty &&
                                      response_id_push && cache_s_rvalid;

            assign S_AXI_ARREADY = cache_s_arready && !response_id_full;
            assign S_AXI_RVALID = cache_s_rvalid;
            assign S_AXI_RID = response_id_direct ? S_AXI_ARID :
                               response_id_q[response_id_read_ptr_q];
            assign S_AXI_RLAST = 1'b1;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    response_id_read_ptr_q <= '0;
                    response_id_write_ptr_q <= '0;
                    response_id_count_q <= '0;
                end else begin
                    unique case ({response_id_push, response_id_pop})
                        2'b10: response_id_count_q <= response_id_count_q +
                                                     ID_COUNT_WIDTH'(1);
                        2'b01: response_id_count_q <= response_id_count_q -
                                                     ID_COUNT_WIDTH'(1);
                        default: begin
                        end
                    endcase
                    if (response_id_push) begin
                        response_id_q[response_id_write_ptr_q] <= S_AXI_ARID;
                        if (response_id_write_ptr_q ==
                            ID_PTR_WIDTH'(READ_OUTSTANDING_DEPTH - 1)) begin
                            response_id_write_ptr_q <= '0;
                        end else begin
                            response_id_write_ptr_q <=
                                response_id_write_ptr_q + ID_PTR_WIDTH'(1);
                        end
                    end
                    if (response_id_pop) begin
                        if (response_id_read_ptr_q ==
                            ID_PTR_WIDTH'(READ_OUTSTANDING_DEPTH - 1)) begin
                            response_id_read_ptr_q <= '0;
                        end else begin
                            response_id_read_ptr_q <=
                                response_id_read_ptr_q + ID_PTR_WIDTH'(1);
                        end
                    end
                end
            end

            assign M_AXI_AWID    = S_AXI_AWID;
            assign M_AXI_AWLEN   = S_AXI_AWLEN;
            assign M_AXI_AWSIZE  = S_AXI_AWSIZE;
            assign M_AXI_AWBURST = S_AXI_AWBURST;
            assign M_AXI_AWLOCK  = S_AXI_AWLOCK;
            assign M_AXI_AWCACHE = S_AXI_AWCACHE;
            assign M_AXI_AWQOS   = S_AXI_AWQOS;
            assign M_AXI_WLAST   = S_AXI_WLAST;
            assign S_AXI_BID     = M_AXI_BID;
            assign M_AXI_ARID    = S_AXI_ARID;
            assign M_AXI_ARLEN   = S_AXI_ARLEN;
            assign M_AXI_ARSIZE  = S_AXI_ARSIZE;
            assign M_AXI_ARBURST = S_AXI_ARBURST;
            assign M_AXI_ARLOCK  = S_AXI_ARLOCK;
            assign M_AXI_ARCACHE = S_AXI_ARCACHE;
            assign M_AXI_ARQOS   = S_AXI_ARQOS;
            axi_lite_rw_cache #(
                .CACHE_WAYS       (CACHE_WAYS),
                .CACHE_ENTRIES    (CACHE_ENTRIES),
                .OUTSTANDING_DEPTH(READ_OUTSTANDING_DEPTH),
                .ENABLE_PREFETCH  (ENABLE_READ_PREFETCH),
                .C_AXI_DATA_WIDTH (C_AXI_DATA_WIDTH),
                .C_AXI_ADDR_WIDTH (C_AXI_ADDR_WIDTH),
                .CACHE_ADDR_WIDTH (CACHE_ADDR_WIDTH),
                .CACHE_BASE_ADDR  (CACHE_BASE_ADDR)
            ) u_read_write_cache (
                .clk          (clk),
                .rst_n        (rst_n),
                .invalidate_i (invalidate_i),
                .S_AXI_AWADDR (S_AXI_AWADDR),
                .S_AXI_AWPROT (S_AXI_AWPROT),
                .S_AXI_AWVALID(S_AXI_AWVALID),
                .S_AXI_AWREADY(S_AXI_AWREADY),
                .S_AXI_WDATA  (S_AXI_WDATA),
                .S_AXI_WSTRB  (S_AXI_WSTRB),
                .S_AXI_WVALID (S_AXI_WVALID),
                .S_AXI_WREADY (S_AXI_WREADY),
                .S_AXI_BRESP  (S_AXI_BRESP),
                .S_AXI_BVALID (S_AXI_BVALID),
                .S_AXI_BREADY (S_AXI_BREADY),
                .S_AXI_ARADDR (S_AXI_ARADDR),
                .S_AXI_ARPROT (S_AXI_ARPROT),
                .S_AXI_ARVALID(cache_s_arvalid),
                .S_AXI_ARREADY(cache_s_arready),
                .S_AXI_RDATA  (S_AXI_RDATA),
                .S_AXI_RRESP  (S_AXI_RRESP),
                .S_AXI_RVALID (cache_s_rvalid),
                .S_AXI_RREADY (S_AXI_RREADY),
                .M_AXI_AWADDR (M_AXI_AWADDR),
                .M_AXI_AWPROT (M_AXI_AWPROT),
                .M_AXI_AWVALID(M_AXI_AWVALID),
                .M_AXI_AWREADY(M_AXI_AWREADY),
                .M_AXI_WDATA  (M_AXI_WDATA),
                .M_AXI_WSTRB  (M_AXI_WSTRB),
                .M_AXI_WVALID (M_AXI_WVALID),
                .M_AXI_WREADY (M_AXI_WREADY),
                .M_AXI_BRESP  (M_AXI_BRESP),
                .M_AXI_BVALID (M_AXI_BVALID),
                .M_AXI_BREADY (M_AXI_BREADY),
                .M_AXI_ARADDR (M_AXI_ARADDR),
                .M_AXI_ARPROT (M_AXI_ARPROT),
                .M_AXI_ARVALID(M_AXI_ARVALID),
                .M_AXI_ARREADY(M_AXI_ARREADY),
                .M_AXI_RDATA  (M_AXI_RDATA),
                .M_AXI_RRESP  (M_AXI_RRESP),
                .M_AXI_RVALID (M_AXI_RVALID),
                .M_AXI_RREADY (M_AXI_RREADY)
            );
        end
    endgenerate
endmodule
