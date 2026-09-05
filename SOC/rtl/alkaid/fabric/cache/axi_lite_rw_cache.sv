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

// DCache 顶层直接实例化控制器、数据 BRAM 和标签有效位 BRAM
module axi_lite_rw_cache #(
    parameter int CACHE_WAYS            = 1,
    parameter int CACHE_ENTRIES         = 64,
    parameter int OUTSTANDING_DEPTH     = 2,
    parameter bit ENABLE_PREFETCH       = 1'b0,
    parameter int C_AXI_DATA_WIDTH      = 32,
    parameter int C_AXI_ADDR_WIDTH      = 32,
    parameter int CACHE_ADDR_WIDTH      = 18,
    parameter logic [C_AXI_ADDR_WIDTH-1:0] CACHE_BASE_ADDR = '0
) (
    input wire clk,
    input wire rst_n,
    input wire invalidate_i,

    input  wire [C_AXI_ADDR_WIDTH-1:0]     S_AXI_AWADDR,
    input  wire [                 2:0]     S_AXI_AWPROT,
    input  wire                           S_AXI_AWVALID,
    output wire                           S_AXI_AWREADY,
    input  wire [C_AXI_DATA_WIDTH-1:0]     S_AXI_WDATA,
    input  wire [(C_AXI_DATA_WIDTH/8)-1:0] S_AXI_WSTRB,
    input  wire                           S_AXI_WVALID,
    output wire                           S_AXI_WREADY,
    output wire [                 1:0]     S_AXI_BRESP,
    output wire                           S_AXI_BVALID,
    input  wire                           S_AXI_BREADY,
    input  wire [C_AXI_ADDR_WIDTH-1:0]     S_AXI_ARADDR,
    input  wire [                 2:0]     S_AXI_ARPROT,
    input  wire                           S_AXI_ARVALID,
    output wire                           S_AXI_ARREADY,
    output wire [C_AXI_DATA_WIDTH-1:0]     S_AXI_RDATA,
    output wire [                 1:0]     S_AXI_RRESP,
    output wire                           S_AXI_RVALID,
    input  wire                           S_AXI_RREADY,

    output wire [C_AXI_ADDR_WIDTH-1:0]     M_AXI_AWADDR,
    output wire [                 2:0]     M_AXI_AWPROT,
    output wire                           M_AXI_AWVALID,
    input  wire                           M_AXI_AWREADY,
    output wire [C_AXI_DATA_WIDTH-1:0]     M_AXI_WDATA,
    output wire [(C_AXI_DATA_WIDTH/8)-1:0] M_AXI_WSTRB,
    output wire                           M_AXI_WVALID,
    input  wire                           M_AXI_WREADY,
    input  wire [                 1:0]     M_AXI_BRESP,
    input  wire                           M_AXI_BVALID,
    output wire                           M_AXI_BREADY,
    output wire [C_AXI_ADDR_WIDTH-1:0]     M_AXI_ARADDR,
    output wire [                 2:0]     M_AXI_ARPROT,
    output wire                           M_AXI_ARVALID,
    input  wire                           M_AXI_ARREADY,
    input  wire [C_AXI_DATA_WIDTH-1:0]     M_AXI_RDATA,
    input  wire [                 1:0]     M_AXI_RRESP,
    input  wire                           M_AXI_RVALID,
    output wire                           M_AXI_RREADY
);
    localparam int BYTE_BITS = $clog2(C_AXI_DATA_WIDTH / 8);
    localparam int SET_COUNT = CACHE_ENTRIES / CACHE_WAYS;
    localparam int INDEX_WIDTH = $clog2(SET_COUNT);
    localparam int TAG_WIDTH = CACHE_ADDR_WIDTH - BYTE_BITS - INDEX_WIDTH;
    localparam int WAY_INDEX_WIDTH =
        (CACHE_WAYS > 1) ? $clog2(CACHE_WAYS) : 1;

    wire cache_read_enable;
    wire [INDEX_WIDTH-1:0] cache_read_index;
    wire [CACHE_WAYS*C_AXI_DATA_WIDTH-1:0] cache_read_data;
    wire [CACHE_WAYS*TAG_WIDTH-1:0] cache_read_tags;
    wire [CACHE_WAYS-1:0] cache_read_valids;
    wire write_probe_enable;
    wire [INDEX_WIDTH-1:0] write_probe_index;
    wire [CACHE_WAYS*TAG_WIDTH-1:0] write_probe_tags;
    wire [CACHE_WAYS-1:0] write_probe_valids;
    wire tag_clear_enable;
    wire [INDEX_WIDTH-1:0] tag_clear_index;
    wire tag_write_enable;
    wire [INDEX_WIDTH-1:0] tag_write_index;
    wire [TAG_WIDTH-1:0] tag_write_tag;
    wire [WAY_INDEX_WIDTH-1:0] tag_write_way;
    wire data_write_enable;
    wire [INDEX_WIDTH-1:0] data_write_index;
    wire [WAY_INDEX_WIDTH-1:0] data_write_way;
    wire [C_AXI_DATA_WIDTH-1:0] data_write_data;
    wire [(C_AXI_DATA_WIDTH/8)-1:0] data_write_strb;

    axi_lite_rw_cache_ctrl #(
        .CACHE_WAYS(CACHE_WAYS),
        .CACHE_ENTRIES(CACHE_ENTRIES),
        .OUTSTANDING_DEPTH(OUTSTANDING_DEPTH),
        .ENABLE_PREFETCH(ENABLE_PREFETCH),
        .C_AXI_DATA_WIDTH(C_AXI_DATA_WIDTH),
        .C_AXI_ADDR_WIDTH(C_AXI_ADDR_WIDTH),
        .CACHE_ADDR_WIDTH(CACHE_ADDR_WIDTH),
        .CACHE_BASE_ADDR(CACHE_BASE_ADDR)
    ) u_ctrl (
        .clk,
        .rst_n,
        .invalidate_i,
        .S_AXI_AWADDR,
        .S_AXI_AWPROT,
        .S_AXI_AWVALID,
        .S_AXI_AWREADY,
        .S_AXI_WDATA,
        .S_AXI_WSTRB,
        .S_AXI_WVALID,
        .S_AXI_WREADY,
        .S_AXI_BRESP,
        .S_AXI_BVALID,
        .S_AXI_BREADY,
        .S_AXI_ARADDR,
        .S_AXI_ARPROT,
        .S_AXI_ARVALID,
        .S_AXI_ARREADY,
        .S_AXI_RDATA,
        .S_AXI_RRESP,
        .S_AXI_RVALID,
        .S_AXI_RREADY,
        .M_AXI_AWADDR,
        .M_AXI_AWPROT,
        .M_AXI_AWVALID,
        .M_AXI_AWREADY,
        .M_AXI_WDATA,
        .M_AXI_WSTRB,
        .M_AXI_WVALID,
        .M_AXI_WREADY,
        .M_AXI_BRESP,
        .M_AXI_BVALID,
        .M_AXI_BREADY,
        .M_AXI_ARADDR,
        .M_AXI_ARPROT,
        .M_AXI_ARVALID,
        .M_AXI_ARREADY,
        .M_AXI_RDATA,
        .M_AXI_RRESP,
        .M_AXI_RVALID,
        .M_AXI_RREADY,
        .cache_read_enable_o    (cache_read_enable),
        .cache_read_index_o     (cache_read_index),
        .cache_read_data_i      (cache_read_data),
        .cache_read_tags_i      (cache_read_tags),
        .cache_read_valids_i    (cache_read_valids),
        .write_probe_enable_o   (write_probe_enable),
        .write_probe_index_o    (write_probe_index),
        .write_probe_tags_i     (write_probe_tags),
        .write_probe_valids_i   (write_probe_valids),
        .tag_clear_enable_o     (tag_clear_enable),
        .tag_clear_index_o      (tag_clear_index),
        .tag_write_enable_o     (tag_write_enable),
        .tag_write_index_o      (tag_write_index),
        .tag_write_tag_o        (tag_write_tag),
        .tag_write_way_o        (tag_write_way),
        .data_write_enable_o    (data_write_enable),
        .data_write_index_o     (data_write_index),
        .data_write_way_o       (data_write_way),
        .data_write_data_o      (data_write_data),
        .data_write_strb_o      (data_write_strb)
    );

    axi_lite_rw_cache_tag_valid_ram #(
        .CACHE_WAYS    (CACHE_WAYS),
        .SET_COUNT     (SET_COUNT),
        .TAG_WIDTH     (TAG_WIDTH),
        .INDEX_WIDTH   (INDEX_WIDTH),
        .WAY_INDEX_WIDTH(WAY_INDEX_WIDTH)
    ) u_tag_valid_ram (
        .clk                  (clk),
        .read_enable_i        (cache_read_enable),
        .read_bram_index_i    (cache_read_index),
        .read_bram_tags_o     (cache_read_tags),
        .read_bram_valids_o   (cache_read_valids),
        .write_probe_enable_i (write_probe_enable),
        .write_probe_index_i  (write_probe_index),
        .write_probe_tags_o   (write_probe_tags),
        .write_probe_valids_o (write_probe_valids),
        .clear_enable_i       (tag_clear_enable),
        .clear_index_i        (tag_clear_index),
        .write_enable_i       (tag_write_enable),
        .write_index_i        (tag_write_index),
        .write_tag_i          (tag_write_tag),
        .write_way_i          (tag_write_way)
    );

    axi_lite_rw_cache_ram #(
        .CACHE_WAYS      (CACHE_WAYS),
        .SET_COUNT       (SET_COUNT),
        .C_AXI_DATA_WIDTH(C_AXI_DATA_WIDTH),
        .INDEX_WIDTH     (INDEX_WIDTH),
        .WAY_INDEX_WIDTH (WAY_INDEX_WIDTH)
    ) u_data_ram (
        .clk           (clk),
        .read_enable_i (cache_read_enable),
        .read_index_i  (cache_read_index),
        .read_data_o   (cache_read_data),
        .write_enable_i(data_write_enable),
        .write_index_i (data_write_index),
        .write_way_i   (data_write_way),
        .write_data_i  (data_write_data),
        .write_strb_i  (data_write_strb)
    );
endmodule
