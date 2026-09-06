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

// 本模块为 ICache 每一路提供上升沿同步读写端口。
// 各路读数据在采样后的完整时钟周期内保持稳定。
module axi_lite_ro_cache_ram #(
    parameter int CACHE_WAYS = 1,
    parameter int SET_COUNT = 64,
    parameter int C_AXI_DATA_WIDTH = 32,
    parameter int INDEX_WIDTH = $clog2(SET_COUNT),
    parameter int WAY_INDEX_WIDTH = (CACHE_WAYS > 1) ? $clog2(CACHE_WAYS) : 1
) (
    input  wire clk,
    input  wire read_enable_i,
    input  wire [INDEX_WIDTH-1:0] read_index_i,
    output wire [CACHE_WAYS*C_AXI_DATA_WIDTH-1:0] read_data_o,
    input  wire write_enable_i,
    input  wire [INDEX_WIDTH-1:0] write_index_i,
    input  wire [WAY_INDEX_WIDTH-1:0] write_way_i,
    input  wire [C_AXI_DATA_WIDTH-1:0] write_data_i
);
    generate
        for (genvar way = 0; way < CACHE_WAYS; way = way + 1) begin : gen_read_way
            // 每一路使用独立的一维同步 RAM
            (* ram_style = "block" *)
            logic [C_AXI_DATA_WIDTH-1:0] data_q [0:SET_COUNT-1];
            logic [C_AXI_DATA_WIDTH-1:0] read_data_q;

            assign read_data_o[way*C_AXI_DATA_WIDTH +: C_AXI_DATA_WIDTH] =
                read_data_q;

            always_ff @(posedge clk) begin
                if (read_enable_i) begin
                    read_data_q <= data_q[read_index_i];
                end
            end

            always_ff @(posedge clk) begin
                if (write_enable_i && (write_way_i == WAY_INDEX_WIDTH'(way))) begin
                    data_q[write_index_i] <= write_data_i;
                end
            end
        end
    endgenerate

`ifndef SYNTHESIS
    initial begin
        if (((CACHE_WAYS != 1) && (CACHE_WAYS != 2)) ||
            (SET_COUNT < 2) ||
            ((SET_COUNT & (SET_COUNT - 1)) != 0) ||
            (SET_COUNT > 8192) || (C_AXI_DATA_WIDTH < 8)) begin
            $fatal(1, "Unsupported read-cache data geometry");
        end
    end
`endif
endmodule
