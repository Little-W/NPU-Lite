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

// DCache 每一路数据表均为独立同步 BRAM，读写均在上升沿进行。
module axi_lite_rw_cache_ram #(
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
    input  wire [C_AXI_DATA_WIDTH-1:0] write_data_i,
    input  wire [(C_AXI_DATA_WIDTH/8)-1:0] write_strb_i
);
    generate
        for (genvar way = 0; way < CACHE_WAYS; way = way + 1) begin : gen_way
            (* ram_style = "block" *)
            logic [C_AXI_DATA_WIDTH-1:0] data_q [0:SET_COUNT-1];
            logic [C_AXI_DATA_WIDTH-1:0] read_data_q;
            wire way_write_enable = write_enable_i &&
                (write_way_i == WAY_INDEX_WIDTH'(way));

            assign read_data_o[way*C_AXI_DATA_WIDTH +: C_AXI_DATA_WIDTH] =
                read_data_q;

            always_ff @(posedge clk) begin
                if (read_enable_i) begin
                    read_data_q <= data_q[read_index_i];
                end
            end

            always_ff @(posedge clk) begin
                if (way_write_enable) begin
                    for (int byte_lane = 0;
                         byte_lane < C_AXI_DATA_WIDTH / 8;
                         byte_lane = byte_lane + 1) begin
                        if (write_strb_i[byte_lane]) begin
                            data_q[write_index_i][byte_lane*8 +: 8] <=
                                write_data_i[byte_lane*8 +: 8];
                        end
                    end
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
            $fatal(1, "Unsupported read-write cache data geometry");
        end
    end
`endif
endmodule
