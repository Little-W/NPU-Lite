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

// Tag/valid 阵列使用分布式 LUT RAM。两个读端口均为组合读，供控制器在
// 数据 BRAM 读请求的上升沿锁存命中信息；写端口仅在上升沿更新。由此，
// tag 查找不会引入半周期时序约束，而缓存对外的响应仍由数据 BRAM 保持为
// 固定的一拍延迟。
module tag_ram_sync #(
    parameter int SET_COUNT = 64,
    parameter int DATA_WIDTH = 8,
    parameter int INDEX_WIDTH = $clog2(SET_COUNT)
) (
    input  wire clk,
    input  wire read_enable_i,
    input  wire [INDEX_WIDTH-1:0] read_index_i,
    output wire [DATA_WIDTH-1:0] read_data_o,
    input  wire read_b_enable_i,
    input  wire [INDEX_WIDTH-1:0] read_b_index_i,
    output wire [DATA_WIDTH-1:0] read_b_data_o,
    input  wire write_enable_i,
    input  wire [INDEX_WIDTH-1:0] write_index_i,
    input  wire [DATA_WIDTH-1:0] write_data_i
);
    (* ram_style = "distributed" *)
    logic [DATA_WIDTH-1:0] data_q [0:SET_COUNT-1];

    // Keep both addresses visible throughout the cycle.  The enables mark
    // transaction ownership for the callers; they must not gate the read
    // data, otherwise a one-cycle probe would lose its tag before compare.
    assign read_data_o = data_q[read_index_i];
    assign read_b_data_o = data_q[read_b_index_i];

    always_ff @(posedge clk) begin
        if (write_enable_i) begin
            data_q[write_index_i] <= write_data_i;
        end
    end

`ifndef SYNTHESIS
    initial begin
        if ((SET_COUNT < 2) ||
            ((SET_COUNT & (SET_COUNT - 1)) != 0) ||
            (SET_COUNT > 8192) || (DATA_WIDTH < 1)) begin
            $fatal(1, "Unsupported synchronous tag RAM geometry");
        end
    end
`endif
endmodule
