/*
 The MIT License (MIT)

 Copyright (c) 2026 Yusen Wang @yusen.w@qq.com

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

// 简单的两读一写存储，写端在时钟沿更新，两个读端始终异步返回各自地址的数据
// 该模块不包含复位、读写地址相等时的旁路或厂商属性，使用方负责定义这些行为
module gnrl_ram_2r1w_async #(
    parameter int DATA_WIDTH = 32,
    parameter int ADDR_WIDTH = 8,
    parameter int DEPTH = (1 << ADDR_WIDTH)
) (
    input  wire                  clk,
    input  wire                  write_enable_i,
    input  wire [ADDR_WIDTH-1:0] write_addr_i,
    input  wire [DATA_WIDTH-1:0] write_data_i,
    input  wire [ADDR_WIDTH-1:0] read0_addr_i,
    output wire [DATA_WIDTH-1:0] read0_data_o,
    input  wire [ADDR_WIDTH-1:0] read1_addr_i,
    output wire [DATA_WIDTH-1:0] read1_data_o
);
    reg [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    always_ff @(posedge clk) begin
        if (write_enable_i) begin
            mem[write_addr_i] <= write_data_i;
        end
    end

    assign read0_data_o = mem[read0_addr_i];
    assign read1_data_o = mem[read1_addr_i];
endmodule
