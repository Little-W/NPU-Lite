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

// 四读一写异步读存储为每个读端提供独立的双 bank 副本，并在所有副本上执行同步写入
// 双 bank 使每个底层数组不超过一半容量，避免异步读被工具改成时钟读 RAM
// 模块不处理复位、读写地址相等时的旁路和厂商属性，这些行为由调用方按存储器用途定义
module gnrl_ram_4r1w_async #(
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
    output wire [DATA_WIDTH-1:0] read1_data_o,
    input  wire [ADDR_WIDTH-1:0] read2_addr_i,
    output wire [DATA_WIDTH-1:0] read2_data_o,
    input  wire [ADDR_WIDTH-1:0] read3_addr_i,
    output wire [DATA_WIDTH-1:0] read3_data_o
);
    localparam int BANK_ADDR_WIDTH = (ADDR_WIDTH > 1) ? ADDR_WIDTH - 1 : 1;
    localparam int BANK_DEPTH = (DEPTH + 1) / 2;

    reg [DATA_WIDTH-1:0] mem0_bank0 [0:BANK_DEPTH-1];
    reg [DATA_WIDTH-1:0] mem0_bank1 [0:BANK_DEPTH-1];
    reg [DATA_WIDTH-1:0] mem1_bank0 [0:BANK_DEPTH-1];
    reg [DATA_WIDTH-1:0] mem1_bank1 [0:BANK_DEPTH-1];
    reg [DATA_WIDTH-1:0] mem2_bank0 [0:BANK_DEPTH-1];
    reg [DATA_WIDTH-1:0] mem2_bank1 [0:BANK_DEPTH-1];
    reg [DATA_WIDTH-1:0] mem3_bank0 [0:BANK_DEPTH-1];
    reg [DATA_WIDTH-1:0] mem3_bank1 [0:BANK_DEPTH-1];

    wire write_bank = write_addr_i[ADDR_WIDTH-1];

    always_ff @(posedge clk) begin
        if (write_enable_i) begin
            if (write_bank) begin
                mem0_bank1[write_addr_i[BANK_ADDR_WIDTH-1:0]] <= write_data_i;
                mem1_bank1[write_addr_i[BANK_ADDR_WIDTH-1:0]] <= write_data_i;
                mem2_bank1[write_addr_i[BANK_ADDR_WIDTH-1:0]] <= write_data_i;
                mem3_bank1[write_addr_i[BANK_ADDR_WIDTH-1:0]] <= write_data_i;
            end else begin
                mem0_bank0[write_addr_i[BANK_ADDR_WIDTH-1:0]] <= write_data_i;
                mem1_bank0[write_addr_i[BANK_ADDR_WIDTH-1:0]] <= write_data_i;
                mem2_bank0[write_addr_i[BANK_ADDR_WIDTH-1:0]] <= write_data_i;
                mem3_bank0[write_addr_i[BANK_ADDR_WIDTH-1:0]] <= write_data_i;
            end
        end
    end

    assign read0_data_o = read0_addr_i[ADDR_WIDTH-1] ?
        mem0_bank1[read0_addr_i[BANK_ADDR_WIDTH-1:0]] :
        mem0_bank0[read0_addr_i[BANK_ADDR_WIDTH-1:0]];
    assign read1_data_o = read1_addr_i[ADDR_WIDTH-1] ?
        mem1_bank1[read1_addr_i[BANK_ADDR_WIDTH-1:0]] :
        mem1_bank0[read1_addr_i[BANK_ADDR_WIDTH-1:0]];
    assign read2_data_o = read2_addr_i[ADDR_WIDTH-1] ?
        mem2_bank1[read2_addr_i[BANK_ADDR_WIDTH-1:0]] :
        mem2_bank0[read2_addr_i[BANK_ADDR_WIDTH-1:0]];
    assign read3_data_o = read3_addr_i[ADDR_WIDTH-1] ?
        mem3_bank1[read3_addr_i[BANK_ADDR_WIDTH-1:0]] :
        mem3_bank0[read3_addr_i[BANK_ADDR_WIDTH-1:0]];
endmodule
