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

`include "defines.svh"

// 通用寄存器模块，为 IDU 提供两个异步读端口并接收 EXU 写回
module gpr (

    input wire clk,
    input wire rst_n,

    // 来自 EXU 的通用寄存器写入数据
    input wire                       we_i,     // 写寄存器标志
    input wire [`REG_ADDR_WIDTH-1:0] waddr_i,  // 写寄存器地址
    input wire [`REG_DATA_WIDTH-1:0] wdata_i,  // 写寄存器数据

    // 来自 IDU 的第一组通用寄存器读地址
    input wire [`REG_ADDR_WIDTH-1:0] raddr1_i,  // 读寄存器1地址

    // 输出到 IDU 的第一组通用寄存器读数据
    output wire [`REG_DATA_WIDTH-1:0] rdata1_o,  // 读寄存器1数据

    // 原始 RAM 数据先与同拍写回地址并行比较，再由窄选择器决定读数据
    // 这样读地址和写地址的匹配不会进入宽数据选择路径
    output wire [`REG_DATA_WIDTH-1:0] rdata1_raw_o,

    // 来自 IDU 的第二组通用寄存器读地址
    input wire [`REG_ADDR_WIDTH-1:0] raddr2_i,  // 读寄存器2地址

    // 输出到 IDU 的第二组通用寄存器读数据
    output wire [`REG_DATA_WIDTH-1:0] rdata2_o  // 读寄存器2数据

);

    (* ram_style = "distributed" *) reg [`REG_DATA_WIDTH-1:0] regs_rp1[0:`REG_NUM-1];
    (* ram_style = "distributed" *) reg [`REG_DATA_WIDTH-1:0] regs_rp2[0:`REG_NUM-1];

    wire write_en = rst_n && (we_i == `WriteEnable) && (waddr_i != `ZeroReg);

    always_ff @(posedge clk) begin
        if (write_en) begin
            regs_rp1[waddr_i] <= wdata_i;
            regs_rp2[waddr_i] <= wdata_i;
        end
    end

    wire [`REG_DATA_WIDTH-1:0] rdata1_ram = regs_rp1[raddr1_i];
    wire [`REG_DATA_WIDTH-1:0] rdata2_ram = regs_rp2[raddr2_i];

    assign rdata1_raw_o = rdata1_ram;

    // 读端口 1 在访问 x0 时返回零，在同拍写回地址匹配时直接返回写数据，否则返回 RAM 数据
    assign rdata1_o = (raddr1_i == `ZeroReg) ? `ZeroWord :
                      ((raddr1_i == waddr_i) && (we_i == `WriteEnable)) ? wdata_i :
                      rdata1_ram;

    // 读端口 2 在访问 x0 时返回零，在同拍写回地址匹配时直接返回写数据，否则返回 RAM 数据
    assign rdata2_o = (raddr2_i == `ZeroReg) ? `ZeroWord :
                      ((raddr2_i == waddr_i) && (we_i == `WriteEnable)) ? wdata_i :
                      rdata2_ram;

endmodule
