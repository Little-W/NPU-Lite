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

// 通用寄存器堆（GPR）模块
// 功能：提供 1 写 2 异步读端口，支持同拍写回旁路转发与 x0 恒零语义；
//       采用单存储体双读口（综合映射为单组 1W2R 分布式 RAM）并显式归约 x0/旁路控制，
//       在保证 FPGA 与 ASIC 语义均完全安全的前提下降低 RAM 与多路选择器开销。
module gpr (
    input  wire                       clk,
    input  wire                       rst_n,

    // 来自 WBU 的写回端口
    input  wire                       we_i,        // 写寄存器使能
    input  wire [`REG_ADDR_WIDTH-1:0] waddr_i,     // 写寄存器地址
    input  wire [`REG_DATA_WIDTH-1:0] wdata_i,     // 写寄存器数据

    // 读端口 1（rs1）
    input  wire [`REG_ADDR_WIDTH-1:0] raddr1_i,    // 读寄存器 1 地址
    output wire [`REG_DATA_WIDTH-1:0] rdata1_o,    // 读寄存器 1 数据（含 x0 恒零与写回旁路）
    output wire [`REG_DATA_WIDTH-1:0] rdata1_raw_o,// 读寄存器 1 原始 RAM 数据（供发射级并行前递使用）

    // 读端口 2（rs2）
    input  wire [`REG_ADDR_WIDTH-1:0] raddr2_i,    // 读寄存器 2 地址
    output wire [`REG_DATA_WIDTH-1:0] rdata2_o     // 读寄存器 2 数据（含 x0 恒零与写回旁路）
);

    // 单份 32 项分布式 RAM 提供 1W2R 访问，避免双份镜像导致 LUTRAM 加倍
    logic [`REG_DATA_WIDTH-1:0] regs_rp1 [0:`REG_NUM-1];

    // 写使能保护：复位无效或目的寄存器为 x0 时禁止写入
    logic write_en;
    assign write_en = rst_n && (we_i == `WriteEnable) && (waddr_i != `ZeroReg);

    always_ff @(posedge clk) begin
        if (write_en) begin
            regs_rp1[waddr_i] <= wdata_i;
        end
    end

    // 异步读取两路原始 RAM 数据
    logic [`REG_DATA_WIDTH-1:0] rdata1_ram;
    logic [`REG_DATA_WIDTH-1:0] rdata2_ram;
    assign rdata1_ram   = regs_rp1[raddr1_i];
    assign rdata2_ram   = regs_rp1[raddr2_i];
    assign rdata1_raw_o = rdata1_ram;

    // 提前归约非零判定与同拍旁路使能，使每位数据输出收敛为单一 4 输入 LUT 逻辑
    logic raddr1_nz;
    logic raddr2_nz;
    logic fwd1_en;
    logic fwd2_en;

    assign raddr1_nz = |raddr1_i;
    assign raddr2_nz = |raddr2_i;
    assign fwd1_en   = raddr1_nz && (we_i == `WriteEnable) && (raddr1_i == waddr_i);
    assign fwd2_en   = raddr2_nz && (we_i == `WriteEnable) && (raddr2_i == waddr_i);

    assign rdata1_o = fwd1_en ? wdata_i : (raddr1_nz ? rdata1_ram : `ZeroWord);
    assign rdata2_o = fwd2_en ? wdata_i : (raddr2_nz ? rdata2_ram : `ZeroWord);

endmodule
