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

`timescale 1 ns / 1 ps
`include "defines.svh"

// ============================================================================
// 模块名称：agu（地址生成单元）
// 功能说明：根据译码访存控制信息与有效地址，生成字节写掩码、访存类型标志及非对齐异常信号。
//           RV64 与 RV32 特有指令、掩码移位及对齐检查通过 generate 严格隔离。
// ============================================================================
module agu #(
    parameter bit ENABLE_RV64            = 1'b0, // 是否启用 RV64 访存扩展（LWU/LD/SD）
    parameter bit ENABLE_MISALIGNED_DATA = 1'b0  // RV32 下是否允许硬件处理非对齐数据访问
) (
    // 译码与地址输入
    input  logic                           op_mem,             // 当前指令为访存指令有效标志
    input  logic [     `DECINFO_WIDTH-1:0] mem_info,           // 译码后的访存子操作控制位
    input  logic [    `BUS_ADDR_WIDTH-1:0] mem_addr_i,         // ALU 计算得到的有效访存地址

    // 访存类型输出
    output logic                           mem_op_lb_o,        // LB 指令标志
    output logic                           mem_op_lh_o,        // LH 指令标志
    output logic                           mem_op_lw_o,        // LW 指令标志
    output logic                           mem_op_lbu_o,       // LBU 指令标志
    output logic                           mem_op_lhu_o,       // LHU 指令标志
    output logic                           mem_op_lwu_o,       // LWU 指令标志（仅 RV64）
    output logic                           mem_op_ld_o,        // LD 指令标志（仅 RV64）
    output logic                           mem_op_load_o,      // 加载指令总标志
    output logic                           mem_op_store_o,     // 存储指令总标志

    // 地址、写掩码与非对齐异常输出
    output logic [    `BUS_ADDR_WIDTH-1:0] mem_addr_o,         // 门控后的输出访存地址
    output logic [(`BUS_DATA_WIDTH/8)-1:0] mem_wmask_o,        // 字节写使能掩码
    output logic                           misaligned_load_o,  // 加载地址非对齐异常标志
    output logic                           misaligned_store_o  // 存储地址非对齐异常标志
);

    localparam int BUS_BYTES          = `BUS_DATA_WIDTH / 8;
    localparam int BUS_BYTE_IDX_WIDTH = $clog2(BUS_BYTES);

    // 译码控制位拆分
    logic mem_op_lb;
    logic mem_op_lh;
    logic mem_op_lw;
    logic mem_op_lbu;
    logic mem_op_lhu;
    logic mem_op_lwu;
    logic mem_op_ld;
    logic mem_op_sb;
    logic mem_op_sh;
    logic mem_op_sw;
    logic mem_op_sd;

    assign mem_op_lb  = mem_info[`DECINFO_MEM_LB];
    assign mem_op_lh  = mem_info[`DECINFO_MEM_LH];
    assign mem_op_lw  = mem_info[`DECINFO_MEM_LW];
    assign mem_op_lbu = mem_info[`DECINFO_MEM_LBU];
    assign mem_op_lhu = mem_info[`DECINFO_MEM_LHU];
    assign mem_op_sb  = mem_info[`DECINFO_MEM_SB];
    assign mem_op_sh  = mem_info[`DECINFO_MEM_SH];
    assign mem_op_sw  = mem_info[`DECINFO_MEM_SW];

    // RV64/RV32 访存操作码解码隔离
    generate
        if (ENABLE_RV64) begin : gen_rv64_mem_ops
            assign mem_op_lwu = mem_info[`DECINFO_MEM_LWU];
            assign mem_op_ld  = mem_info[`DECINFO_MEM_LD];
            assign mem_op_sd  = mem_info[`DECINFO_MEM_SD];
        end else begin : gen_rv32_mem_ops
            assign mem_op_lwu = 1'b0;
            assign mem_op_ld  = 1'b0;
            assign mem_op_sd  = 1'b0;
        end
    endgenerate

    assign mem_op_lb_o    = mem_op_lb;
    assign mem_op_lh_o    = mem_op_lh;
    assign mem_op_lw_o    = mem_op_lw;
    assign mem_op_lbu_o   = mem_op_lbu;
    assign mem_op_lhu_o   = mem_op_lhu;
    assign mem_op_lwu_o   = mem_op_lwu;
    assign mem_op_ld_o    = mem_op_ld;
    assign mem_op_load_o  = mem_info[`DECINFO_MEM_OP_LOAD];
    assign mem_op_store_o = mem_info[`DECINFO_MEM_OP_STORE];

    // 地址低位字节偏移与有效访存门控
    logic [   `BUS_ADDR_WIDTH-1:0] mem_addr;
    logic [BUS_BYTE_IDX_WIDTH-1:0] mem_addr_index;
    logic                          valid_op;

    assign mem_addr       = mem_addr_i;
    assign mem_addr_index = mem_addr[BUS_BYTE_IDX_WIDTH-1:0];
    assign valid_op       = op_mem;
    assign mem_addr_o     = valid_op ? mem_addr : {`BUS_ADDR_WIDTH{1'b0}};

    // 按总线宽度隔离字节写掩码生成与独热位或合并（避免优先级多路器链）
    // 非对齐访问由 misaligned_* 信号报告，掩码保持自然移位截断结果
    logic [BUS_BYTES-1:0] mem_wmask;

    generate
        if (ENABLE_RV64) begin : gen_rv64_store_masks
            logic [BUS_BYTES-1:0] sb_mask;
            logic [BUS_BYTES-1:0] sh_mask;
            logic [BUS_BYTES-1:0] sw_mask;
            logic [BUS_BYTES-1:0] sd_mask;

            assign sb_mask = 8'b0000_0001 << mem_addr_index;
            assign sh_mask = 8'b0000_0011 << mem_addr_index;
            assign sw_mask = 8'b0000_1111 << mem_addr_index;
            assign sd_mask = 8'b1111_1111;

            assign mem_wmask = ({BUS_BYTES{valid_op & mem_op_sb}} & sb_mask) |
                               ({BUS_BYTES{valid_op & mem_op_sh}} & sh_mask) |
                               ({BUS_BYTES{valid_op & mem_op_sw}} & sw_mask) |
                               ({BUS_BYTES{valid_op & mem_op_sd}} & sd_mask);
        end else begin : gen_rv32_store_masks
            logic [BUS_BYTES-1:0] sb_mask;
            logic [BUS_BYTES-1:0] sh_mask;
            logic [BUS_BYTES-1:0] sw_mask;

            assign sb_mask = 4'b0001 << mem_addr_index;
            assign sh_mask = 4'b0011 << mem_addr_index;
            assign sw_mask = 4'b1111;

            assign mem_wmask = ({BUS_BYTES{valid_op & mem_op_sb}} & sb_mask) |
                               ({BUS_BYTES{valid_op & mem_op_sh}} & sh_mask) |
                               ({BUS_BYTES{valid_op & mem_op_sw}} & sw_mask);
        end
    endgenerate

    assign mem_wmask_o = mem_wmask;

    // 根据架构与访问宽度检查地址对齐异常（RV64/RV32 隔离）
    generate
        if (ENABLE_MISALIGNED_DATA && !ENABLE_RV64) begin : gen_rv32_misaligned_data
            assign misaligned_load_o  = 1'b0;
            assign misaligned_store_o = 1'b0;
        end else if (ENABLE_RV64) begin : gen_rv64_aligned_exception
            assign misaligned_load_o = mem_op_load_o & (
                ((mem_op_lw_o | mem_op_lwu_o) && (mem_addr_o[1:0] != 2'b00)) ||
                (mem_op_ld_o && (mem_addr_o[2:0] != 3'b000)) ||
                ((mem_op_lh_o | mem_op_lhu_o) && (mem_addr_o[0] != 1'b0))
            );

            assign misaligned_store_o = mem_op_store_o & (
                (mem_op_sw && (mem_addr_o[1:0] != 2'b00)) ||
                (mem_op_sd && (mem_addr_o[2:0] != 3'b000)) ||
                (mem_op_sh && (mem_addr_o[0] != 1'b0))
            );
        end else begin : gen_rv32_aligned_exception
            assign misaligned_load_o = mem_op_load_o & (
                (mem_op_lw_o && (mem_addr_o[1:0] != 2'b00)) ||
                ((mem_op_lh_o | mem_op_lhu_o) && (mem_addr_o[0] != 1'b0))
            );

            assign misaligned_store_o = mem_op_store_o & (
                (mem_op_sw && (mem_addr_o[1:0] != 2'b00)) ||
                (mem_op_sh && (mem_addr_o[0] != 1'b0))
            );
        end
    endgenerate

endmodule
