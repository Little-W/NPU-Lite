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

// ============================================================================
// 模块名称：exu_csr_unit
// 功能说明：EXU 侧 CSR 组合执行单元
//   完成 CSRRW/CSRRS/CSRRC（含立即数变体）的新值计算与写使能输出。
//   数据通路仅做三选一运算，不再对数据总线重复零门控，由 csr_we_o / csr_reg_we_o
//   统一受 req_csr_i 与 int_assert_i 控制。
// ============================================================================
module exu_csr_unit (
    input  logic                       clk,          // 时钟信号（组合单元保留接口）
    input  logic                       rst_n,        // 异步低有效复位（组合单元保留接口）
    input  logic                       req_csr_i,    // CSR 指令执行请求
    input  logic [`REG_DATA_WIDTH-1:0] csr_op1_i,    // CSR 操作数（rs1 或零扩展 zimm）
    input  logic                       csr_csrrw_i,  // CSRRW/CSRRWI 标志
    input  logic                       csr_csrrs_i,  // CSRRS/CSRRSI 标志
    input  logic                       csr_csrrc_i,  // CSRRC/CSRRCI 标志
    input  logic [`REG_DATA_WIDTH-1:0] csr_rdata_i,  // CSR 当前读出值
    input  logic [`COMMIT_ID_WIDTH-1:0] commit_id_i, // 当前指令提交编号
    input  logic                       csr_we_i,     // CSR 写使能输入
    input  logic                       csr_reg_we_i, // 通用寄存器写使能输入
    input  logic [`BUS_ADDR_WIDTH-1:0] csr_waddr_i,  // CSR 写地址输入
    input  logic [`REG_ADDR_WIDTH-1:0] reg_waddr_i,  // 目的通用寄存器地址输入
    input  logic                       wb_ready_i,   // WBU 写回就绪信号
    input  logic                       int_assert_i, // CLINT 中断/异常冲刷标志
    output logic                       csr_stall_o,  // CSR 单元暂停请求（WBU 满时拉高）
    output logic [`REG_DATA_WIDTH-1:0] csr_wdata_o,  // 计算后的 CSR 写数据
    output logic                       csr_we_o,     // 门控后的 CSR 写使能
    output logic [`BUS_ADDR_WIDTH-1:0] csr_waddr_o,  // CSR 写地址输出
    output logic [`REG_DATA_WIDTH-1:0] reg_wdata_o,  // 写回通用寄存器的旧 CSR 值
    output logic [`REG_ADDR_WIDTH-1:0] reg_waddr_o,  // 目的通用寄存器地址输出
    output logic [`COMMIT_ID_WIDTH-1:0] commit_id_o, // 提交编号透传输出
    output logic                       csr_reg_we_o  // 门控后的通用寄存器写使能
);

    // 吸收未在组合数据通路中使用的保留控制端口，避免 lint 警告
    logic unused_csr_unit_inputs;
    assign unused_csr_unit_inputs = clk ^ rst_n ^ csr_csrrc_i;

    // 仅在有效 CSR 请求且未被中断取消时对外置位写使能
    logic csr_exec_en;
    assign csr_exec_en = req_csr_i && !int_assert_i;

    // 精简三选一 CSR 新值计算（CSRRW / CSRRS / CSRRC），去除多余零门控
    assign csr_wdata_o = csr_csrrw_i ? csr_op1_i :
                         csr_csrrs_i ? (csr_rdata_i | csr_op1_i) :
                                       (csr_rdata_i & ~csr_op1_i);

    // 通用寄存器写回旧 CSR 值直接透传，由 csr_reg_we_o 门控有效性
    assign reg_wdata_o  = csr_rdata_i;
    assign csr_we_o     = csr_exec_en && csr_we_i;
    assign csr_reg_we_o = csr_exec_en && csr_reg_we_i;
    assign csr_waddr_o  = csr_waddr_i;
    assign reg_waddr_o  = reg_waddr_i;
    assign commit_id_o  = commit_id_i;
    assign csr_stall_o  = req_csr_i && !wb_ready_i;

endmodule
