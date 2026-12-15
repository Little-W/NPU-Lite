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
// 模块名称: ctrl
// 功能描述: 流水线控制模块
//           根据执行单元（EXU）、中断控制器（CLINT）、冒险检测单元（HDU）
//           与指令保留栈（IRS）请求，生成全局 PC 重定向、冲刷与各级停顿信号。
// ============================================================================
module ctrl #(
    parameter int PIPELINE_STAGES = 5   // 流水线级数（3/4/5）
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // EXU 提供的跳转重定向与执行级停顿请求
    input  logic                        jump_flag_i,
    input  logic [`INST_ADDR_WIDTH-1:0] jump_addr_i,
    input  logic                        stall_flag_ex_i,
    input  logic                        atom_opt_busy_i,    // 原子操作/记分牌忙信号

    // CLINT 提供的异常/中断冲刷请求
    input  logic                        flush_flag_clint_i,

    // HDU 与 IRS 提供的流水线停顿请求
    input  logic                        stall_flag_hdu_i,
    input  logic                        stall_flag_irs_i,

    // 输出到各流水级的停顿与冲刷控制总线
    output logic [   `CU_BUS_WIDTH-1:0] stall_flag_o,

    // 输出到取指/PC 的重定向控制
    output logic                        jump_flag_o,
    output logic [`INST_ADDR_WIDTH-1:0] jump_addr_o
);

    logic none_data_hazard_stall;
    logic stall_id;

    assign none_data_hazard_stall = stall_flag_ex_i;
    assign stall_id               = stall_flag_ex_i | stall_flag_hdu_i;

    // 合并跳转重定向输出（执行级停顿时抑制本拍跳转）
    assign jump_addr_o = jump_addr_i;
    assign jump_flag_o = jump_flag_i & ~none_data_hazard_stall;

    // 组合生成各流水级停顿与冲刷标志位
    always_comb begin
        stall_flag_o                    = {`CU_BUS_WIDTH{1'b0}};
        stall_flag_o[`CU_STALL_IF]      = stall_flag_irs_i;
        stall_flag_o[`CU_STALL_ID]      = stall_id;
        stall_flag_o[`CU_FLUSH]         = jump_flag_o | flush_flag_clint_i;
        stall_flag_o[`CU_STALL_DISPATCH] = stall_flag_ex_i;
    end

endmodule
