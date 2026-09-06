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

// 流水线控制模块
// 根据执行单元、CLINT 和 HDU 请求生成 PC 修正、刷新和 stall 信号
module ctrl #(
    parameter int PIPELINE_STAGES = 5
) (

    input wire clk,
    input wire rst_n,

    // EXU 提供的跳转处理和异常刷新请求
    input wire                        jump_flag_i,
    input wire [`INST_ADDR_WIDTH-1:0] jump_addr_i,
    input wire                        stall_flag_ex_i,
    input wire                        atom_opt_busy_i,  // 原子操作忙信号

    // CLINT 提供的中断刷新请求
    input wire flush_flag_clint_i,  // 输入 CLINT 产生的中断刷新请求

    // HDU 提供的流水线 stall 请求
    input wire stall_flag_hdu_i,

    input wire stall_flag_irs_i,  // 指令保留栈 FIFO stall 信号

    output wire [`CU_BUS_WIDTH-1:0] stall_flag_o,

    // 输出到 PC 寄存器的 stall 和刷新控制
    output wire                        jump_flag_o,
    output wire [`INST_ADDR_WIDTH-1:0] jump_addr_o

);

    wire none_data_hazard_stall = stall_flag_ex_i;

    // 合并跳转、异常和中断请求，生成唯一的 PC 修正条件
    assign jump_addr_o                      = jump_addr_i;
    assign jump_flag_o                      = jump_flag_i & ~none_data_hazard_stall;

    // 分别输出 stall 和刷新状态，避免两类控制在下游混用
    wire stall_id = stall_flag_ex_i | stall_flag_hdu_i;
    // P3 由 IRS 直接接收被阻塞的译码项，直到双项 FIFO 已满；P4/P5 保持 FIFO 满时的背压
    assign stall_flag_o[`CU_STALL_IF]       = stall_flag_irs_i;
    assign stall_flag_o[`CU_STALL_ID]       = stall_id;
    assign stall_flag_o[`CU_FLUSH]          = jump_flag_o | flush_flag_clint_i;
    assign stall_flag_o[`CU_STALL_DISPATCH] = stall_flag_ex_i;

endmodule
