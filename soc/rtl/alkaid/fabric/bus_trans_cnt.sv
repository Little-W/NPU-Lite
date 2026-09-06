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

// bus_trans_cnt 记录 AXI 尚未结束的事务数量，并向仲裁逻辑提供当前和下一周期的忙状态
module bus_trans_cnt #(
    parameter int COUNTER_WIDTH = 4  // 计数器位宽
) (
    input  wire clk,
    input  wire rst_n,

    // transaction_start 与 transaction_end 分别在事务开始和结束时置位；同拍发生时计数不变
    input  wire transaction_start,
    input  wire transaction_end,

    // 输出同时给出寄存器化计数及组合计算的下一值，供上级在本周期决定是否允许新事务进入
    output wire [COUNTER_WIDTH-1:0] outstanding_count,
    output wire [COUNTER_WIDTH-1:0] outstanding_count_nxt,
    output wire has_active_transaction,
    output wire has_active_transaction_nxt
);

    // 仅开始时加一、仅结束时减一、其余两种组合保持计数，以避免同拍开始和结束出现假计数变化
    wire counter_inc = transaction_start & ~transaction_end;
    wire counter_dec = ~transaction_start & transaction_end;
    wire counter_keep = (transaction_start & transaction_end) |
                        (~transaction_start & ~transaction_end);

    assign outstanding_count_nxt =
        ({COUNTER_WIDTH{counter_inc}} & (outstanding_count + {{COUNTER_WIDTH-1{1'b0}}, 1'b1})) |
        ({COUNTER_WIDTH{counter_dec}} & (outstanding_count - {{COUNTER_WIDTH-1{1'b0}}, 1'b1})) |
        ({COUNTER_WIDTH{counter_keep}} & outstanding_count);

    // 任一当前或下一计数大于零时，分别将对应的 has_active_transaction 标志置位
    assign has_active_transaction = outstanding_count > 0;
    assign has_active_transaction_nxt = outstanding_count_nxt > 0;

    // counter_dfflr 在每个时钟周期写入下一计数；复位时清零所有未完成事务记录
    gnrl_dfflr #(
        .DW(COUNTER_WIDTH)
    ) counter_dfflr (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (1'b1),
        .dnxt (outstanding_count_nxt),
        .qout (outstanding_count)
    );

endmodule
