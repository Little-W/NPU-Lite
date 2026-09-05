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

// 除法控制单元 - 管理一个除法器实例
module exu_div #(
    // P3 传输编号是区分 x0、刷新和编号复用的唯一有效依据，该配置中除法器无需保留重复目的寄存器
    parameter bit COMPACT_STAGE3_WADDR = 1'b0
) (
    input wire clk,
    input wire rst_n,
    input wire wb_ready,

    // 指令和操作数输入
    input wire [ `REG_ADDR_WIDTH-1:0] reg_waddr_i,
    input wire [ `REG_DATA_WIDTH-1:0] reg1_rdata_i,
    input wire [ `REG_DATA_WIDTH-1:0] reg2_rdata_i,
    input wire [`COMMIT_ID_WIDTH-1:0] commit_id_i,
    input wire                        stage3_ticket_valid_i,

    // 译码输入
    input wire req_div_i,
    input wire div_op_div_i,
    input wire div_op_divu_i,
    input wire div_op_rem_i,
    input wire div_op_remu_i,
    input wire div_op_word_i,

    // 中断信号
    input wire int_assert_i,

    // 控制输出
    output wire div_stall_flag_o,

    // 寄存器写回接口
    output wire [ `REG_DATA_WIDTH-1:0] reg_wdata_o,
    output wire                        reg_we_o,
    output wire [ `REG_ADDR_WIDTH-1:0] reg_waddr_o,
    output wire [`COMMIT_ID_WIDTH-1:0] commit_id_o,
    output wire                        stage3_ticket_valid_o
);

    // 保存除法指令写回信息
    wire [`REG_ADDR_WIDTH-1:0] saved_div_waddr;
    wire [`COMMIT_ID_WIDTH-1:0] saved_div_commit_id;
    wire saved_div_ticket_valid;

    wire [4:0] div_op_mux;
    wire ctrl_ready;
    wire div_start;

    wire [`REG_DATA_WIDTH-1:0] div_dividend;
    wire [`REG_DATA_WIDTH-1:0] div_divisor;

    // 除法器输出信号
    wire [`REG_DATA_WIDTH-1:0] div_result;
    wire div_busy;
    wire div_valid;

    // 直接使用输入的总除法信号
    wire is_div_op = req_div_i && !int_assert_i;

    wire div_result_pending = div_valid;
    wire div_available = !div_busy && !div_result_pending;
    wire div_wb_accept = div_valid && wb_ready;

    wire [4:0] div_op_mux_data = {div_op_word_i, div_op_remu_i, div_op_rem_i, div_op_divu_i, div_op_div_i};

    assign div_op_mux = div_op_mux_data;
    assign div_dividend = reg1_rdata_i;
    assign div_divisor  = reg2_rdata_i;

    // 保存除法器写回地址和commit_id
    gnrl_dffl #(
        .DW(`REG_ADDR_WIDTH)
    ) saved_div_waddr_dffl (
        .clk  (clk),
        .lden (div_start),
        .dnxt (COMPACT_STAGE3_WADDR ? `ZeroReg : reg_waddr_i),
        .qout (saved_div_waddr)
    );

    gnrl_dffl #(
        .DW(`COMMIT_ID_WIDTH)
    ) saved_div_commit_id_dffl (
        .clk  (clk),
        .lden (div_start),
        .dnxt (commit_id_i),
        .qout (saved_div_commit_id)
    );

    // 刷新后提交编号会复用，因此分配有效位必须随除法器的目的寄存器地址和 commit_id 保存
    // 防止未分配或已取消请求使用数值相同的后续编号使结果生效
    gnrl_dffl #(
        .DW(1)
    ) saved_div_ticket_valid_dffl (
        .clk  (clk),
        .lden (div_start),
        .dnxt (stage3_ticket_valid_i),
        .qout (saved_div_ticket_valid)
    );

    // 流水线 stall 控制逻辑
    assign div_stall_flag_o = is_div_op & ~div_start;
    assign ctrl_ready        = wb_ready || !div_valid;

    // 启动条件：空闲时直接启动；结果刚被写回确认时也允许无气泡接续启动
    assign div_start = is_div_op && (div_available || div_wb_accept);

    // 结果写回数据和地址选择逻辑
    assign reg_wdata_o = div_valid ? div_result : {`REG_DATA_WIDTH{1'b0}};
    assign reg_waddr_o = (div_valid && !COMPACT_STAGE3_WADDR) ?
                         saved_div_waddr : {`REG_ADDR_WIDTH{1'b0}};
    assign commit_id_o = div_valid ? saved_div_commit_id : {`COMMIT_ID_WIDTH{1'b0}};
    assign stage3_ticket_valid_o = div_valid && saved_div_ticket_valid;

    // 结果写回使能控制逻辑
    // rd=x0 请求没有记分牌或提交分配，除法器仍执行操作，但不能以未分配的提交编号向 WBU 报告完成
    assign reg_we_o = div_valid &&
                      (COMPACT_STAGE3_WADDR ? saved_div_ticket_valid :
                       (saved_div_waddr != `ZeroReg));

    div u_div (
        .clk         (clk),
        .rst_n       (rst_n),
        .dividend_i  (div_dividend),
        .divisor_i   (div_divisor),
        .start_i     (div_start),
        .ctrl_ready_i(ctrl_ready),
        .op_i        (div_op_mux),
        .result_o    (div_result),
        .busy_o      (div_busy),
        .valid_o     (div_valid)
    );

endmodule
