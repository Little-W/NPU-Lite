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
// 模块名称：exu_div（除法执行控制单元）
// 功能说明：封装串行除法器 div，负责管理除法请求握手、流水线 stall 生成、
//           目的寄存器地址/提交编号寄存及写回使能控制。
//           下游 WBU 严格依据 reg_we_o 采样数据与地址，因此输出数据通路无需冗余清零门控。
// ============================================================================
module exu_div #(
    // P3 传输编号是区分 x0、刷新和编号复用的唯一有效依据，该配置中除法器无需保留重复目的寄存器
    parameter bit COMPACT_STAGE3_WADDR = 1'b0
) (
    input  logic                        clk,                    // 系统时钟
    input  logic                        rst_n,                  // 低有效异步复位
    input  logic                        wb_ready,               // 写回级接收就绪信号

    // 指令与操作数输入
    input  logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_i,            // 目的寄存器地址
    input  logic [ `REG_DATA_WIDTH-1:0] reg1_rdata_i,           // 源操作数 1（被除数）
    input  logic [ `REG_DATA_WIDTH-1:0] reg2_rdata_i,           // 源操作数 2（除数）
    input  logic [`COMMIT_ID_WIDTH-1:0] commit_id_i,            // 提交编号
    input  logic                        stage3_ticket_valid_i,  // P3 提交编号有效位

    // 译码控制输入
    input  logic                        req_div_i,              // 除法请求有效
    input  logic                        div_op_div_i,           // DIV 有符号除法
    input  logic                        div_op_divu_i,          // DIVU 无符号除法
    input  logic                        div_op_rem_i,           // REM 有符号取余
    input  logic                        div_op_remu_i,          // REMU 无符号取余
    input  logic                        div_op_word_i,          // RV64 字操作（DIVW/DIVUW/REMW/REMUW）

    // 中断信号
    input  logic                        int_assert_i,           // 中断/异常屏蔽信号

    // 流水线控制输出
    output logic                        div_stall_flag_o,       // 除法器忙碌停顿标志

    // 寄存器写回接口输出
    output logic [ `REG_DATA_WIDTH-1:0] reg_wdata_o,            // 除法写回数据
    output logic                        reg_we_o,               // 寄存器写回使能
    output logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_o,            // 写回目的寄存器地址
    output logic [`COMMIT_ID_WIDTH-1:0] commit_id_o,            // 写回提交编号
    output logic                        stage3_ticket_valid_o   // P3 提交编号有效输出
);

    // 锁存正在执行除法指令的写回元数据（打拍寄存器）
    logic [ `REG_ADDR_WIDTH-1:0] saved_div_waddr;
    logic [`COMMIT_ID_WIDTH-1:0] saved_div_commit_id;
    logic                        saved_div_ticket_valid;

    // 除法器控制与输入信号
    logic [                 4:0] div_op_mux;
    logic                        ctrl_ready;
    logic                        div_start;
    logic [ `REG_DATA_WIDTH-1:0] div_dividend;
    logic [ `REG_DATA_WIDTH-1:0] div_divisor;

    // 除法器输出信号
    logic [ `REG_DATA_WIDTH-1:0] div_result;
    logic                        div_busy;
    logic                        div_valid;

    // 有效除法请求与空闲/无缝接续判断
    logic is_div_op;
    logic div_available;
    logic div_wb_accept;

    assign is_div_op     = req_div_i && !int_assert_i;
    assign div_available = !div_busy && !div_valid;
    assign div_wb_accept = div_valid && wb_ready;

    assign div_op_mux   = {div_op_word_i, div_op_remu_i, div_op_rem_i, div_op_divu_i, div_op_div_i};
    assign div_dividend = reg1_rdata_i;
    assign div_divisor  = reg2_rdata_i;

    // 流水线停顿与启动握手：空闲时直接启动；结果刚被写回确认时允许无气泡接续启动
    assign div_start        = is_div_op && (div_available || div_wb_accept);
    assign div_stall_flag_o = is_div_op && !div_start;
    assign ctrl_ready       = wb_ready || !div_valid;

    // 在除法启动拍锁存目的寄存器地址、提交编号与 P3 票据有效位
    generate
        if (COMPACT_STAGE3_WADDR) begin : gen_compact_waddr
            assign saved_div_waddr = `ZeroReg;
        end else begin : gen_full_waddr
            gnrl_dffl #(
                .DW(`REG_ADDR_WIDTH)
            ) saved_div_waddr_dffl (
                .clk (clk),
                .lden(div_start),
                .dnxt(reg_waddr_i),
                .qout(saved_div_waddr)
            );
        end
    endgenerate

    gnrl_dffl #(
        .DW(`COMMIT_ID_WIDTH)
    ) saved_div_commit_id_dffl (
        .clk (clk),
        .lden(div_start),
        .dnxt(commit_id_i),
        .qout(saved_div_commit_id)
    );

    // 刷新后提交编号会复用，因此分配有效位必须随除法请求保存
    gnrl_dffl #(
        .DW(1)
    ) saved_div_ticket_valid_dffl (
        .clk (clk),
        .lden(div_start),
        .dnxt(stage3_ticket_valid_i),
        .qout(saved_div_ticket_valid)
    );

    // 写回输出：下游仅在 reg_we_o 有效时采样数据/地址/commit_id，省去冗余 0 门控 LUT
    assign reg_wdata_o           = div_result;
    assign reg_waddr_o           = saved_div_waddr;
    assign commit_id_o           = saved_div_commit_id;
    assign stage3_ticket_valid_o = div_valid && saved_div_ticket_valid;

    // rd=x0 请求不分配记分牌或提交槽，除法器仍完成运算但不置位写回使能
    assign reg_we_o = div_valid &&
                      (COMPACT_STAGE3_WADDR ? saved_div_ticket_valid :
                                              (saved_div_waddr != `ZeroReg));

    // 例化底层串行除法器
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
