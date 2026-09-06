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

// IFetch 管理取指 PC，并按异常、跳转地址修正、预测和 stall 的优先级更新该寄存器
module ifu_ifetch #(
    parameter bit ENABLE_C = 1'b0,
    parameter bit ENABLE_DIRECT_PC_BANK = 1'b0
) (

    input wire clk,
    input wire rst_n,

    // 该输入表示执行级已确认的通用跳转地址修正
    // 它覆盖目标地址预测错误、JAL、JALR 和 fence，不用于条件分支方向预测错误
    input wire                        resolved_jump_flag_i,
    // BRU 已确认上述跳转需要把 IFU PC 改为实际下一条取指地址
    input wire                        bru_pc_redirect_i,
    input wire [`INST_ADDR_WIDTH-1:0] resolved_jump_addr_i,
    // 条件分支方向预测错误使用两个专用输入
    // cond_taken 表示预测不跳转而实际跳转
    // cond_rollback 表示预测跳转而实际不跳转
    input wire                        cond_taken_redirect_i,
    input wire                        cond_rollback_redirect_i,
    input wire [`INST_ADDR_WIDTH-1:0] direct_cond_pc_i,
    input wire                        interrupt_jump_flag_i,
    input wire [`INST_ADDR_WIDTH-1:0] interrupt_jump_addr_i,
    input wire                        direct_predict_flag_i,
    input wire [`INST_ADDR_WIDTH-1:0] direct_predict_addr_i,
    input wire                        predict_jump_flag_i,
    input wire [`INST_ADDR_WIDTH-1:0] predict_jump_addr_i,
    // IFU 在本时钟沿将 PC 写为预测错误修正地址或中断入口时，置位该输入
    // normal_recovery_valid_o 将该事件寄存一拍后输出
    // 下一周期，固定宽度增强 BPU 将其作为 suspend_after_jump_token_i
    // 此时 pc_o 已经是寄存后的修正地址或中断入口，BPU 可用该地址的 PC+4 更新查询状态
    input wire                        normal_recovery_fire_i,
    input wire                        stall_pc_i,    // PC stall 信号
    input wire                        axi_arready_i, // AXI 读地址通道 ready 信号

    output wire [`INST_ADDR_WIDTH-1:0] pc_o,  // PC指针
    output wire [`INST_ADDR_WIDTH-1:0] pc_next_o,
    output wire [`INST_ADDR_WIDTH-1:0] pc_sequential_o,
    output wire                        normal_recovery_valid_o,
    // 输出：非对齐取指信号
    output wire pc_misaligned_o
);

    // pc_r 保存当前取指 PC，组合逻辑计算下一周期的 PC
    reg  [`INST_ADDR_WIDTH-1:0] pc_r;
    reg                         normal_recovery_valid_r;
    wire [`INST_ADDR_WIDTH-1:0] pc_nxt;
    wire [`INST_ADDR_WIDTH-1:0] normal_pc_nxt;

    // 流水线请求 stall 或 AXI 读地址通道未 ready 时，IFetch 停止推进普通 PC
    wire                        stall_pc_actual = stall_pc_i || !axi_arready_i;
    // pc_next_seq 根据指令宽度计算顺序执行的下一条 PC
    wire [`INST_ADDR_WIDTH-1:0] pc_next_seq;

    generate
        if (ENABLE_C) begin : gen_c_pc_step
            wire [`INST_ADDR_WIDTH-1:0] pc_next_word =
                {pc_o[`INST_ADDR_WIDTH-1:2] + {{(`INST_ADDR_WIDTH-3){1'b0}}, 1'b1}, 2'b00};

            assign pc_next_seq = pc_next_word;
            assign pc_misaligned_o = pc_o[0];
        end else begin : gen_rv32_pc_step
            assign pc_next_seq = pc_o + `INST_ADDR_WIDTH'd4;
            assign pc_misaligned_o = |pc_o[1:0];
        end
    endgenerate

    // 中断、已确认的跳转地址修正和预测结果都可能在本拍更新 PC
    // 优先级为中断、条件分支方向预测错误、BRU 跳转地址修正、预测地址、stall 和顺序地址
    // AXI AR 通道未完成握手时，只有选择预测地址或当前 PC 的路径才进入 stall
    wire direct_cond_pc_select =
        cond_taken_redirect_i || cond_rollback_redirect_i;
    // 顶层保证 BRU 的通用跳转地址修正与条件分支方向预测错误不会同时出现
    // 本块直接使用 BRU 已确认的跳转地址修正事件，不重复接入条件分支比较结果
    wire bru_recovery_fire = bru_pc_redirect_i;
    wire direct_predict_accept =
        direct_predict_flag_i &&
        !interrupt_jump_flag_i &&
        !bru_recovery_fire;

    // recovery_pc 在中断入口、条件分支实际下一条地址和 BRU 实际下一条地址中选择
    // 最后一级选择器再在修正地址、预测地址、stall 时的当前 PC 和顺序地址中选择
    // 预测地址只经过最后一级选择器，优先级保持为中断、条件分支错误、BRU 修正、预测、stall、顺序地址
    wire [`INST_ADDR_WIDTH-1:0] recovery_pc =
        interrupt_jump_flag_i ? interrupt_jump_addr_i :
        direct_cond_pc_select ? direct_cond_pc_i :
                                resolved_jump_addr_i;
    wire [`INST_ADDR_WIDTH-1:0] predict_or_hold_pc =
        predict_jump_flag_i ? predict_jump_addr_i :
        stall_pc_actual ? pc_o :
                          pc_next_seq;

    wire recovery_pc_select =
        interrupt_jump_flag_i || direct_cond_pc_select || bru_recovery_fire;

    assign normal_pc_nxt = recovery_pc_select ? recovery_pc :
                                                predict_or_hold_pc;
    assign pc_nxt =
        direct_predict_accept ? direct_predict_addr_i : normal_pc_nxt;

    generate
        if (ENABLE_DIRECT_PC_BANK) begin : gen_direct_pc_bank
            localparam logic [1:0] PC_BANK_NORMAL = 2'b00;
            localparam logic [1:0] PC_BANK_PRED   = 2'b01;
            localparam logic [1:0] PC_BANK_COND   = 2'b10;
            localparam logic [1:0] PC_BANK_HOLD   = 2'b11;

            reg [`INST_ADDR_WIDTH-1:0] predict_pc_r;
            reg [`INST_ADDR_WIDTH-1:0] cond_pc_r;
            reg [`INST_ADDR_WIDTH-1:0] hold_pc_r;
            reg [1:0] pc_bank_sel_r;

            // 主 PC 寄存器只接收较早形成或已寄存的下一条地址
            // 条件分支恢复地址和预测地址分别保存在并行寄存器中
            // 没有预测请求时，预测地址寄存器采样当前可见 PC
            // AXI 读地址通道未接收新地址时，该寄存器提供暂存 PC
            // 该结构避免增加一组 32 位寄存器，AXI 接收状态只控制窄选择器
            wire [`INST_ADDR_WIDTH-1:0] background_pc_nxt =
                interrupt_jump_flag_i ? interrupt_jump_addr_i :
                resolved_jump_flag_i ? resolved_jump_addr_i :
                pc_next_seq;

            reg [1:0] pc_bank_sel_nxt;
            always_comb begin
                pc_bank_sel_nxt = PC_BANK_NORMAL;
                if (interrupt_jump_flag_i) begin
                    pc_bank_sel_nxt = PC_BANK_NORMAL;
                end else if (cond_rollback_redirect_i) begin
                    pc_bank_sel_nxt = PC_BANK_COND;
                end else if (cond_taken_redirect_i) begin
                    pc_bank_sel_nxt = PC_BANK_COND;
                end else if (resolved_jump_flag_i) begin
                    pc_bank_sel_nxt = PC_BANK_NORMAL;
                end else if (direct_predict_flag_i ||
                             predict_jump_flag_i) begin
                    pc_bank_sel_nxt = PC_BANK_PRED;
                end else if (stall_pc_actual) begin
                    pc_bank_sel_nxt = PC_BANK_HOLD;
                end
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    pc_r <= `PC_RESET_ADDR;
                    pc_bank_sel_r <= PC_BANK_NORMAL;
                    normal_recovery_valid_r <= 1'b0;
                end else begin
                    pc_r <= background_pc_nxt;
                    pc_bank_sel_r <= pc_bank_sel_nxt;
                    normal_recovery_valid_r <= normal_recovery_fire_i;
                end
            end

            always_ff @(posedge clk) begin
                predict_pc_r <= direct_predict_flag_i ?
                    direct_predict_addr_i :
                    predict_jump_addr_i;
                cond_pc_r <= direct_cond_pc_i;
                hold_pc_r <= pc_o;
            end

            reg [`INST_ADDR_WIDTH-1:0] banked_pc;
            always_comb begin
                case (pc_bank_sel_r)
                    PC_BANK_PRED:   banked_pc = predict_pc_r;
                    PC_BANK_COND:   banked_pc = cond_pc_r;
                    PC_BANK_HOLD:   banked_pc = hold_pc_r;
                    default:        banked_pc = pc_r;
                endcase
            end
            assign pc_o = banked_pc;
        end else begin : gen_single_pc_bank
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    pc_r <= `PC_RESET_ADDR;
                    normal_recovery_valid_r <= 1'b0;
                end else begin
                    pc_r <= pc_nxt;
                    normal_recovery_valid_r <= normal_recovery_fire_i;
                end
            end

            assign pc_o = pc_r;
        end
    endgenerate

    assign pc_next_o = pc_nxt;
    // pc_sequential_o 始终由当前对外可见的已寄存取指地址 pc_o 加一条指令长度得到
    // 地址修正后，它不使用未寄存的 BRU 跳转地址
    assign pc_sequential_o = pc_next_seq;
    assign normal_recovery_valid_o = normal_recovery_valid_r;

`ifndef SYNTHESIS
`ifndef DISABLE_SV_ASSERTION
    always @(posedge clk) begin
        if (rst_n === 1'b1) begin
            assert (!(cond_taken_redirect_i && cond_rollback_redirect_i))
                else $error("conditional redirects overlap");
            if (interrupt_jump_flag_i) begin
                assert (pc_nxt == interrupt_jump_addr_i)
                    else $error("interrupt PC priority mismatch");
            end else if (direct_cond_pc_select) begin
                assert (pc_nxt == direct_cond_pc_i)
                    else $error("conditional PC select mismatch");
            end else if (bru_recovery_fire) begin
                assert (pc_nxt == resolved_jump_addr_i)
                    else $error("recovery PC priority mismatch");
            end
        end
    end
`endif
`endif

endmodule
