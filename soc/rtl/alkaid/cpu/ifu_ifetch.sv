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

// 取指程序计数器（IFetch）模块
// 功能：维护当前取指 PC，并按“中断 > 条件分支方向恢复 > BRU 通用跳转修正 > 预测跳转 > stall 保持 > 顺序步进”
//       的优先级计算下一拍 PC；同时输出 PC 非对齐标志与常规恢复单拍令牌。
module ifu_ifetch #(
    parameter bit ENABLE_C              = 1'b0, // 使能 RVC 16 位压缩指令
    parameter bit ENABLE_DIRECT_PC_BANK = 1'b0, // 使能五级定宽 BPU 的多 Bank PC 寄存结构
    parameter bit ENABLE_BPU            = 1'b1, // 使能分支预测路径（关闭时隔离预测选择与恢复令牌）
    parameter bit ENABLE_DIRECT_PREDICT = 1'b1, // 使能定宽遗留预测器的直接目标预测通道
    parameter bit ENABLE_COND_RECOVERY  = 1'b1  // 使能增强预测器的条件分支专用恢复地址通道
) (
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire [`INST_ADDR_WIDTH-1:0] reset_pc_i, // 复位启动 PC

    // 执行级通用跳转修正接口（覆盖目标地址预测错误、JAL、JALR 和 fence）
    input  wire                        resolved_jump_flag_i,
    input  wire                        bru_pc_redirect_i,
    input  wire [`INST_ADDR_WIDTH-1:0] resolved_jump_addr_i,

    // 条件分支方向预测错误专用恢复接口（仅定宽增强预测器使用）
    input  wire                        cond_taken_redirect_i,
    input  wire                        cond_rollback_redirect_i,
    input  wire [`INST_ADDR_WIDTH-1:0] direct_cond_pc_i,

    // 中断/异常跳转接口（最高优先级）
    input  wire                        interrupt_jump_flag_i,
    input  wire [`INST_ADDR_WIDTH-1:0] interrupt_jump_addr_i,

    // 分支预测跳转接口（直接预测通道与通用预测通道）
    input  wire                        direct_predict_flag_i,
    input  wire [`INST_ADDR_WIDTH-1:0] direct_predict_addr_i,
    input  wire                        predict_jump_flag_i,
    input  wire [`INST_ADDR_WIDTH-1:0] predict_jump_addr_i,

    // 常规恢复触发输入：本拍 PC 写入 BRU 修正地址或中断入口时置位，打拍后通知 BPU 暂停预测
    input  wire                        normal_recovery_fire_i,
    input  wire                        stall_pc_i,    // 来自 IFU/AXI 的 PC 停顿信号
    input  wire                        axi_arready_i, // AXI 读地址通道握手就绪信号

    // PC 与状态输出
    output wire [`INST_ADDR_WIDTH-1:0] pc_o,                    // 当前对外可见取指 PC
    output wire [`INST_ADDR_WIDTH-1:0] pc_next_o,               // 下一拍目标 PC（组合逻辑）
    output wire [`INST_ADDR_WIDTH-1:0] pc_sequential_o,         // 当前 PC 顺序步进地址
    output wire                        normal_recovery_valid_o, // 打拍后的常规恢复令牌
    output wire                        pc_misaligned_o          // 取指地址非对齐标志
);

    // 主 PC 打拍寄存器与常规恢复令牌寄存器
    logic [`INST_ADDR_WIDTH-1:0] pc_r;
    logic                        normal_recovery_valid_r;
    logic [`INST_ADDR_WIDTH-1:0] pc_nxt;
    logic [`INST_ADDR_WIDTH-1:0] normal_pc_nxt;

    // 流水线停顿或 AXI AR 通道未就绪时，顺序取指保持当前 PC
    logic                        stall_pc_actual;
    logic [`INST_ADDR_WIDTH-1:0] pc_next_seq;
    logic [`INST_ADDR_WIDTH-3:0] pc_word_inc;

    assign stall_pc_actual = stall_pc_i || !axi_arready_i;
    // 并行前缀字递增器：将 30-bit +1 压缩至 3 级 6-LUT，缩短 pc_o -> pc_r 关键路径
    function automatic logic [`INST_ADDR_WIDTH-3:0] fast_inc_word(
        input logic [`INST_ADDR_WIDTH-3:0] w
    );
        localparam int WORD_W  = `INST_ADDR_WIDTH - 2;
        localparam int NUM_GRP = (WORD_W + 4) / 5;
        logic [WORD_W-1:0]  w_inc;
        logic [NUM_GRP-1:0] grp_and;
        logic [NUM_GRP-1:0] grp_cin;
        for (int g = 0; g < NUM_GRP; g = g + 1) begin
            grp_and[g] = 1'b1;
            for (int k = 0; k < 5; k = k + 1) begin
                if ((g * 5 + k) < WORD_W) begin
                    grp_and[g] = grp_and[g] & w[g * 5 + k];
                end
            end
        end
        grp_cin[0] = 1'b1;
        for (int g = 1; g < NUM_GRP; g = g + 1) begin
            grp_cin[g] = grp_cin[g - 1] & grp_and[g - 1];
        end
        for (int i = 0; i < WORD_W; i = i + 1) begin
            int grp_idx;
            int bit_in_grp;
            logic local_and;
            grp_idx    = i / 5;
            bit_in_grp = i % 5;
            local_and  = grp_cin[grp_idx];
            for (int k = 0; k < 5; k = k + 1) begin
                if (k < bit_in_grp) begin
                    local_and = local_and & w[grp_idx * 5 + k];
                end
            end
            w_inc[i] = w[i] ^ local_and;
        end
        fast_inc_word = w_inc;
    endfunction

    assign pc_word_inc     = fast_inc_word(pc_o[`INST_ADDR_WIDTH-1:2]);

    // 顺序步进地址与非对齐检测按是否启用 C 扩展隔离
    generate
        if (ENABLE_C) begin : gen_c_pc_step
            assign pc_next_seq     = {pc_word_inc, 2'b00};
            assign pc_misaligned_o = pc_o[0];
        end else begin : gen_rv32_pc_step
            // 定宽模式下加 4 不改变低两位，复用高位字递增器以省去低两位进位链
            assign pc_next_seq     = {pc_word_inc, pc_o[1:0]};
            assign pc_misaligned_o = |pc_o[1:0];
        end
    endgenerate

    // 各级重定向与预测控制信号按参数隔离，避免未启用 BPU 时生成多余的 32 位多路选择器
    logic                        direct_cond_pc_select;
    logic                        bru_recovery_fire;
    logic                        direct_predict_accept;
    logic [`INST_ADDR_WIDTH-1:0] recovery_pc;
    logic [`INST_ADDR_WIDTH-1:0] predict_or_hold_pc;
    logic                        recovery_pc_select;

    assign bru_recovery_fire = bru_pc_redirect_i;

    generate
        if (ENABLE_COND_RECOVERY) begin : gen_cond_recovery_mux
            assign direct_cond_pc_select =
                cond_taken_redirect_i || cond_rollback_redirect_i;
            assign recovery_pc =
                interrupt_jump_flag_i ? interrupt_jump_addr_i :
                direct_cond_pc_select ? direct_cond_pc_i :
                                        resolved_jump_addr_i;
            assign recovery_pc_select =
                interrupt_jump_flag_i || direct_cond_pc_select || bru_recovery_fire;
        end else begin : gen_no_cond_recovery_mux
            assign direct_cond_pc_select = 1'b0;
            assign recovery_pc =
                interrupt_jump_flag_i ? interrupt_jump_addr_i :
                                        resolved_jump_addr_i;
            assign recovery_pc_select =
                interrupt_jump_flag_i || bru_recovery_fire;
        end

        if (ENABLE_BPU) begin : gen_bpu_predict_mux
            assign predict_or_hold_pc =
                predict_jump_flag_i ? predict_jump_addr_i :
                stall_pc_actual     ? pc_o :
                                      pc_next_seq;
        end else begin : gen_no_bpu_predict_mux
            assign predict_or_hold_pc =
                stall_pc_actual ? pc_o : pc_next_seq;
        end

        if (ENABLE_DIRECT_PREDICT) begin : gen_direct_predict_mux
            assign direct_predict_accept =
                direct_predict_flag_i &&
                !interrupt_jump_flag_i &&
                !bru_recovery_fire;
            assign normal_pc_nxt =
                recovery_pc_select ? recovery_pc : predict_or_hold_pc;
            assign pc_nxt =
                direct_predict_accept ? direct_predict_addr_i : normal_pc_nxt;
        end else begin : gen_no_direct_predict_mux
            assign direct_predict_accept = 1'b0;
            assign normal_pc_nxt =
                recovery_pc_select ? recovery_pc : predict_or_hold_pc;
            assign pc_nxt = normal_pc_nxt;
        end
    endgenerate

    // PC 打拍寄存器实现：五级定宽 BPU 模式采用多 Bank 选择结构，其余模式使用单 PC 寄存器
    generate
        if (ENABLE_DIRECT_PC_BANK) begin : gen_direct_pc_bank
            localparam logic [1:0] PC_BANK_NORMAL = 2'b00;
            localparam logic [1:0] PC_BANK_PRED   = 2'b01;
            localparam logic [1:0] PC_BANK_COND   = 2'b10;
            localparam logic [1:0] PC_BANK_HOLD   = 2'b11;

            logic [`INST_ADDR_WIDTH-1:0] predict_pc_r;
            logic [`INST_ADDR_WIDTH-1:0] cond_pc_r;
            logic [`INST_ADDR_WIDTH-1:0] hold_pc_r;
            logic [1:0]                  pc_bank_sel_r;
            logic [1:0]                  pc_bank_sel_nxt;
            logic [`INST_ADDR_WIDTH-1:0] background_pc_nxt;
            logic [`INST_ADDR_WIDTH-1:0] banked_pc;

            // 主 PC 寄存器只接收较早到达的中断、BRU 通用跳转或顺序步进地址
            assign background_pc_nxt =
                interrupt_jump_flag_i ? interrupt_jump_addr_i :
                resolved_jump_flag_i  ? resolved_jump_addr_i :
                                        pc_next_seq;

            always_comb begin
                pc_bank_sel_nxt = PC_BANK_NORMAL;
                if (interrupt_jump_flag_i) begin
                    pc_bank_sel_nxt = PC_BANK_NORMAL;
                end else if (cond_rollback_redirect_i || cond_taken_redirect_i) begin
                    pc_bank_sel_nxt = PC_BANK_COND;
                end else if (resolved_jump_flag_i) begin
                    pc_bank_sel_nxt = PC_BANK_NORMAL;
                end else if (direct_predict_flag_i || predict_jump_flag_i) begin
                    pc_bank_sel_nxt = PC_BANK_PRED;
                end else if (stall_pc_actual) begin
                    pc_bank_sel_nxt = PC_BANK_HOLD;
                end
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    pc_r                    <= reset_pc_i;
                    pc_bank_sel_r           <= PC_BANK_NORMAL;
                    normal_recovery_valid_r <= 1'b0;
                end else begin
                    pc_r                    <= background_pc_nxt;
                    pc_bank_sel_r           <= pc_bank_sel_nxt;
                    normal_recovery_valid_r <= normal_recovery_fire_i;
                end
            end

            // 并行锁存预测目标、条件恢复地址和保持 PC，降低主 PC 选择器关键路径
            always_ff @(posedge clk) begin
                predict_pc_r <= direct_predict_flag_i ?
                                direct_predict_addr_i :
                                predict_jump_addr_i;
                cond_pc_r    <= direct_cond_pc_i;
                hold_pc_r    <= pc_o;
            end

            always_comb begin
                case (pc_bank_sel_r)
                    PC_BANK_PRED: banked_pc = predict_pc_r;
                    PC_BANK_COND: banked_pc = cond_pc_r;
                    PC_BANK_HOLD: banked_pc = hold_pc_r;
                    default:      banked_pc = pc_r;
                endcase
            end

            assign pc_o                    = banked_pc;
            assign normal_recovery_valid_o = normal_recovery_valid_r;
        end else begin : gen_single_pc_bank
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    pc_r <= reset_pc_i;
                end else begin
                    pc_r <= pc_nxt;
                end
            end

            // 未启用 BPU 时不需要常规恢复令牌触发器，直接置零
            if (ENABLE_BPU) begin : gen_recovery_token_ff
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        normal_recovery_valid_r <= 1'b0;
                    end else begin
                        normal_recovery_valid_r <= normal_recovery_fire_i;
                    end
                end
                assign normal_recovery_valid_o = normal_recovery_valid_r;
            end else begin : gen_no_recovery_token_ff
                assign normal_recovery_valid_r = 1'b0;
                assign normal_recovery_valid_o = 1'b0;
            end

            assign pc_o = pc_r;
        end
    endgenerate

    assign pc_next_o       = pc_nxt;
    assign pc_sequential_o = pc_next_seq;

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
