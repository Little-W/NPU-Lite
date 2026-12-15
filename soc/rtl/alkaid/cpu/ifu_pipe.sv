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

// IF/ID 级间打拍寄存器模块
// 功能：锁存取指返回的指令、PC、RVC 压缩长度标记及分支预测元数据，并处理 stall 保持与单拍延迟冲刷屏蔽。
//       在三级流水配置中，该级同时承担 IF/EX 边界寄存职责，译码与发射位于其后以组合逻辑完成。
module ifu_pipe #(
    parameter int PIPELINE_STAGES     = 5,    // 流水线级数（3/4/5）
    parameter bit ENABLE_RV64         = 1'b0, // 使能 RV64（用于 RVC 解压器）
    parameter bit ENABLE_C            = 1'b0, // 使能 RVC 16 位压缩指令解压
    parameter bit ENABLE_BPU_ENHANCED = 1'b0, // 使能增强分支预测器元数据通道
    parameter bit ENABLE_BPU          = 1'b1  // 使能分支预测元数据打拍（无 BPU 时隔离）
) (
    input  wire                        clk,
    input  wire                        rst_n,

    // 来自取指/压缩流整理器的输入载荷
    input  wire [`INST_DATA_WIDTH-1:0] inst_i,           // 指令码
    input  wire [`INST_ADDR_WIDTH-1:0] inst_addr_i,      // 指令地址
    input  wire                        inst_len_2_i,     // 压缩指令（2 字节）标志
    input  wire                        pred_taken_i,     // 增强 BPU 预测跳转标志
    input  wire                        is_pred_branch_i, // 预测为条件分支标志
    input  wire                        is_pred_jalr_i,   // 预测为 JALR 标志
    input  wire [`INST_ADDR_WIDTH-1:0] pred_target_i,    // 预测目标地址

    // 流水线控制输入
    input  wire                        flush_flag_i,     // 冲刷标志
    input  wire                        inst_valid_i,     // 输入指令有效标志
    input  wire                        stall_i,          // IF 级停顿标志（高电平时保持寄存器）

    // 输出到 IDU 的打拍结果
    output wire [`INST_DATA_WIDTH-1:0] inst_o,           // 寄存（或解压后）的 32 位指令码
    output wire [`INST_ADDR_WIDTH-1:0] inst_addr_o,      // 寄存后的指令地址
    output wire                        inst_len_2_o,     // 寄存后的压缩指令标志
    output wire                        pred_taken_o,     // 寄存后的预测跳转标志
    output wire                        is_pred_branch_o, // 寄存后的预测条件分支标志
    output wire                        is_pred_jalr_o,   // 寄存后的预测 JALR 标志
    output wire [`INST_ADDR_WIDTH-1:0] pred_target_o,    // 寄存后的预测目标地址
    output wire                        inst_valid_o      // 寄存并经冲刷屏蔽后的指令有效标志
);

    // 内部打拍输出信号
    logic [`INST_DATA_WIDTH-1:0] registered_inst;
    logic [`INST_ADDR_WIDTH-1:0] registered_inst_addr;
    logic                        registered_inst_len_2;
    logic                        registered_pred_taken;
    logic                        registered_is_pred_branch;
    logic                        registered_is_pred_jalr;
    logic [`INST_ADDR_WIDTH-1:0] registered_pred_target;
    logic                        registered_inst_valid;

    // 冲刷与更新使能控制
    // 将较晚到达的 flush_flag_i 打一拍为 flush_pending，避免冲刷组合路径直接进入有效寄存器的 CE/D 端
    logic                        flush_en;
    logic                        payload_update_en;
    logic                        flush_pending;
    logic                        valid_update_en;
    logic                        inst_valid_r;
    logic                        visible_inst_valid;

    assign flush_en           = flush_flag_i;
    assign payload_update_en  = !stall_i;
    assign valid_update_en    = payload_update_en | flush_pending;
    assign visible_inst_valid = inst_valid_r && !flush_pending;

    gnrl_dff #(1) flush_pending_ff (
        .clk  (clk),
        .rst_n(rst_n),
        .dnxt (flush_en),
        .qout (flush_pending)
    );

    // 指令码与指令地址打拍寄存器
    logic [`INST_DATA_WIDTH-1:0] inst_r;
    gnrl_dffl #(`INST_DATA_WIDTH) inst_ff (
        .clk  (clk),
        .lden (payload_update_en),
        .dnxt (inst_i),
        .qout (inst_r)
    );

    logic [`INST_ADDR_WIDTH-1:0] inst_addr_r;
    gnrl_dffl #(`INST_ADDR_WIDTH) inst_addr_ff (
        .clk  (clk),
        .lden (payload_update_en),
        .dnxt (inst_addr_i),
        .qout (inst_addr_r)
    );
    assign registered_inst_addr = inst_addr_r;

    // RVC 压缩指令长度打拍与解压逻辑（未启用 C 扩展时完全隔离）
    generate
        if (ENABLE_C) begin : gen_c_pipe
            logic                        inst_len_2_r;
            logic [`INST_DATA_WIDTH-1:0] decomp_inst;

            gnrl_dffl #(1) inst_len_2_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (inst_len_2_i),
                .qout (inst_len_2_r)
            );
            assign registered_inst_len_2 = inst_len_2_r;

            rvc_decompressor #(
                .ENABLE_RV64(ENABLE_RV64)
            ) u_rvc_decompressor (
                .inst_i(inst_r[15:0]),
                .inst_o(decomp_inst)
            );
            assign registered_inst = inst_len_2_r ? decomp_inst : inst_r;
        end else begin : gen_no_c_pipe
            assign registered_inst       = inst_r;
            assign registered_inst_len_2 = 1'b0;
        end
    endgenerate

    // 基础分支预测元数据打拍（未启用任何 BPU 时完全隔离，不消耗寄存器）
    generate
        if (ENABLE_BPU) begin : gen_bpu_meta
            logic                        is_pred_branch_r;
            logic                        is_pred_jalr_r;
            logic [`INST_ADDR_WIDTH-1:0] pred_target_r;

            gnrl_dffl #(1) is_pred_branch_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (is_pred_branch_i),
                .qout (is_pred_branch_r)
            );
            assign registered_is_pred_branch = visible_inst_valid && is_pred_branch_r;

            gnrl_dffl #(1) is_pred_jalr_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (is_pred_jalr_i),
                .qout (is_pred_jalr_r)
            );
            assign registered_is_pred_jalr = visible_inst_valid && is_pred_jalr_r;

            gnrl_dffl #(`INST_ADDR_WIDTH) pred_target_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (pred_target_i),
                .qout (pred_target_r)
            );
            assign registered_pred_target = pred_target_r;
        end else begin : gen_no_bpu_meta
            assign registered_is_pred_branch = 1'b0;
            assign registered_is_pred_jalr   = 1'b0;
            assign registered_pred_target    = {`INST_ADDR_WIDTH{1'b0}};
        end
    endgenerate

    // 增强分支预测器专用元数据打拍（预测方向）
    generate
        if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_meta
            logic pred_taken_r;

            gnrl_dffl #(1) pred_taken_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (pred_taken_i),
                .qout (pred_taken_r)
            );
            assign registered_pred_taken = visible_inst_valid && pred_taken_r;
        end else begin : gen_no_enhanced_meta
            assign registered_pred_taken = 1'b0;
        end
    endgenerate

    // 指令有效位打拍寄存器
    gnrl_dfflr #(1) inst_valid_ff (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (valid_update_en),
        .dnxt (payload_update_en ? inst_valid_i : 1'b0),
        .qout (inst_valid_r)
    );
    assign registered_inst_valid = visible_inst_valid;

    // 模块输出连接
    assign inst_o           = registered_inst;
    assign inst_addr_o      = registered_inst_addr;
    assign inst_len_2_o     = registered_inst_len_2;
    assign pred_taken_o     = registered_pred_taken;
    assign is_pred_branch_o = registered_is_pred_branch;
    assign is_pred_jalr_o   = registered_is_pred_jalr;
    assign pred_target_o    = registered_pred_target;
    assign inst_valid_o     = registered_inst_valid;

endmodule
