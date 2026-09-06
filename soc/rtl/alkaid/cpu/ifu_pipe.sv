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

// 将指令向译码模块传递
module ifu_pipe #(
    parameter int PIPELINE_STAGES = 5,
    parameter bit ENABLE_RV64 = 1'b0,
    parameter bit ENABLE_C    = 1'b0,
    parameter bit ENABLE_BPU_ENHANCED = 1'b0,
    parameter int BPU_GHR_BITS = 2
) (

    input wire clk,
    input wire rst_n,

    input wire [`INST_DATA_WIDTH-1:0] inst_i,      // 指令内容
    input wire [`INST_ADDR_WIDTH-1:0] inst_addr_i, // 指令地址
    input wire                        inst_len_2_i,
    input wire                        pred_taken_i,
    input wire                        is_pred_branch_i, // 是否为预测分支指令
    input wire                        is_pred_jalr_i,
    input wire [`INST_ADDR_WIDTH-1:0] pred_target_i,
    input wire [BPU_GHR_BITS-1:0]     pred_ghr_i,

    input wire flush_flag_i,  // 流水线冲刷标志
    input wire inst_valid_i,  // 指令有效信号
    input wire stall_i,       // stall 信号，为 1 时触发器不更新

    output wire [`INST_DATA_WIDTH-1:0] inst_o,      // 指令内容
    output wire [`INST_ADDR_WIDTH-1:0] inst_addr_o, // 指令地址
    output wire                        inst_len_2_o,
    output wire                        pred_taken_o,
    output wire                        is_pred_branch_o,  // 输出到ID/EXU的预测分支标志
    output wire                        is_pred_jalr_o,
    output wire [`INST_ADDR_WIDTH-1:0] pred_target_o,
    output wire [BPU_GHR_BITS-1:0]     pred_ghr_o,
    output wire                        inst_valid_o       // 输出指令有效信号
);

    // 所有配置都保留指令响应寄存位置；三级配置中，该位置同时作为 IF/EX 寄存位置
    // 译码与发射在这些寄存器之后以组合方式进行
    wire [`INST_DATA_WIDTH-1:0] registered_inst;
    wire [`INST_ADDR_WIDTH-1:0] registered_inst_addr;
    wire                        registered_inst_len_2;
    wire                        registered_pred_taken;
    wire                        registered_is_pred_branch;
    wire                        registered_is_pred_jalr;
    wire [`INST_ADDR_WIDTH-1:0] registered_pred_target;
    wire [BPU_GHR_BITS-1:0]     registered_pred_ghr;
    wire                        registered_inst_valid;

    // 直接使用flush_flag_i，不再寄存
    wire                        flush_en = flush_flag_i;
    wire                        payload_update_en = !stall_i;
    // 将较晚得到的跳转地址修正转换为本地有效位，该有效位在刷新沿后立即屏蔽 IF/ID 有效位
    // 下一沿如果 stall 仍未解除则保持气泡，stall 解除后再接收跳转地址修正后的新取指项
    wire                        flush_pending;
    gnrl_dff #(1) flush_pending_ff (
        .clk  (clk),
        .rst_n(rst_n),
        .dnxt (flush_en),
        .qout (flush_pending)
    );
    // 当前刷新不进入有效寄存器的 CE 和 D 输入，只有一拍后寄存的跳转修正有效位可以强制更新这些寄存器
    wire                        valid_update_en =
        payload_update_en | flush_pending;
    wire                        inst_valid_r;
    wire                        visible_inst_valid =
        inst_valid_r && !flush_pending;

    // 储存指令内容
    wire [`INST_DATA_WIDTH-1:0] inst_r;
    gnrl_dffl #(`INST_DATA_WIDTH) inst_ff (
        .clk  (clk),
        .lden (!stall_i),       // 当stall_i为1时不更新
        .dnxt (inst_i),
        .qout (inst_r)
    );

    wire [`INST_ADDR_WIDTH-1:0] inst_addr;
    gnrl_dffl #(`INST_ADDR_WIDTH) inst_addr_ff (
        .clk  (clk),
        .lden (!stall_i),       // 当stall_i为1时不更新
        .dnxt (inst_addr_i),
        .qout (inst_addr)
    );
    assign registered_inst_addr = inst_addr;

    generate
        if (ENABLE_C) begin : gen_c_pipe
            wire inst_len_2_r;
            gnrl_dffl #(1) inst_len_2_ff (
                .clk  (clk),
                .lden (!stall_i),
                .dnxt (inst_len_2_i),
                .qout (inst_len_2_r)
            );
            assign registered_inst_len_2 = inst_len_2_r;

            wire [`INST_DATA_WIDTH-1:0] decomp_inst;
            rvc_decompressor #(
                .ENABLE_RV64(ENABLE_RV64)
            ) u_rvc_decompressor (
                .inst_i(inst_r[15:0]),
                .inst_o(decomp_inst)
            );
            assign registered_inst = inst_len_2_r ? decomp_inst : inst_r;
        end else begin : gen_no_c_pipe
            assign registered_inst = inst_r;
            assign registered_inst_len_2 = 1'b0;
        end
    endgenerate

    wire is_pred_branch_r;
    gnrl_dffl #(1) is_pred_branch_ff (
        .clk  (clk),
        .lden (payload_update_en),
        .dnxt (is_pred_branch_i),
        .qout (is_pred_branch_r)
    );
    assign registered_is_pred_branch =
        visible_inst_valid && is_pred_branch_r;

    wire is_pred_jalr_r;
    gnrl_dffl #(1) is_pred_jalr_ff (
        .clk  (clk),
        .lden (payload_update_en),
        .dnxt (is_pred_jalr_i),
        .qout (is_pred_jalr_r)
    );
    assign registered_is_pred_jalr = visible_inst_valid && is_pred_jalr_r;

    wire [`INST_ADDR_WIDTH-1:0] pred_target_r;
    gnrl_dffl #(`INST_ADDR_WIDTH) pred_target_ff (
        .clk  (clk),
        .lden (!stall_i),
        .dnxt (pred_target_i),
        .qout (pred_target_r)
    );
    assign registered_pred_target = pred_target_r;

    generate
        if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_meta
            wire pred_taken_r;
            gnrl_dffl #(1) pred_taken_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (pred_taken_i),
                .qout (pred_taken_r)
            );
            assign registered_pred_taken =
                visible_inst_valid && pred_taken_r;

            wire [BPU_GHR_BITS-1:0] pred_ghr_r;
            gnrl_dffl #(BPU_GHR_BITS) pred_ghr_ff (
                .clk  (clk),
                .lden (!stall_i),
                .dnxt (pred_ghr_i),
                .qout (pred_ghr_r)
            );
            assign registered_pred_ghr = pred_ghr_r;
        end else begin : gen_no_enhanced_meta
            assign registered_pred_taken = 1'b0;
            assign registered_pred_ghr = {BPU_GHR_BITS{1'b0}};
        end
    endgenerate

    // 寄存指令有效信号
    gnrl_dfflr #(1) inst_valid_ff (
        .clk  (clk),
        .rst_n(rst_n),
        .lden (valid_update_en),
        .dnxt (payload_update_en ? inst_valid_i : 1'b0),
        .qout (inst_valid_r)
    );
    assign registered_inst_valid = visible_inst_valid;

    assign inst_o = registered_inst;
    assign inst_addr_o = registered_inst_addr;
    assign inst_len_2_o = registered_inst_len_2;
    assign pred_taken_o = registered_pred_taken;
    assign is_pred_branch_o = registered_is_pred_branch;
    assign is_pred_jalr_o = registered_is_pred_jalr;
    assign pred_target_o = registered_pred_target;
    assign pred_ghr_o = registered_pred_ghr;
    assign inst_valid_o = registered_inst_valid;

endmodule
