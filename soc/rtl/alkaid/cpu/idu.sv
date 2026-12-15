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

// 指令译码单元（IDU）顶层模块
// 功能：整合指令保留栈（inst_reserve_stack）、纯组合译码器（idu_decode）与可选 ID/EX 打拍级（idu_id_pipe）。
//       - 3/4 级流水线配置：不例化 idu_id_pipe，组合输出译码结果直连 dispatch/EX 边界；
//       - 5 级流水线配置：经 idu_id_pipe 打拍输出，保持原有级间时序与延迟。
module idu #(
    parameter int PIPELINE_STAGES     = 5,    // 流水线级数（3/4/5）
    parameter bit ENABLE_RV64         = 1'b0, // 使能 RV64 指令集
    parameter bit ENABLE_ZBA          = 1'b0, // 使能 Zba 位操作扩展
    parameter bit ENABLE_ZBB          = 1'b0, // 使能 Zbb 位操作扩展
    parameter bit ENABLE_ZBS          = 1'b0, // 使能 Zbs 位操作扩展
    parameter bit ENABLE_ZBC          = 1'b0, // 使能 Zbc 位操作扩展
    parameter bit ENABLE_C            = 1'b0, // 使能 RVC 压缩指令扩展
    parameter bit ENABLE_A            = 1'b0, // 使能原子指令扩展
    parameter bit ENABLE_BPU_ENHANCED = 1'b0  // 使能增强分支预测器元数据
) (
    input  wire clk,
    input  wire rst_n,

    // 来自 IF/ID 寄存器的输入指令与预测元数据
    input  wire [`INST_DATA_WIDTH-1:0]   inst_i,            // 指令码
    input  wire [`INST_ADDR_WIDTH-1:0]   inst_addr_i,       // 指令地址
    input  wire                          inst_len_2_i,      // 16 位压缩指令标志
    input  wire                          pred_taken_i,      // 预测跳转标志
    input  wire                          is_pred_branch_i,  // 预测条件分支标志
    input  wire                          is_pred_jalr_i,    // 预测 JALR 标志
    input  wire [`INST_ADDR_WIDTH-1:0]   pred_target_i,     // 预测目标地址
    input  wire                          inst_valid_i,      // 指令有效标志

    // 来自控制单元的流水线停顿与冲刷标志
    input  wire [`CU_BUS_WIDTH-1:0]      stall_flag_i,

    // 输出到下游发射/执行单元的译码结果
    output wire [`INST_ADDR_WIDTH-1:0]   inst_addr_o,       // 指令地址
    output wire                          inst_len_2_o,      // 压缩指令标志
    output wire                          reg_we_o,          // 写通用寄存器使能
    output wire [`REG_ADDR_WIDTH-1:0]    reg_waddr_o,       // 写通用寄存器地址
    output wire [`REG_ADDR_WIDTH-1:0]    reg1_raddr_o,      // 源寄存器 rs1 地址
    output wire [`REG_ADDR_WIDTH-1:0]    reg2_raddr_o,      // 源寄存器 rs2 地址
    output wire [`REG_ADDR_WIDTH-1:0]    next_reg_waddr_o,  // 提前送 HDU 的下一条 rd 地址
    output wire [`REG_ADDR_WIDTH-1:0]    next_reg1_raddr_o, // 提前送 HDU 的下一条 rs1 地址
    output wire [`REG_ADDR_WIDTH-1:0]    next_reg2_raddr_o, // 提前送 HDU 的下一条 rs2 地址
    output wire                          csr_we_o,          // 写 CSR 使能
    output wire [`REG_DATA_WIDTH-1:0]    dec_imm_o,         // 扩展后的立即数
    output wire [`DECINFO_WIDTH-1:0]     dec_info_bus_o,    // 译码控制信息总线
    output wire                          pred_taken_o,      // 预测跳转标志
    output wire                          is_pred_branch_o,  // 预测条件分支标志
    output wire                          is_pred_jalr_o,    // 预测 JALR 标志
    output wire [`INST_ADDR_WIDTH-1:0]   pred_target_o,     // 预测目标地址
    output wire                          inst_valid_o,      // 指令有效输出
    output wire                          illegal_inst_o,    // 非法指令标志
    output wire [`INST_DATA_WIDTH-1:0]   inst_o,            // 指令码输出
    output wire                          rs1_re_o,          // rs1 读使能
    output wire                          rs2_re_o,          // rs2 读使能
    output wire [`EX_INFO_BUS_WIDTH-1:0] ex_info_bus_o,     // 执行单元路由类别
    output wire                          irs_stall_flag_o   // 指令保留栈满背压信号
);

    // 仅 5 级（或大于 4 级）流水线例化 ID/EX 打拍寄存器
    localparam bit USE_REGISTERED_ID_PIPE = (PIPELINE_STAGES != 3) && (PIPELINE_STAGES != 4);

    // 组合译码器内部连线
    logic [`INST_ADDR_WIDTH-1:0]   id_inst_addr;
    logic                          id_reg_we;
    logic [`REG_ADDR_WIDTH-1:0]    id_reg_waddr;
    logic [`REG_ADDR_WIDTH-1:0]    id_reg1_raddr;
    logic [`REG_ADDR_WIDTH-1:0]    id_reg2_raddr;
    logic                          id_csr_we;
    logic [`REG_DATA_WIDTH-1:0]    id_dec_imm;
    logic [`DECINFO_WIDTH-1:0]     id_dec_info_bus;
    logic                          id_illegal_inst;
    logic                          id_rs1_re;
    logic                          id_rs2_re;
    logic [`EX_INFO_BUS_WIDTH-1:0] id_ex_info_bus;

    // 提前送 HDU 的寄存器编号（不携带数据）
    assign next_reg_waddr_o  = id_reg_waddr;
    assign next_reg1_raddr_o = id_reg1_raddr;
    assign next_reg2_raddr_o = id_reg2_raddr;

    // 指令保留栈输出连线
    logic [`INST_DATA_WIDTH-1:0] fifo_inst;
    logic [`INST_ADDR_WIDTH-1:0] fifo_inst_addr;
    logic                        fifo_inst_len_2;
    logic                        fifo_pred_taken;
    logic                        fifo_is_pred_branch;
    logic                        fifo_is_pred_jalr;
    logic [`INST_ADDR_WIDTH-1:0] fifo_pred_target;
    logic                        fifo_inst_valid;
    logic                        fifo_full;

    // 保留栈控制信号：ID 停顿时暂存，流水线冲刷时清空
    logic stall_idu_req;
    logic push_req;
    logic fifo_stall;
    logic fifo_flush;

    assign irs_stall_flag_o = fifo_full;
    assign stall_idu_req    = stall_flag_i[`CU_STALL_ID];
    assign push_req         = stall_idu_req;
    assign fifo_stall       = stall_idu_req;
    assign fifo_flush       = stall_flag_i[`CU_FLUSH];

    // 指令保留栈例化：P3 使用深度 1 单项暂存器，P4/P5 使用深度 3 环形 FIFO
    inst_reserve_stack #(
        .FIFO_DEPTH          ((PIPELINE_STAGES == 3) ? 1 : 3),
        .ENABLE_C            (ENABLE_C),
        .ENABLE_BPU_ENHANCED (ENABLE_BPU_ENHANCED)
    ) u_inst_reserve_stack (
        .clk              (clk),
        .rst_n            (rst_n),
        .push_req_i       (push_req),
        .fifo_stall_i     (fifo_stall),
        .fifo_flush_i     (fifo_flush),
        .fifo_full_o      (fifo_full),
        .inst_i           (inst_i),
        .inst_addr_i      (inst_addr_i),
        .inst_len_2_i     (inst_len_2_i),
        .pred_taken_i     (pred_taken_i),
        .is_pred_branch_i (is_pred_branch_i),
        .is_pred_jalr_i   (is_pred_jalr_i),
        .pred_target_i    (pred_target_i),
        .inst_valid_i     (inst_valid_i),
        .inst_o           (fifo_inst),
        .inst_addr_o      (fifo_inst_addr),
        .inst_len_2_o     (fifo_inst_len_2),
        .pred_taken_o     (fifo_pred_taken),
        .is_pred_branch_o (fifo_is_pred_branch),
        .is_pred_jalr_o   (fifo_is_pred_jalr),
        .pred_target_o    (fifo_pred_target),
        .inst_valid_o     (fifo_inst_valid)
    );

    // 组合译码器例化
    idu_decode #(
        .ENABLE_RV64 (ENABLE_RV64),
        .ENABLE_ZBA  (ENABLE_ZBA),
        .ENABLE_ZBB  (ENABLE_ZBB),
        .ENABLE_ZBS  (ENABLE_ZBS),
        .ENABLE_ZBC  (ENABLE_ZBC),
        .ENABLE_A    (ENABLE_A)
    ) u_idu_decode (
        .rst_n          (rst_n),
        .inst_i         (fifo_inst),
        .inst_addr_i    (fifo_inst_addr),
        .inst_valid_i   (fifo_inst_valid),
        .reg1_raddr_o   (id_reg1_raddr),
        .reg2_raddr_o   (id_reg2_raddr),
        .rs1_re_o       (id_rs1_re),
        .rs2_re_o       (id_rs2_re),
        .dec_imm_o      (id_dec_imm),
        .dec_info_bus_o (id_dec_info_bus),
        .inst_addr_o    (id_inst_addr),
        .reg_we_o       (id_reg_we),
        .reg_waddr_o    (id_reg_waddr),
        .csr_we_o       (id_csr_we),
        .illegal_inst_o (id_illegal_inst),
        .ex_info_bus_o  (id_ex_info_bus)
    );

    // 级间打拍与输出选择：P3/P4 组合直出并彻底移除 idu_id_pipe，P5 经 idu_id_pipe 打拍输出
    generate
        if (USE_REGISTERED_ID_PIPE) begin : gen_registered_id_issue
            idu_id_pipe #(
                .PIPELINE_STAGES     (PIPELINE_STAGES),
                .ENABLE_RV64         (ENABLE_RV64),
                .ENABLE_C            (ENABLE_C),
                .ENABLE_BPU_ENHANCED (ENABLE_BPU_ENHANCED)
            ) u_idu_id_pipe (
                .clk              (clk),
                .rst_n            (rst_n),
                .inst_i           (fifo_inst),
                .inst_addr_i      (id_inst_addr),
                .inst_len_2_i     (fifo_inst_len_2),
                .reg_we_i         (id_reg_we),
                .reg_waddr_i      (id_reg_waddr),
                .reg1_raddr_i     (id_reg1_raddr),
                .reg2_raddr_i     (id_reg2_raddr),
                .rs1_re           (id_rs1_re),
                .rs2_re           (id_rs2_re),
                .csr_we_i         (id_csr_we),
                .dec_info_bus_i   (id_dec_info_bus),
                .dec_imm_i        (id_dec_imm),
                .pred_taken_i     (fifo_pred_taken),
                .is_pred_branch_i (fifo_is_pred_branch),
                .is_pred_jalr_i   (fifo_is_pred_jalr),
                .pred_target_i    (fifo_pred_target),
                .inst_valid_i     (fifo_inst_valid),
                .illegal_inst_i   (id_illegal_inst),
                .ex_info_bus_i    (id_ex_info_bus),
                .stall_flag_i     (stall_flag_i),
                .inst_addr_o      (inst_addr_o),
                .inst_len_2_o     (inst_len_2_o),
                .reg_we_o         (reg_we_o),
                .reg_waddr_o      (reg_waddr_o),
                .reg1_raddr_o     (reg1_raddr_o),
                .reg2_raddr_o     (reg2_raddr_o),
                .csr_we_o         (csr_we_o),
                .dec_imm_o        (dec_imm_o),
                .dec_info_bus_o   (dec_info_bus_o),
                .pred_taken_o     (pred_taken_o),
                .is_pred_branch_o (is_pred_branch_o),
                .is_pred_jalr_o   (is_pred_jalr_o),
                .pred_target_o    (pred_target_o),
                .inst_valid_o     (inst_valid_o),
                .illegal_inst_o   (illegal_inst_o),
                .inst_o           (inst_o),
                .rs1_re_o         (rs1_re_o),
                .rs2_re_o         (rs2_re_o),
                .ex_info_bus_o    (ex_info_bus_o)
            );
        end else begin : gen_direct_decode_issue
            // P3/P4 直接输出组合译码结果，控制使能位以 fifo_inst_valid 门控
            assign inst_addr_o      = id_inst_addr;
            assign inst_len_2_o     = fifo_inst_len_2;
            assign reg_we_o         = fifo_inst_valid && id_reg_we;
            assign reg_waddr_o      = id_reg_waddr;
            assign reg1_raddr_o     = id_reg1_raddr;
            assign reg2_raddr_o     = id_reg2_raddr;
            assign csr_we_o         = fifo_inst_valid && id_csr_we;
            assign dec_imm_o        = id_dec_imm;
            assign dec_info_bus_o   = id_dec_info_bus;
            assign pred_taken_o     = fifo_inst_valid && fifo_pred_taken;
            assign is_pred_branch_o = fifo_inst_valid && fifo_is_pred_branch;
            assign is_pred_jalr_o   = fifo_inst_valid && fifo_is_pred_jalr;
            assign pred_target_o    = fifo_pred_target;
            assign inst_valid_o     = fifo_inst_valid;
            assign illegal_inst_o   = fifo_inst_valid && id_illegal_inst;
            assign inst_o           = fifo_inst;
            assign rs1_re_o         = fifo_inst_valid && id_rs1_re;
            assign rs2_re_o         = fifo_inst_valid && id_rs2_re;
            assign ex_info_bus_o    = id_ex_info_bus;
        end
    endgenerate

endmodule
