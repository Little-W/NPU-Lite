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

// ID/EX 级间打拍寄存器模块（供 5 级流水线使用）
// 功能：锁存译码后的控制字、立即数、寄存器编号及分支预测元数据，支持停顿保持与单拍延迟冲刷屏蔽。
//       本模块仅使用标准可综合 RTL 寄存器（不含厂商原语、综合属性与仿真延时），并按参数隔离 RV64/C/增强 BPU 字段。
//       5 级流水下，DECINFO_GRP_BUS（3 位）及冒险/地址关键字段（reg_waddr/reg1_raddr/reg2_raddr/reg_we/
//       rs1_re/rs2_re/ex_info_bus/illegal_inst）采用直出触发器以消除输出 MUX 延迟，其余宽载荷维持共享
//       双 Bank 乒乓结构，将 stall_flag_i 的 CE 扇出控制在极小规模。
module idu_id_pipe #(
    parameter int PIPELINE_STAGES     = 5,    // 流水线级数
    parameter bit ENABLE_RV64         = 1'b0, // 使能 RV64
    parameter bit ENABLE_C            = 1'b0, // 使能 RVC 压缩指令
    parameter bit ENABLE_BPU_ENHANCED = 1'b0  // 使能增强分支预测器元数据
) (
    input  wire                          clk,
    input  wire                          rst_n,

    // 来自译码器与保留栈的输入载荷
    input  wire [`INST_ADDR_WIDTH-1:0]   inst_addr_i,      // 指令地址
    input  wire                          inst_len_2_i,     // 压缩指令标志
    input  wire                          reg_we_i,         // 写通用寄存器使能
    input  wire [`REG_ADDR_WIDTH-1:0]    reg_waddr_i,      // 写通用寄存器地址
    input  wire [`REG_ADDR_WIDTH-1:0]    reg1_raddr_i,     // rs1 地址
    input  wire [`REG_ADDR_WIDTH-1:0]    reg2_raddr_i,     // rs2 地址
    input  wire                          csr_we_i,         // 写 CSR 使能
    input  wire [`DECINFO_WIDTH-1:0]     dec_info_bus_i,   // 译码控制信息总线
    input  wire [`REG_DATA_WIDTH-1:0]    dec_imm_i,        // 立即数
    input  wire                          pred_taken_i,     // 预测跳转标志
    input  wire                          is_pred_branch_i, // 预测条件分支标志
    input  wire                          is_pred_jalr_i,   // 预测 JALR 标志
    input  wire [`INST_ADDR_WIDTH-1:0]   pred_target_i,    // 预测目标地址
    input  wire                          inst_valid_i,     // 指令有效输入
    input  wire                          illegal_inst_i,   // 非法指令输入
    input  wire [`INST_DATA_WIDTH-1:0]   inst_i,           // 指令码输入
    input  wire                          rs1_re,           // rs1 读使能
    input  wire                          rs2_re,           // rs2 读使能
    input  wire [`EX_INFO_BUS_WIDTH-1:0] ex_info_bus_i,    // 执行单元类型

    // 来自控制单元的停顿与冲刷总线
    input  wire [`CU_BUS_WIDTH-1:0]      stall_flag_i,

    // 输出到执行/发射级的打拍结果
    output wire [`INST_ADDR_WIDTH-1:0]   inst_addr_o,      // 指令地址
    output wire                          inst_len_2_o,     // 压缩指令标志
    output wire                          reg_we_o,         // 写通用寄存器使能
    output wire [`REG_ADDR_WIDTH-1:0]    reg_waddr_o,      // 写通用寄存器地址
    output wire [`REG_ADDR_WIDTH-1:0]    reg1_raddr_o,     // rs1 地址
    output wire [`REG_ADDR_WIDTH-1:0]    reg2_raddr_o,     // rs2 地址
    output wire                          csr_we_o,         // 写 CSR 使能
    output wire [`REG_DATA_WIDTH-1:0]    dec_imm_o,        // 立即数
    output wire [`DECINFO_WIDTH-1:0]     dec_info_bus_o,   // 译码控制信息总线
    output wire                          pred_taken_o,     // 预测跳转标志
    output wire                          is_pred_branch_o, // 预测条件分支标志
    output wire                          is_pred_jalr_o,   // 预测 JALR 标志
    output wire [`INST_ADDR_WIDTH-1:0]   pred_target_o,    // 预测目标地址
    output wire                          inst_valid_o,     // 指令有效输出
    output wire                          illegal_inst_o,   // 非法指令输出
    output wire [`INST_DATA_WIDTH-1:0]   inst_o,           // 指令码输出
    output wire                          rs1_re_o,         // rs1 读使能输出
    output wire                          rs2_re_o,         // rs2 读使能输出
    output wire [`EX_INFO_BUS_WIDTH-1:0] ex_info_bus_o     // 执行单元类型输出
);

    // 停顿与单拍延迟冲刷控制
    logic flush_en;
    logic stall_en;
    logic payload_update_en;
    logic flush_pending;
    logic inst_valid;
    logic visible_inst_valid;

    assign flush_en           = stall_flag_i[`CU_FLUSH];
    assign stall_en           = stall_flag_i[`CU_STALL_ID];
    assign payload_update_en  = ~stall_en;
    assign visible_inst_valid = inst_valid && !flush_pending;

    gnrl_dff #(1) flush_pending_ff (
        .clk  (clk),
        .rst_n(rst_n),
        .dnxt (flush_en),
        .qout (flush_pending)
    );

    // 指令有效位：显式 D 端反馈表达（单级 LUT 直驱 FDCE/D），消除 FDCE/CE 建立惩罚与额外反相
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            inst_valid <= 1'b0;
        end else begin
            inst_valid <= stall_en ? (inst_valid & ~flush_pending) : inst_valid_i;
        end
    end
    assign inst_valid_o = visible_inst_valid;

    // 内部打拍载荷汇总信号
    logic [`INST_ADDR_WIDTH-1:0]   inst_addr_q;
    logic                          inst_len_2_q;
    logic                          reg_we_q;
    logic [`REG_ADDR_WIDTH-1:0]    reg_waddr_q;
    logic [`REG_ADDR_WIDTH-1:0]    reg1_raddr_q;
    logic [`REG_ADDR_WIDTH-1:0]    reg2_raddr_q;
    logic                          csr_we_q;
    logic [`DECINFO_WIDTH-1:0]     dec_info_bus_q;
    logic [`REG_DATA_WIDTH-1:0]    dec_imm_q;
    logic                          pred_taken_q;
    logic                          is_pred_branch_q;
    logic                          is_pred_jalr_q;
    logic [`INST_ADDR_WIDTH-1:0]   pred_target_q;
    logic                          illegal_inst_q;
    logic [`INST_DATA_WIDTH-1:0]   inst_q;
    logic                          rs1_re_q;
    logic                          rs2_re_q;
    logic [`EX_INFO_BUS_WIDTH-1:0] ex_info_bus_q;

    generate
        if (PIPELINE_STAGES == 5) begin : gen_p5_pingpong_pipe
            // 5 级流水共享双 Bank 乒乓选择位：仅 1 位翻转触发器，显式 D 端更新避免映射至高扇出网络
            logic payload_bank_sel_q;
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    payload_bank_sel_q <= 1'b0;
                end else begin
                    payload_bank_sel_q <= stall_en ? payload_bank_sel_q : ~payload_bank_sel_q;
                end
            end

            // DECINFO_GRP_BUS（低 3 位）直出触发器：不经输出 MUX，保持到 dispatch 的最小发射延迟
            for (genvar grp_bit = 0; grp_bit < `DECINFO_GRP_WIDTH; grp_bit = grp_bit + 1) begin : gen_dec_grp_ff
                logic grp_bit_q;
                always_ff @(posedge clk) begin
                    grp_bit_q <= stall_en ? grp_bit_q : dec_info_bus_i[grp_bit];
                end
                assign dec_info_bus_q[grp_bit] = grp_bit_q;
            end

            // 冒险检测与寄存器地址关键字段直出触发器（22 位）：不经双 Bank 输出 MUX，
            // 使 reg_waddr/reg1_raddr/reg2_raddr/ex_info_bus 零 LUT 直出，缩短到 HDU/dispatch/DTCM 的关键路径；
            // 与 payload_bank_sel_q(1) 及 dec_grp_ff(3) 合计仅 26 位受 stall_en 控制，维持低扇出 CE
            logic                          reg_we_direct_q;
            logic [`REG_ADDR_WIDTH-1:0]    reg_waddr_direct_q;
            logic [`REG_ADDR_WIDTH-1:0]    reg1_raddr_direct_q;
            logic [`REG_ADDR_WIDTH-1:0]    reg2_raddr_direct_q;
            logic                          rs1_re_direct_q;
            logic                          rs2_re_direct_q;
            logic [`EX_INFO_BUS_WIDTH-1:0] ex_info_bus_direct_q;
            logic                          illegal_inst_direct_q;

            always_ff @(posedge clk) begin
                reg_we_direct_q       <= stall_en ? reg_we_direct_q       : reg_we_i;
                reg_waddr_direct_q    <= stall_en ? reg_waddr_direct_q    : reg_waddr_i;
                reg1_raddr_direct_q   <= stall_en ? reg1_raddr_direct_q   : reg1_raddr_i;
                reg2_raddr_direct_q   <= stall_en ? reg2_raddr_direct_q   : reg2_raddr_i;
                rs1_re_direct_q       <= stall_en ? rs1_re_direct_q       : rs1_re;
                rs2_re_direct_q       <= stall_en ? rs2_re_direct_q       : rs2_re;
                ex_info_bus_direct_q  <= stall_en ? ex_info_bus_direct_q  : ex_info_bus_i;
                illegal_inst_direct_q <= stall_en ? illegal_inst_direct_q : illegal_inst_i;
            end

            assign reg_we_q       = reg_we_direct_q;
            assign reg_waddr_q    = reg_waddr_direct_q;
            assign reg1_raddr_q   = reg1_raddr_direct_q;
            assign reg2_raddr_q   = reg2_raddr_direct_q;
            assign rs1_re_q       = rs1_re_direct_q;
            assign rs2_re_q       = rs2_re_direct_q;
            assign ex_info_bus_q  = ex_info_bus_direct_q;
            assign illegal_inst_q = illegal_inst_direct_q;

            // 译码信息高位（含所有可能触发同步复位提取的细粒度操作位）：双 Bank 乒乓存储，
            // 写控制仅依赖寄存后的 payload_bank_sel_q，完全脱离 stall_flag_i 关键路径
            for (genvar dec_info_bit = `DECINFO_GRP_WIDTH;
                 dec_info_bit < `DECINFO_WIDTH;
                 dec_info_bit = dec_info_bit + 1) begin : gen_dec_info_ff
                if (!ENABLE_RV64 &&
                    ((dec_info_bit == `DECINFO_ALU_WORD) ||
                     (dec_info_bit == `DECINFO_ALU_ZEXT32))) begin : gen_rv32_const
                    assign dec_info_bus_q[dec_info_bit] = 1'b0;
                end else begin : gen_payload_ff
                    logic bit_bank0_q;
                    logic bit_bank1_q;
                    always_ff @(posedge clk) begin
                        if (payload_bank_sel_q) begin
                            bit_bank0_q <= dec_info_bus_i[dec_info_bit];
                        end else begin
                            bit_bank1_q <= dec_info_bus_i[dec_info_bit];
                        end
                    end
                    assign dec_info_bus_q[dec_info_bit] =
                        payload_bank_sel_q ? bit_bank1_q : bit_bank0_q;
                end
            end

            // 双 Bank 乒乓宽载荷寄存器（写使能仅依赖 payload_bank_sel_q，零 stall_flag_i 路径）
            logic [`INST_ADDR_WIDTH-1:0] inst_addr_bank0_q;
            logic [`INST_ADDR_WIDTH-1:0] inst_addr_bank1_q;
            logic                        csr_we_bank0_q;
            logic                        csr_we_bank1_q;
            logic [`REG_DATA_WIDTH-1:0]  dec_imm_bank0_q;
            logic [`REG_DATA_WIDTH-1:0]  dec_imm_bank1_q;
            logic                        is_pred_branch_bank0_q;
            logic                        is_pred_branch_bank1_q;
            logic                        is_pred_jalr_bank0_q;
            logic                        is_pred_jalr_bank1_q;
            logic [`INST_ADDR_WIDTH-1:0] pred_target_bank0_q;
            logic [`INST_ADDR_WIDTH-1:0] pred_target_bank1_q;
            logic [`INST_DATA_WIDTH-1:0] inst_bank0_q;
            logic [`INST_DATA_WIDTH-1:0] inst_bank1_q;

            always_ff @(posedge clk) begin
                if (payload_bank_sel_q) begin
                    inst_addr_bank0_q      <= inst_addr_i;
                    csr_we_bank0_q         <= csr_we_i;
                    dec_imm_bank0_q        <= dec_imm_i;
                    is_pred_branch_bank0_q <= is_pred_branch_i;
                    is_pred_jalr_bank0_q   <= is_pred_jalr_i;
                    pred_target_bank0_q    <= pred_target_i;
                    inst_bank0_q           <= inst_i;
                end else begin
                    inst_addr_bank1_q      <= inst_addr_i;
                    csr_we_bank1_q         <= csr_we_i;
                    dec_imm_bank1_q        <= dec_imm_i;
                    is_pred_branch_bank1_q <= is_pred_branch_i;
                    is_pred_jalr_bank1_q   <= is_pred_jalr_i;
                    pred_target_bank1_q    <= pred_target_i;
                    inst_bank1_q           <= inst_i;
                end
            end

            assign inst_addr_q      = payload_bank_sel_q ? inst_addr_bank1_q      : inst_addr_bank0_q;
            assign csr_we_q         = payload_bank_sel_q ? csr_we_bank1_q         : csr_we_bank0_q;
            assign dec_imm_q        = payload_bank_sel_q ? dec_imm_bank1_q        : dec_imm_bank0_q;
            assign is_pred_branch_q = payload_bank_sel_q ? is_pred_branch_bank1_q : is_pred_branch_bank0_q;
            assign is_pred_jalr_q   = payload_bank_sel_q ? is_pred_jalr_bank1_q   : is_pred_jalr_bank0_q;
            assign pred_target_q    = payload_bank_sel_q ? pred_target_bank1_q    : pred_target_bank0_q;
            assign inst_q           = payload_bank_sel_q ? inst_bank1_q           : inst_bank0_q;

            // RVC 压缩指令长度标志（未启用 C 扩展时恒零）
            if (ENABLE_C) begin : gen_c_inst_len_2
                logic inst_len_2_bank0_q;
                logic inst_len_2_bank1_q;
                always_ff @(posedge clk) begin
                    if (payload_bank_sel_q) begin
                        inst_len_2_bank0_q <= inst_len_2_i;
                    end else begin
                        inst_len_2_bank1_q <= inst_len_2_i;
                    end
                end
                assign inst_len_2_q = payload_bank_sel_q ? inst_len_2_bank1_q : inst_len_2_bank0_q;
            end else begin : gen_no_c_inst_len_2
                assign inst_len_2_q = 1'b0;
            end

            // 增强分支预测器专用元数据打拍
            if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_meta
                logic pred_taken_bank0_q;
                logic pred_taken_bank1_q;
                always_ff @(posedge clk) begin
                    if (payload_bank_sel_q) begin
                        pred_taken_bank0_q <= pred_taken_i;
                    end else begin
                        pred_taken_bank1_q <= pred_taken_i;
                    end
                end
                assign pred_taken_q = payload_bank_sel_q ? pred_taken_bank1_q : pred_taken_bank0_q;
            end else begin : gen_no_enhanced_meta
                assign pred_taken_q = 1'b0;
            end
        end else begin : gen_standard_pipe
            // 非 5 级配置：保留单 Bank 载荷寄存器
            gnrl_dffl_dmux #(`INST_ADDR_WIDTH) inst_addr_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (inst_addr_i),
                .qout (inst_addr_q)
            );

            if (ENABLE_C) begin : gen_c_inst_len_2
                gnrl_dffl #(1) inst_len_2_ff (
                    .clk  (clk),
                    .lden (payload_update_en),
                    .dnxt (inst_len_2_i),
                    .qout (inst_len_2_q)
                );
            end else begin : gen_no_c_inst_len_2
                assign inst_len_2_q = 1'b0;
            end

            gnrl_dffl_dmux #(1) reg_we_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (reg_we_i),
                .qout (reg_we_q)
            );

            gnrl_dffl_dmux #(`REG_ADDR_WIDTH) reg_waddr_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (reg_waddr_i),
                .qout (reg_waddr_q)
            );

            gnrl_dffl_dmux #(`REG_ADDR_WIDTH) reg1_raddr_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (reg1_raddr_i),
                .qout (reg1_raddr_q)
            );

            gnrl_dffl_dmux #(`REG_ADDR_WIDTH) reg2_raddr_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (reg2_raddr_i),
                .qout (reg2_raddr_q)
            );

            gnrl_dffl #(1) csr_we_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (csr_we_i),
                .qout (csr_we_q)
            );

            for (genvar dec_info_bit = 0;
                 dec_info_bit < `DECINFO_WIDTH;
                 dec_info_bit = dec_info_bit + 1) begin : gen_dec_info_ff
                if (!ENABLE_RV64 &&
                    ((dec_info_bit == `DECINFO_ALU_WORD) ||
                     (dec_info_bit == `DECINFO_ALU_ZEXT32))) begin : gen_rv32_const
                    assign dec_info_bus_q[dec_info_bit] = 1'b0;
                end else begin : gen_payload_ff
                    logic bit_q;
                    always_ff @(posedge clk) begin
                        if (payload_update_en) begin
                            bit_q <= dec_info_bus_i[dec_info_bit];
                        end
                    end
                    assign dec_info_bus_q[dec_info_bit] = bit_q;
                end
            end

            gnrl_dffl_dmux #(`REG_DATA_WIDTH) dec_imm_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (dec_imm_i),
                .qout (dec_imm_q)
            );

            gnrl_dffl_dmux #(1) is_pred_branch_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (is_pred_branch_i),
                .qout (is_pred_branch_q)
            );

            gnrl_dffl #(1) is_pred_jalr_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (is_pred_jalr_i),
                .qout (is_pred_jalr_q)
            );

            gnrl_dffl_dmux #(`INST_ADDR_WIDTH) pred_target_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (pred_target_i),
                .qout (pred_target_q)
            );

            if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_meta
                gnrl_dffl_dmux #(1) pred_taken_ff (
                    .clk  (clk),
                    .lden (payload_update_en),
                    .dnxt (pred_taken_i),
                    .qout (pred_taken_q)
                );
            end else begin : gen_no_enhanced_meta
                assign pred_taken_q = 1'b0;
            end

            gnrl_dffl_dmux #(1) illegal_inst_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (illegal_inst_i),
                .qout (illegal_inst_q)
            );

            gnrl_dffl_dmux #(`INST_DATA_WIDTH) inst_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (inst_i),
                .qout (inst_q)
            );

            gnrl_dffl_dmux #(1) rs1_re_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (rs1_re),
                .qout (rs1_re_q)
            );

            gnrl_dffl_dmux #(1) rs2_re_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (rs2_re),
                .qout (rs2_re_q)
            );

            gnrl_dffl_dmux #(`EX_INFO_BUS_WIDTH) ex_info_bus_ff (
                .clk  (clk),
                .lden (payload_update_en),
                .dnxt (ex_info_bus_i),
                .qout (ex_info_bus_q)
            );
        end
    endgenerate

    // 输出端口连接（控制使能类输出受 visible_inst_valid 门控）
    assign inst_addr_o      = inst_addr_q;
    assign inst_len_2_o     = inst_len_2_q;
    assign reg_we_o         = visible_inst_valid && reg_we_q;
    assign reg_waddr_o      = reg_waddr_q;
    assign reg1_raddr_o     = reg1_raddr_q;
    assign reg2_raddr_o     = reg2_raddr_q;
    assign csr_we_o         = visible_inst_valid && csr_we_q;
    assign dec_imm_o        = dec_imm_q;
    assign dec_info_bus_o   = dec_info_bus_q;
    assign pred_taken_o     = ENABLE_BPU_ENHANCED ? (visible_inst_valid && pred_taken_q) : 1'b0;
    assign is_pred_branch_o = visible_inst_valid && is_pred_branch_q;
    assign is_pred_jalr_o   = visible_inst_valid && is_pred_jalr_q;
    assign pred_target_o    = pred_target_q;
    assign illegal_inst_o   = visible_inst_valid && illegal_inst_q;
    assign inst_o           = inst_q;
    assign rs1_re_o         = visible_inst_valid && rs1_re_q;
    assign rs2_re_o         = visible_inst_valid && rs2_re_q;
    assign ex_info_bus_o    = ex_info_bus_q;

endmodule
