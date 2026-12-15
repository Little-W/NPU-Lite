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
// 模块名称：exu_bypass_bank
// 功能说明：EXU 本地结果旁路寄存器组与条件分支快速比较单元
// 设计要点：
//   1. 寄存最近完成的 ALU（双 Bank 乒乓）、LSU 与 MUL 结果，供执行级指令直接
//      前递，缩短寄存器堆回写相关停顿。
//   2. 复用 ALU/LSU 预选数据通路给本地条件分支比较器，消除重复 2:1 选择树。
//   3. RV32 本地条件分支比较采用 4 组并行字节比较 + 两级平衡归约，缩短进位链。
// ============================================================================
module exu_bypass_bank #(
    parameter bit ENABLE_MISALIGNED_DATA      = 1'b0,                  // 非对齐访存使能
    parameter bit USE_ASSOC_BYPASS_SELECT     = ENABLE_MISALIGNED_DATA,// 结合型旁路选择树使能
    // P3/P4 复用 ALU 比较标志，仅在保留本地分支比较器时生成下方比较电路
    parameter bit ENABLE_LOCAL_BRANCH_COMPARE = 1'b1
) (
    input  logic                         clk,                     // 系统时钟
    input  logic                         rst_n,                   // 低有效异步复位

    // 各执行单元写回旁路银行的写端口
    input  logic                         alu_write_en_i,          // ALU 旁路写使能
    input  logic                         alu_write_bank_i,        // ALU 双 Bank 写选择
    input  logic [`REG_DATA_WIDTH-1:0]   alu_write_data_i,        // ALU 旁路写入数据
    input  logic                         lsu_write_en_i,          // LSU 旁路写使能
    input  logic [`REG_DATA_WIDTH-1:0]   lsu_write_data_i,        // LSU 旁路写入数据
    input  logic                         mul_write_en_i,          // MUL 旁路写使能
    input  logic [`REG_DATA_WIDTH-1:0]   mul_write_data_i,        // MUL 旁路写入数据

    // 操作数 1/2 旁路来源编码与 ALU Bank 选择
    input  logic [`BYPASS_SRC_WIDTH-1:0] bypass_src_op1_i,        // op1 旁路源（NONE/ALU/LSU/MUL）
    input  logic [`BYPASS_SRC_WIDTH-1:0] bypass_src_op2_i,        // op2 旁路源（NONE/ALU/LSU/MUL）
    input  logic                         bypass_bank_op1_i,       // op1 读取 ALU Bank 号
    input  logic                         bypass_bank_op2_i,       // op2 读取 ALU Bank 号

    // 本地条件分支比较输入
    input  logic [`REG_DATA_WIDTH-1:0]   branch_raw_op1_i,        // 未旁路分支源操作数 1
    input  logic [`REG_DATA_WIDTH-1:0]   branch_raw_op2_i,        // 未旁路分支源操作数 2
    input  logic [1:0]                   branch_compare_mode_i,   // 分支比较模式（00无/01等/10有符号小/11无符号小）
    input  logic                         branch_compare_invert_i, // 分支比较结果取反标志

    // 旁路输出与分支判定输出
    output logic [`REG_DATA_WIDTH-1:0]   bypass_data_op1_o,       // op1 旁路输出数据
    output logic [`REG_DATA_WIDTH-1:0]   bypass_data_op2_o,       // op2 旁路输出数据
    output logic [`REG_DATA_WIDTH-1:0]   lsu_bypass_data_o,       // LSU 最近一次写回旁路数据
    output logic                         cond_branch_taken_o,     // 本地条件分支跳转判定结果
    output logic                         alu_bypass_bank_o        // 当前 ALU 写 Bank 透传
);

    // ========================================================================
    // 1. 旁路打拍寄存器组（ALU 双 Bank、LSU 单 Bank、MUL 单 Bank）
    // ========================================================================
    logic [`REG_DATA_WIDTH-1:0] alu_bank0;
    logic [`REG_DATA_WIDTH-1:0] alu_bank1;
    logic [`REG_DATA_WIDTH-1:0] lsu_bank0;
    logic [7:0]                 lsu_bank0_lo;
    logic [7:0]                 lsu_bank0_byte1;
    logic [`REG_DATA_WIDTH-17:0] lsu_bank0_hi;
    logic [`REG_DATA_WIDTH-1:0] mul_bank0;

    assign alu_bypass_bank_o = alu_write_bank_i;

    always_ff @(posedge clk) begin
        if (alu_write_en_i) begin
            if (alu_write_bank_i) begin
                alu_bank1 <= alu_write_data_i;
            end else begin
                alu_bank0 <= alu_write_data_i;
            end
        end

        if (lsu_write_en_i) begin
            lsu_bank0_lo <= lsu_write_data_i[7:0];
        end

        if (mul_write_en_i) begin
            mul_bank0 <= mul_write_data_i;
        end
    end

    // 对字节 1 及高位字保留异步复位，避免符号扩展全 1 被综合为高建立时间的同步置位端
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lsu_bank0_byte1 <= 8'b0;
            lsu_bank0_hi    <= {(`REG_DATA_WIDTH-16){1'b0}};
        end else if (lsu_write_en_i) begin
            lsu_bank0_byte1 <= lsu_write_data_i[15:8];
            lsu_bank0_hi    <= lsu_write_data_i[`REG_DATA_WIDTH-1:16];
        end
    end

    assign lsu_bank0         = {lsu_bank0_hi, lsu_bank0_byte1, lsu_bank0_lo};
    assign lsu_bypass_data_o = lsu_bank0;

    // ========================================================================
    // 2. 共享两级 6-LUT 预选数据通路（将原始操作数折叠进第一级 LUT5）
    //    bypass_src 编码：00=NONE（原操作数）, 01=ALU, 10=LSU, 11=MUL
    // ========================================================================
    logic [`REG_DATA_WIDTH-1:0] none_or_alu_op1;
    logic [`REG_DATA_WIDTH-1:0] none_or_alu_op2;
    logic [`REG_DATA_WIDTH-1:0] lsu_or_mul_op1;
    logic [`REG_DATA_WIDTH-1:0] lsu_or_mul_op2;

    // 第一级并行：5 输入单级 LUT5 完成 NONE/ALU0/ALU1 选择，LUT3 完成 LSU/MUL 选择
    assign none_or_alu_op1 = bypass_src_op1_i[0] ?
        (bypass_bank_op1_i ? alu_bank1 : alu_bank0) : branch_raw_op1_i;
    assign none_or_alu_op2 = bypass_src_op2_i[0] ?
        (bypass_bank_op2_i ? alu_bank1 : alu_bank0) : branch_raw_op2_i;
    assign lsu_or_mul_op1  = bypass_src_op1_i[0] ? mul_bank0 : lsu_bank0;
    assign lsu_or_mul_op2  = bypass_src_op2_i[0] ? mul_bank0 : lsu_bank0;

    // ========================================================================
    // 3. 本地条件分支快速比较器（复用 none_or_alu_op1/2，2 级 LUT 完成前递选择）
    // ========================================================================
    generate
        if (ENABLE_LOCAL_BRANCH_COMPARE) begin : gen_local_branch_compare
            // HDU 保证 MUL->Branch 在写回前停顿，因此分支前递来源仅含 NONE/ALU/LSU
            logic [`REG_DATA_WIDTH-1:0] branch_compare_op1;
            logic [`REG_DATA_WIDTH-1:0] branch_compare_op2;
            logic                       branch_compare_eq;
            logic                       branch_compare_lt_unsigned;

            assign branch_compare_op1 =
                bypass_src_op1_i[1] ? lsu_bank0 : none_or_alu_op1;
            assign branch_compare_op2 =
                bypass_src_op2_i[1] ? lsu_bank0 : none_or_alu_op2;

            logic cond_branch_taken;
            if (`REG_DATA_WIDTH == 32) begin : gen_balanced_branch_compare_rv32
                // RV32：使用原生 32 位进位链并行比较（面向 7-Series CARRY4），
                // 有符号比较通过翻转 MSB 复用同一条无符号比较链，消除字节级联后的 4 级 LUT 归约树
                logic        branch_is_eq_mode;
                logic        branch_is_lt_signed;
                logic [31:0] branch_lt_op1;
                logic [31:0] branch_lt_op2;

                assign branch_is_eq_mode   = (branch_compare_mode_i == 2'b01);
                assign branch_is_lt_signed = (branch_compare_mode_i == 2'b10);

                assign branch_lt_op1 = {
                    branch_compare_op1[31] ^ branch_is_lt_signed,
                    branch_compare_op1[30:0]
                };
                assign branch_lt_op2 = {
                    branch_compare_op2[31] ^ branch_is_lt_signed,
                    branch_compare_op2[30:0]
                };

                assign branch_compare_eq          = (branch_compare_op1 == branch_compare_op2);
                assign branch_compare_lt_unsigned = (branch_lt_op1 < branch_lt_op2);

                assign cond_branch_taken =
                    (branch_compare_mode_i == 2'b00) ? 1'b0 :
                    ((branch_is_eq_mode ? branch_compare_eq : branch_compare_lt_unsigned) ^
                     branch_compare_invert_i);
            end else begin : gen_legacy_branch_compare_other_width
                // RV64：通用宽度减法比较器
                logic [`REG_DATA_WIDTH:0] branch_compare_sub;
                logic                     branch_compare_signs_differ;
                logic                     branch_compare_lt_signed;

                assign branch_compare_sub = {1'b0, branch_compare_op1} - {1'b0, branch_compare_op2};
                assign branch_compare_signs_differ =
                    branch_compare_op1[`REG_DATA_WIDTH-1] ^ branch_compare_op2[`REG_DATA_WIDTH-1];

                assign branch_compare_eq          = ~|(branch_compare_op1 ^ branch_compare_op2);
                assign branch_compare_lt_signed   = branch_compare_signs_differ ?
                    branch_compare_op1[`REG_DATA_WIDTH-1] :
                    branch_compare_sub[`REG_DATA_WIDTH-1];
                assign branch_compare_lt_unsigned = branch_compare_sub[`REG_DATA_WIDTH];

                always_comb begin
                    unique case (branch_compare_mode_i)
                        2'b01:   cond_branch_taken = branch_compare_eq          ^ branch_compare_invert_i;
                        2'b10:   cond_branch_taken = branch_compare_lt_signed   ^ branch_compare_invert_i;
                        2'b11:   cond_branch_taken = branch_compare_lt_unsigned ^ branch_compare_invert_i;
                        default: cond_branch_taken = 1'b0;
                    endcase
                end
            end
            assign cond_branch_taken_o = cond_branch_taken;
        end else begin : gen_no_local_branch_compare
            assign cond_branch_taken_o = 1'b0;
        end
    endgenerate

    // ========================================================================
    // 4. 操作数 1/2 最终旁路数据选择（第二级 LUT3，已含 NONE 原操作数）
    //    保留 USE_ASSOC_BYPASS_SELECT 参数兼容外部例化
    // ========================================================================
    assign bypass_data_op1_o = bypass_src_op1_i[1] ? lsu_or_mul_op1 : none_or_alu_op1;
    assign bypass_data_op2_o = bypass_src_op2_i[1] ? lsu_or_mul_op2 : none_or_alu_op2;

endmodule
