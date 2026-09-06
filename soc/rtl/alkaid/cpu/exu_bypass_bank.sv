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

// EXU 旁路组保存可旁路结果，并根据源操作数地址提供前递和分支比较结果
module exu_bypass_bank #(
    parameter bit ENABLE_MISALIGNED_DATA     = 1'b0,
    parameter bit USE_ASSOC_BYPASS_SELECT    = ENABLE_MISALIGNED_DATA,
    // P3/P4 使用共享 ALU 标志解析条件分支，因此只有这两种配置保留本地分支比较逻辑
    parameter bit ENABLE_LOCAL_BRANCH_COMPARE = 1'b1
) (
    input wire clk,
    input wire rst_n,

    input wire                        alu_write_en_i,
    input wire                        alu_write_bank_i,
    input wire [ `REG_DATA_WIDTH-1:0] alu_write_data_i,
    input wire                        lsu_write_en_i,
    input wire [ `REG_DATA_WIDTH-1:0] lsu_write_data_i,
    input wire                        mul_write_en_i,
    input wire [ `REG_DATA_WIDTH-1:0] mul_write_data_i,

    input wire [`BYPASS_SRC_WIDTH-1:0] bypass_src_op1_i,
    input wire [`BYPASS_SRC_WIDTH-1:0] bypass_src_op2_i,
    input wire                         bypass_bank_op1_i,
    input wire                         bypass_bank_op2_i,

    input wire [ `REG_DATA_WIDTH-1:0] branch_raw_op1_i,
    input wire [ `REG_DATA_WIDTH-1:0] branch_raw_op2_i,
    input wire [                    1:0] branch_compare_mode_i,
    input wire                          branch_compare_invert_i,

    output wire [ `REG_DATA_WIDTH-1:0] bypass_data_op1_o,
    output wire [ `REG_DATA_WIDTH-1:0] bypass_data_op2_o,
    output wire [ `REG_DATA_WIDTH-1:0] lsu_bypass_data_o,
    output wire                        cond_branch_taken_o,
    output wire                        alu_bypass_bank_o
);

    reg [`REG_DATA_WIDTH-1:0] alu_bank0;
    reg [`REG_DATA_WIDTH-1:0] alu_bank1;
    wire [`REG_DATA_WIDTH-1:0] lsu_bank0;
    reg [7:0] lsu_bank0_lo;
    reg [7:0] lsu_bank0_byte1;
    reg [`REG_DATA_WIDTH-17:0] lsu_bank0_hi;
    reg [`REG_DATA_WIDTH-1:0] mul_bank0;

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
            lsu_bank0_hi <=
                lsu_write_data_i[`REG_DATA_WIDTH-1:16];
        end

        if (mul_write_en_i) begin
            mul_bank0 <= mul_write_data_i;
        end
    end

    // 面积优化配置仅将字节 1 置于同步置位引脚，用于浅层 RV32 读格式化器（有符号字节填充由全部八位共享）
    // 只对这八个在当前配置中不会被读取的字节寄存器提供清除，不复位 LSU 完成有效位之外的整组数据寄存器
    // LSU 完成有效位独立复位，因此这些未使用字节的数值不会被观察到；其余 24 位保持不复位以减少复位资源
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lsu_bank0_byte1 <= 8'b0;
        end else if (lsu_write_en_i) begin
            lsu_bank0_byte1 <= lsu_write_data_i[15:8];
        end
    end

    assign lsu_bank0 = {lsu_bank0_hi, lsu_bank0_byte1, lsu_bank0_lo};
    assign lsu_bypass_data_o = lsu_bank0;

    wire [`REG_DATA_WIDTH-1:0] alu_data_op1 =
        bypass_bank_op1_i ? alu_bank1 : alu_bank0;
    wire [`REG_DATA_WIDTH-1:0] alu_data_op2 =
        bypass_bank_op2_i ? alu_bank1 : alu_bank0;
    wire [`REG_DATA_WIDTH-1:0] lsu_data_op1 = lsu_bank0;
    wire [`REG_DATA_WIDTH-1:0] lsu_data_op2 = lsu_bank0;
    wire [`REG_DATA_WIDTH-1:0] mul_data_op1 = mul_bank0;
    wire [`REG_DATA_WIDTH-1:0] mul_data_op2 = mul_bank0;

    generate
        if (ENABLE_LOCAL_BRANCH_COMPARE) begin : gen_local_branch_compare
    // 直接使用条件分支比较结果的配置会在旁路寄存器中保存该比较结果
    // P3/P4 不生成此分支，
    // 而使用共享 ALU 操作产生的标志
    wire [`REG_DATA_WIDTH-1:0] branch_alu_data_op1 =
        bypass_bank_op1_i ? alu_bank1 : alu_bank0;
    wire [`REG_DATA_WIDTH-1:0] branch_alu_data_op2 =
        bypass_bank_op2_i ? alu_bank1 : alu_bank0;
    // HDU 刻意让 MUL 到条件分支的依赖在写回完成前处于 stall，因此有效分支来源仅为 NONE、ALU 或 LSU
    // mul_bank0 不参与该跳转修正逻辑，下方共享 ALU、MUL 和存储旁路协议保持不变
    wire [`REG_DATA_WIDTH-1:0] branch_bypass_data_op1 =
        bypass_src_op1_i[1] ? lsu_bank0 : branch_alu_data_op1;
    wire [`REG_DATA_WIDTH-1:0] branch_bypass_data_op2 =
        bypass_src_op2_i[1] ? lsu_bank0 : branch_alu_data_op2;
    wire [`REG_DATA_WIDTH-1:0] branch_compare_op1 =
        (|bypass_src_op1_i) ? branch_bypass_data_op1 : branch_raw_op1_i;
    wire [`REG_DATA_WIDTH-1:0] branch_compare_op2 =
        (|bypass_src_op2_i) ? branch_bypass_data_op2 : branch_raw_op2_i;
    wire branch_compare_eq;
    wire branch_compare_lt_signed;
    wire branch_compare_lt_unsigned;

    // RV32 分支采用四个独立字节比较器及两级最高组优先归约该结构将有序比较进位传播限制为八位；
    // 低字节结果并行产生，仅穿过平衡分组选择树相等比较共享同四个字节分组，不等待有序比较；
    // 有符号结果仅在最高字节排序不同，故三个低组可共享
        if (`REG_DATA_WIDTH == 32) begin : gen_balanced_branch_compare_rv32
            wire [3:0] branch_byte_eq;
            wire [3:0] branch_byte_lt_unsigned;

            assign branch_byte_eq[3] =
                branch_compare_op1[31:24] == branch_compare_op2[31:24];
            assign branch_byte_eq[2] =
                branch_compare_op1[23:16] == branch_compare_op2[23:16];
            assign branch_byte_eq[1] =
                branch_compare_op1[15:8] == branch_compare_op2[15:8];
            assign branch_byte_eq[0] =
                branch_compare_op1[7:0] == branch_compare_op2[7:0];

            assign branch_byte_lt_unsigned[3] =
                branch_compare_op1[31:24] < branch_compare_op2[31:24];
            assign branch_byte_lt_unsigned[2] =
                branch_compare_op1[23:16] < branch_compare_op2[23:16];
            assign branch_byte_lt_unsigned[1] =
                branch_compare_op1[15:8] < branch_compare_op2[15:8];
            assign branch_byte_lt_unsigned[0] =
                branch_compare_op1[7:0] < branch_compare_op2[7:0];

            wire branch_hi_eq = branch_byte_eq[3] & branch_byte_eq[2];
            wire branch_lo_eq = branch_byte_eq[1] & branch_byte_eq[0];
            wire branch_hi_lt_unsigned =
                branch_byte_lt_unsigned[3] |
                (branch_byte_eq[3] & branch_byte_lt_unsigned[2]);
            wire branch_lo_lt_unsigned =
                branch_byte_lt_unsigned[1] |
                (branch_byte_eq[1] & branch_byte_lt_unsigned[0]);

            wire branch_signs_differ =
                branch_compare_op1[31] ^ branch_compare_op2[31];
            wire branch_msb_byte_lt_signed =
                branch_signs_differ ? branch_compare_op1[31] :
                                      branch_byte_lt_unsigned[3];
            wire branch_hi_lt_signed =
                branch_msb_byte_lt_signed |
                (branch_byte_eq[3] & branch_byte_lt_unsigned[2]);

            assign branch_compare_eq = branch_hi_eq & branch_lo_eq;
            assign branch_compare_lt_unsigned =
                branch_hi_lt_unsigned |
                (branch_hi_eq & branch_lo_lt_unsigned);
            assign branch_compare_lt_signed =
                branch_hi_lt_signed |
                (branch_hi_eq & branch_lo_lt_unsigned);
        end else begin : gen_legacy_branch_compare_other_width
            // 保持既有非 RV32 实现该设计时序目标为 RV32；RV64 继续获得功能支持，且不引入固定宽度切片
            wire [`REG_DATA_WIDTH:0] branch_compare_sub =
                {1'b0, branch_compare_op1} - {1'b0, branch_compare_op2};
            wire branch_compare_signs_differ =
                branch_compare_op1[`REG_DATA_WIDTH-1] ^
                branch_compare_op2[`REG_DATA_WIDTH-1];

            assign branch_compare_eq =
                ~|(branch_compare_op1 ^ branch_compare_op2);
            assign branch_compare_lt_signed =
                branch_compare_signs_differ ?
                    branch_compare_op1[`REG_DATA_WIDTH-1] :
                    branch_compare_sub[`REG_DATA_WIDTH-1];
            assign branch_compare_lt_unsigned =
                branch_compare_sub[`REG_DATA_WIDTH];
        end

    // 请求有效后，分支模式在比较逻辑前编码为 00=无、01=相等、10=有符号小于、11=无符号小于
    // branch_cond 选择并可选取反三个比较结果时恰好使用六个输入
    // 因此 RV32 LUT6 可在旁路比较器旁完成全部逻辑
    // 唯一输出是已经完成有效条件检查的条件分支结果
    reg cond_branch_taken;
    always_comb begin
        case (branch_compare_mode_i)
            2'b01: cond_branch_taken =
                branch_compare_eq ^ branch_compare_invert_i;
            2'b10: cond_branch_taken =
                branch_compare_lt_signed ^ branch_compare_invert_i;
            2'b11: cond_branch_taken =
                branch_compare_lt_unsigned ^ branch_compare_invert_i;
            default: cond_branch_taken = 1'b0;
        endcase
    end
    assign cond_branch_taken_o = cond_branch_taken;
        end else begin : gen_no_local_branch_compare
            assign cond_branch_taken_o = 1'b0;
        end
    endgenerate

    generate
        if (USE_ASSOC_BYPASS_SELECT) begin : gen_assoc_bypass_select
            wire [`REG_DATA_WIDTH-1:0] src0_op1_data =
                bypass_src_op1_i[1] ? lsu_data_op1 : alu_data_op1;
            wire [`REG_DATA_WIDTH-1:0] src1_op1_data =
                bypass_src_op1_i[1] ? mul_data_op1 : alu_data_op1;
            wire [`REG_DATA_WIDTH-1:0] src0_op2_data =
                bypass_src_op2_i[1] ? lsu_data_op2 : alu_data_op2;
            wire [`REG_DATA_WIDTH-1:0] src1_op2_data =
                bypass_src_op2_i[1] ? mul_data_op2 : alu_data_op2;

            assign bypass_data_op1_o =
                bypass_src_op1_i[0] ? src1_op1_data : src0_op1_data;
            assign bypass_data_op2_o =
                bypass_src_op2_i[0] ? src1_op2_data : src0_op2_data;
        end else begin : gen_legacy_bypass_select
            assign bypass_data_op1_o =
                bypass_src_op1_i[1] ?
                    (bypass_src_op1_i[0] ? mul_data_op1 : lsu_data_op1) :
                    alu_data_op1;
            assign bypass_data_op2_o =
                bypass_src_op2_i[1] ?
                    (bypass_src_op2_i[0] ? mul_data_op2 : lsu_data_op2) :
                    alu_data_op2;
        end
    endgenerate

endmodule
