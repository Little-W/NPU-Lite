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
// 模块名称：exu_alu
// 功能说明：执行级算术逻辑单元（支持 RV32I/RV64I 及 Zba/Zbb/Zbs 位操作扩展）
// 设计要点：
//   1. 单一共享由粗到细 radix-4 右移/循环移位桶形移位器，通过输入/输出位反转
//      统一实现 SLL/SRL/SRA/ROL/ROR，并直接复用移位结果 bit[0] 实现 BEXT，
//      消除多套独立桶形移位器与 32:1 位提取多路器。
//   2. 单一共享按位逻辑单元（可选 op2 源切换为 bit_mask 与可选取反）统一实现
//      AND/OR/XOR、Zbb 的 ANDN/ORN/XNOR 及 Zbs 的 BSET/BCLR/BINV 共 9 类操作。
//   3. Zbb 位计数（CLZ/CTZ/CPOP）通过位反转复用同一前导零平衡树，并由 generate
//      严格隔离；RV64 32 位 word 运算亦由 generate 严格隔离，确保 RV32 零泄漏。
//   4. 两级结果选择树：高频加法、比较、移位结果直通顶层 4:1 LUT6 选择器，
//      保持零 IPC 损失且不引入组合乘法器。
// ============================================================================
module exu_alu #(
    parameter bit ENABLE_RV64          = 1'b0,  // RV64 扩展使能
    parameter bit ENABLE_ZBA           = 1'b0,  // Zba 地址生成扩展使能
    parameter bit ENABLE_ZBB           = 1'b0,  // Zbb 基础位操作扩展使能
    parameter bit ENABLE_ZBS           = 1'b0,  // Zbs 单比特操作扩展使能
    // P3 经 WBU 提交编号表解析目的寄存器，此时省略并行 5 位直连写地址
    parameter bit COMPACT_STAGE3_WADDR = 1'b0
) (
    input  wire                              rst_n,                       // 复位信号（保留接口兼容）

    // ALU 请求与操作数输入
    input  wire                              req_alu_i,                   // ALU 请求有效
    input  wire                              hazard_stall_i,              // HDU 冒险停顿标志
    input  wire  [`REG_DATA_WIDTH-1:0]       alu_op1_i,                   // 源操作数 1
    input  wire  [`REG_DATA_WIDTH-1:0]       alu_op2_i,                   // 源操作数 2
    input  wire  [`ALU_OP_WIDTH-1:0]         alu_op_info_i,               // 统一 ALU 操作码向量
    input  wire  [`ALU_RESULT_SEL_WIDTH-1:0] alu_result_sel_i,            // 预译码结果选择码
    input  wire  [4:0]                       alu_rd_i,                    // 目的寄存器号
    input  wire  [`COMMIT_ID_WIDTH-1:0]      commit_id_i,                 // 提交编号

    // 前递数据输入
    input  wire                              alu_pass_op1_i,              // op1 旁路有效
    input  wire                              alu_pass_op2_i,              // op2 旁路有效
    input  wire  [`REG_DATA_WIDTH-1:0]       alu_result_bypass_op1_i,     // op1 旁路数据
    input  wire  [`REG_DATA_WIDTH-1:0]       alu_result_bypass_op2_i,     // op2 旁路数据

    // 写回握手与控制
    input  wire                              wb_ready_i,                  // WBU 接收就绪
    input  wire                              reg_we_i,                    // 寄存器写使能
    input  wire                              arch_result_ticket_valid_i,  // 架构写回凭证有效
    output wire                              alu_stall_o,                 // ALU 反压停顿

    // 中断与取指异常
    input  wire                              int_assert_i,                // 中断取消信号
    input  wire                              misaligned_fetch_i,          // 跳转目标未对齐异常

    // 结果与旁路输出
    output wire  [`REG_DATA_WIDTH-1:0]       result_o,                    // ALU 主结果输出
    output wire  [`REG_DATA_WIDTH-1:0]       agu_forward_result_o,        // AGU 快速前递结果
    output wire                              agu_forward_valid_o,         // AGU 快速前递有效
    output wire                              bypass_valid_o,              // 窄架构写回旁路有效
    output wire                              agu_forward_arch_valid_o,    // AGU 架构前递有效
    output wire                              compare_eq_o,                // 相等比较标志
    output wire                              compare_lt_signed_o,         // 有符号小于比较标志
    output wire                              compare_lt_unsigned_o,       // 无符号小于比较标志
    output wire                              reg_we_o,                    // 寄存器写回使能
    output wire  [`REG_ADDR_WIDTH-1:0]       reg_waddr_o,                 // 目的寄存器地址
    output wire  [`COMMIT_ID_WIDTH-1:0]      commit_id_o                  // 输出提交编号
);

    localparam int XLEN_BITS   = `REG_DATA_WIDTH;
    localparam int SHAMT_WIDTH = (XLEN_BITS == 64) ? 6 : 5;

    // ------------------------------------------------------------------------
    // 辅助函数：32 位与 XLEN 位反转（纯连线重排，零 LUT 开销）
    // ------------------------------------------------------------------------
    function automatic logic [31:0] bitrev32(input logic [31:0] v);
        logic [31:0] r;
        for (int i = 0; i < 32; i = i + 1) begin
            r[i] = v[31 - i];
        end
        return r;
    endfunction

    function automatic logic [XLEN_BITS-1:0] bitrev_xlen(input logic [XLEN_BITS-1:0] v);
        logic [XLEN_BITS-1:0] r;
        for (int i = 0; i < XLEN_BITS; i = i + 1) begin
            r[i] = v[XLEN_BITS - 1 - i];
        end
        return r;
    endfunction

    // ========================================================================
    // 1. 操作数旁路选择与扩展操作码隔离
    // ========================================================================
    logic [XLEN_BITS-1:0] mux_op1;
    logic [XLEN_BITS-1:0] mux_op2;

    assign mux_op1 = alu_pass_op1_i ? alu_result_bypass_op1_i : alu_op1_i;
    assign mux_op2 = alu_pass_op2_i ? alu_result_bypass_op2_i : alu_op2_i;

    logic op_add;
    logic op_sub;
    logic op_slt;
    logic op_sltu;
    logic op_lui;
    logic op_auipc;
    logic op_word;
    logic op_zext32;
    logic op_sh1add;
    logic op_sh2add;
    logic op_sh3add;
    logic op_min;
    logic op_max;
    logic op_minu;
    logic op_maxu;

    assign op_add   = alu_op_info_i[`ALU_OP_ADD];
    assign op_sub   = alu_op_info_i[`ALU_OP_SUB];
    assign op_slt   = alu_op_info_i[`ALU_OP_SLT];
    assign op_sltu  = alu_op_info_i[`ALU_OP_SLTU];
    assign op_lui   = alu_op_info_i[`ALU_OP_LUI];
    assign op_auipc = alu_op_info_i[`ALU_OP_AUIPC];

    // RV64 字操作控制位仅在 64 位配置保留，RV32 恒零
    generate
        if (ENABLE_RV64 && (XLEN_BITS == 64)) begin : gen_rv64_word_ops
            assign op_word   = alu_op_info_i[`ALU_OP_WORD];
            assign op_zext32 = alu_op_info_i[`ALU_OP_ZEXT32];
        end else begin : gen_rv32_word_ops
            assign op_word   = 1'b0;
            assign op_zext32 = 1'b0;
        end
    endgenerate

    // Zba 移位加法控制位按参数隔离
    generate
        if (ENABLE_ZBA) begin : gen_zba_ops
            assign op_sh1add = alu_op_info_i[`ALU_OP_SH1ADD];
            assign op_sh2add = alu_op_info_i[`ALU_OP_SH2ADD];
            assign op_sh3add = alu_op_info_i[`ALU_OP_SH3ADD];
        end else begin : gen_no_zba_ops
            assign op_sh1add = 1'b0;
            assign op_sh2add = 1'b0;
            assign op_sh3add = 1'b0;
        end
    endgenerate

    // Zbb 比较最值控制位按参数隔离
    generate
        if (ENABLE_ZBB) begin : gen_zbb_cmp_ops
            assign op_min  = alu_op_info_i[`ALU_OP_MIN];
            assign op_max  = alu_op_info_i[`ALU_OP_MAX];
            assign op_minu = alu_op_info_i[`ALU_OP_MINU];
            assign op_maxu = alu_op_info_i[`ALU_OP_MAXU];
        end else begin : gen_no_zbb_cmp_ops
            assign op_min  = 1'b0;
            assign op_max  = 1'b0;
            assign op_minu = 1'b0;
            assign op_maxu = 1'b0;
        end
    endgenerate

    logic [XLEN_BITS-1:0] alu_op1;
    generate
        if (ENABLE_RV64 && (XLEN_BITS == 64)) begin : gen_zext32_64
            assign alu_op1 = op_zext32 ? {32'b0, mux_op1[31:0]} : mux_op1;
        end else begin : gen_zext32_32
            assign alu_op1 = mux_op1;
        end
    endgenerate

    logic [SHAMT_WIDTH-1:0] shamt;
    assign shamt = mux_op2[SHAMT_WIDTH-1:0];

    // ========================================================================
    // 2. 共享加减法与比较器（支持 ADD/SUB/AUIPC/JAL/SLT/SLTU/MIN/MAX/Zba）
    // ========================================================================
    logic                 op_compare;
    logic                 op_shift_add;
    logic [XLEN_BITS-1:0] adder_base_op1;
    logic                 adder_sub;
    logic [XLEN_BITS-1:0] adder_in2;
    logic [XLEN_BITS:0]   adder_res;

    assign op_compare   = op_slt | op_sltu | op_min | op_max | op_minu | op_maxu;
    assign op_shift_add = op_sh1add | op_sh2add | op_sh3add;

    generate
        if (ENABLE_ZBA) begin : gen_zba_adder_op1
            assign adder_base_op1 =
                op_sh3add ? {alu_op1[XLEN_BITS-4:0], 3'b000} :
                op_sh2add ? {alu_op1[XLEN_BITS-3:0], 2'b00}  :
                op_sh1add ? {alu_op1[XLEN_BITS-2:0], 1'b0}   :
                            alu_op1;
        end else begin : gen_no_zba_adder_op1
            assign adder_base_op1 = alu_op1;
        end
    endgenerate

    assign adder_sub = op_sub | op_compare;
    assign adder_in2 = adder_sub ? ~mux_op2 : mux_op2;
    assign adder_res = {1'b0, adder_base_op1} + {1'b0, adder_in2} + {{XLEN_BITS{1'b0}}, adder_sub};

    logic op1_sign;
    logic op2_sign;
    logic signs_differ;
    logic compare_eq;
    logic compare_lt_signed;
    logic compare_lt_unsigned;

    assign op1_sign     = alu_op1[XLEN_BITS-1];
    assign op2_sign     = mux_op2[XLEN_BITS-1];
    assign signs_differ = op1_sign ^ op2_sign;
    assign compare_eq   = ~|(alu_op1 ^ mux_op2);

    generate
        if (XLEN_BITS == 64) begin : gen_rv64_compare
            // RV64 分高低 32 位并行比较，缩短 64 位进位链
            logic [32:0] compare_sub_hi;
            logic [32:0] compare_sub_lo;
            logic        compare_hi_eq;
            logic        compare_hi_lt_u;
            logic        compare_lo_lt_u;
            logic        compare_rv64_lt_u;

            assign compare_sub_hi    = {1'b0, alu_op1[63:32]} + {1'b0, ~mux_op2[63:32]} + 33'd1;
            assign compare_sub_lo    = {1'b0, alu_op1[31:0]}  + {1'b0, ~mux_op2[31:0]}  + 33'd1;
            assign compare_hi_eq     = ~|(alu_op1[63:32] ^ mux_op2[63:32]);
            assign compare_hi_lt_u   = ~compare_sub_hi[32];
            assign compare_lo_lt_u   = ~compare_sub_lo[32];
            assign compare_rv64_lt_u = compare_hi_lt_u | (compare_hi_eq & compare_lo_lt_u);

            assign compare_lt_signed   = signs_differ ? op1_sign : compare_rv64_lt_u;
            assign compare_lt_unsigned = compare_rv64_lt_u;
        end else begin : gen_rv32_compare
            // RV32 分高低 16 位并行比较，绕过 Zba 移位多路器并将进位链缩短至 4 级 CARRY4
            logic [16:0] compare_sub_hi;
            logic [16:0] compare_sub_lo;
            logic        compare_hi_eq;
            logic        compare_hi_lt_u;
            logic        compare_lo_lt_u;
            logic        compare_rv32_lt_u;

            assign compare_sub_hi    = {1'b0, alu_op1[31:16]} + {1'b0, ~mux_op2[31:16]} + 17'd1;
            assign compare_sub_lo    = {1'b0, alu_op1[15:0]}  + {1'b0, ~mux_op2[15:0]}  + 17'd1;
            assign compare_hi_eq     = (alu_op1[31:16] == mux_op2[31:16]);
            assign compare_hi_lt_u   = ~compare_sub_hi[16];
            assign compare_lo_lt_u   = ~compare_sub_lo[16];
            assign compare_rv32_lt_u = compare_hi_lt_u | (compare_hi_eq & compare_lo_lt_u);

            assign compare_lt_signed   = signs_differ ? op1_sign : compare_rv32_lt_u;
            assign compare_lt_unsigned = compare_rv32_lt_u;
        end
    endgenerate

    // ========================================================================
    // 3. 单一共享由粗到细 Radix-4 右移/循环移位桶形移位器
    //    - 统一覆盖 SLL/SRL/SRA（基础）、ROL/ROR（Zbb）、BEXT（Zbs，复用 bit[0]）
    //    - 左移/左旋通过输入与输出位反转映射到同一右移数据通路，大幅削减 LUT 与 MUXF
    // ========================================================================
    logic                 shift_is_left;
    logic                 shift_is_rot;
    logic                 shift_is_arith;
    logic [XLEN_BITS-1:0] shift_in;
    logic [XLEN_BITS-1:0] shift_fill;
    logic [2*XLEN_BITS-1:0] shift_ext;
    logic [XLEN_BITS-1:0] shift_raw_res;
    logic [XLEN_BITS-1:0] shift_final_res;

    assign shift_is_left  = (alu_result_sel_i == `ALU_RESULT_SLL) ||
                            (ENABLE_ZBB && (alu_result_sel_i == `ALU_RESULT_ROL));
    assign shift_is_rot   = ENABLE_ZBB &&
                            ((alu_result_sel_i == `ALU_RESULT_ROL) ||
                             (alu_result_sel_i == `ALU_RESULT_ROR));
    assign shift_is_arith = (alu_result_sel_i == `ALU_RESULT_SRA);

    assign shift_in = shift_is_left ? bitrev_xlen(alu_op1) : alu_op1;

    generate
        if (ENABLE_ZBB) begin : gen_shift_fill_rot
            assign shift_fill = shift_is_rot ? shift_in : {XLEN_BITS{shift_is_arith & op1_sign}};
        end else begin : gen_shift_fill_basic
            assign shift_fill = {XLEN_BITS{shift_is_arith & op1_sign}};
        end
    endgenerate

    assign shift_ext = {shift_fill, shift_in};

    generate
        if (XLEN_BITS == 64) begin : gen_radix4_shift_rv64
            // RV64：三级 radix-4 右移（shamt[5:4] -> shamt[3:2] -> shamt[1:0]）
            logic [78:0] stage0;
            logic [66:0] stage1;

            always_comb begin
                unique case (shamt[5:4])
                    2'd0:    stage0 = shift_ext[78:0];
                    2'd1:    stage0 = shift_ext[94:16];
                    2'd2:    stage0 = shift_ext[110:32];
                    default: stage0 = shift_ext[126:48];
                endcase

                unique case (shamt[3:2])
                    2'd0:    stage1 = stage0[66:0];
                    2'd1:    stage1 = stage0[70:4];
                    2'd2:    stage1 = stage0[74:8];
                    default: stage1 = stage0[78:12];
                endcase

                unique case (shamt[1:0])
                    2'd0:    shift_raw_res = stage1[63:0];
                    2'd1:    shift_raw_res = stage1[64:1];
                    2'd2:    shift_raw_res = stage1[65:2];
                    default: shift_raw_res = stage1[66:3];
                endcase
            end
        end else begin : gen_radix4_shift_rv32
            // RV32：三级由粗到细右移（shamt[4] 2:1 -> shamt[3:2] 4:1 -> shamt[1:0] 4:1）
            logic [46:0] stage0;
            logic [34:0] stage1;

            always_comb begin
                stage0 = shamt[4] ? shift_ext[62:16] : shift_ext[46:0];

                unique case (shamt[3:2])
                    2'd0:    stage1 = stage0[34:0];
                    2'd1:    stage1 = stage0[38:4];
                    2'd2:    stage1 = stage0[42:8];
                    default: stage1 = stage0[46:12];
                endcase

                unique case (shamt[1:0])
                    2'd0:    shift_raw_res = stage1[31:0];
                    2'd1:    shift_raw_res = stage1[32:1];
                    2'd2:    shift_raw_res = stage1[33:2];
                    default: shift_raw_res = stage1[34:3];
                endcase
            end
        end
    endgenerate

    assign shift_final_res = shift_is_left ? bitrev_xlen(shift_raw_res) : shift_raw_res;

    // ========================================================================
    // 4. 单一共享按位逻辑单元（统一 AND/OR/XOR + Zbb ANDN/ORN/XNOR + Zbs BSET/BCLR/BINV）
    // ========================================================================
    logic [XLEN_BITS-1:0] logic_rhs_raw;
    logic                 logic_inv_rhs;
    logic [XLEN_BITS-1:0] logic_rhs;
    logic [XLEN_BITS-1:0] logic_res;

    generate
        if (ENABLE_ZBS) begin : gen_zbs_mask_rhs
            logic [XLEN_BITS-1:0] bit_mask;
            logic                 logic_use_mask;

            assign bit_mask       = {{(XLEN_BITS-1){1'b0}}, 1'b1} << shamt;
            assign logic_use_mask = (alu_result_sel_i == `ALU_RESULT_BSET) ||
                                    (alu_result_sel_i == `ALU_RESULT_BCLR) ||
                                    (alu_result_sel_i == `ALU_RESULT_BINV);
            assign logic_rhs_raw  = logic_use_mask ? bit_mask : mux_op2;
        end else begin : gen_no_zbs_mask_rhs
            assign logic_rhs_raw  = mux_op2;
        end
    endgenerate

    assign logic_inv_rhs =
        (ENABLE_ZBB && ((alu_result_sel_i == `ALU_RESULT_ANDN) ||
                        (alu_result_sel_i == `ALU_RESULT_ORN)  ||
                        (alu_result_sel_i == `ALU_RESULT_XNOR))) ||
        (ENABLE_ZBS && (alu_result_sel_i == `ALU_RESULT_BCLR));
    assign logic_rhs = logic_inv_rhs ? ~logic_rhs_raw : logic_rhs_raw;

    logic logic_is_and;
    logic logic_is_or;
    assign logic_is_and = (alu_result_sel_i == `ALU_RESULT_AND)  ||
                          (ENABLE_ZBB && (alu_result_sel_i == `ALU_RESULT_ANDN)) ||
                          (ENABLE_ZBS && (alu_result_sel_i == `ALU_RESULT_BCLR));
    assign logic_is_or  = (alu_result_sel_i == `ALU_RESULT_OR)   ||
                          (ENABLE_ZBB && (alu_result_sel_i == `ALU_RESULT_ORN))  ||
                          (ENABLE_ZBS && (alu_result_sel_i == `ALU_RESULT_BSET));

    // 每位仅需单级 LUT 即可在 AND / OR / XOR 三者中择一输出
    assign logic_res = logic_is_and ? (alu_op1 & logic_rhs) :
                       logic_is_or  ? (alu_op1 | logic_rhs) :
                                      (alu_op1 ^ logic_rhs);

    // ========================================================================
    // 5. Zbb 专属运算（位计数 CLZ/CTZ/CPOP + 字节/半字扩展与重排，严格 generate 隔离）
    // ========================================================================
    logic [5:0]           lz32_lo;
    logic [5:0]           cpop32_lo;
    logic [XLEN_BITS-1:0] normal_bitcount_res;
    logic [XLEN_BITS-1:0] sext_b_res;
    logic [XLEN_BITS-1:0] sext_h_res;
    logic [XLEN_BITS-1:0] zext_h_res;
    logic [XLEN_BITS-1:0] orc_b_res;
    logic [XLEN_BITS-1:0] rev8_res;

    generate
        if (ENABLE_ZBB) begin : gen_zbb_units
            logic        is_ctz_sel;
            logic [31:0] lz_in_lo;
            logic [6:0]  lz_count;
            logic [6:0]  cpop_count;

            assign is_ctz_sel = (alu_result_sel_i == `ALU_RESULT_CTZ);
            // CTZ 通过 32 位位反转复用同一前导零平衡树，节省整棵尾零归约树
            assign lz_in_lo   = is_ctz_sel ? bitrev32(alu_op1[31:0]) : alu_op1[31:0];

            exu_alu_bitcount32 u_bitcount_lo (
                .lz_data_i  (lz_in_lo),
                .cpop_data_i(alu_op1[31:0]),
                .lz_o       (lz32_lo),
                .cpop_o     (cpop32_lo)
            );

            if (XLEN_BITS == 64) begin : gen_bitcount64
                logic [31:0] lz_in_hi;
                logic [5:0]  lz32_hi;
                logic [5:0]  cpop32_hi;
                logic        unused_cpop_co;
                logic [5:0]  cpop_sum_lo;
                logic        cpop_all_ones;

                assign lz_in_hi = is_ctz_sel ? bitrev32(alu_op1[63:32]) : alu_op1[63:32];

                exu_alu_bitcount32 u_bitcount_hi (
                    .lz_data_i  (lz_in_hi),
                    .cpop_data_i(alu_op1[63:32]),
                    .lz_o       (lz32_hi),
                    .cpop_o     (cpop32_hi)
                );

                assign lz_count = is_ctz_sel ?
                    ((|alu_op1[31:0])  ? {1'b0, lz32_lo} : (7'd32 + {1'b0, lz32_hi})) :
                    ((|alu_op1[63:32]) ? {1'b0, lz32_hi} : (7'd32 + {1'b0, lz32_lo}));
                // 64 位 CPOP 仅在全 1 输入时 bit[6]=1，用并行与归约替代高位进位链，消除 bit[6] 关键路径
                assign {unused_cpop_co, cpop_sum_lo} = {1'b0, cpop32_lo} + {1'b0, cpop32_hi};
                assign cpop_all_ones                 = (&alu_op1[31:0]) & (&alu_op1[63:32]);
                assign cpop_count                    = {cpop_all_ones, cpop_sum_lo};
            end else begin : gen_bitcount32
                assign lz_count   = {1'b0, lz32_lo};
                assign cpop_count = {1'b0, cpop32_lo};
            end

            assign normal_bitcount_res =
                (alu_result_sel_i == `ALU_RESULT_CPOP) ?
                    {{(XLEN_BITS-7){1'b0}}, cpop_count} :
                    {{(XLEN_BITS-7){1'b0}}, lz_count};

            assign sext_b_res = {{(XLEN_BITS-8){alu_op1[7]}},   alu_op1[7:0]};
            assign sext_h_res = {{(XLEN_BITS-16){alu_op1[15]}}, alu_op1[15:0]};
            assign zext_h_res = {{(XLEN_BITS-16){1'b0}},        alu_op1[15:0]};

            genvar zbb_byte_t;
            for (zbb_byte_t = 0; zbb_byte_t < (XLEN_BITS / 8); zbb_byte_t = zbb_byte_t + 1) begin : gen_zbb_byte_ops
                assign orc_b_res[zbb_byte_t*8 +: 8] = {8{|alu_op1[zbb_byte_t*8 +: 8]}};
                assign rev8_res[zbb_byte_t*8 +: 8]  = alu_op1[XLEN_BITS-8-(zbb_byte_t*8) +: 8];
            end
        end else begin : gen_no_zbb_units
            assign lz32_lo             = 6'd0;
            assign cpop32_lo           = 6'd0;
            assign normal_bitcount_res = `ZeroWord;
            assign sext_b_res          = `ZeroWord;
            assign sext_h_res          = `ZeroWord;
            assign zext_h_res          = `ZeroWord;
            assign orc_b_res           = `ZeroWord;
            assign rev8_res            = `ZeroWord;
        end
    endgenerate

    // ========================================================================
    // 6. RV64 32 位 word 运算通路（严格 generate 隔离，RV32 零开销）
    // ========================================================================
    logic [XLEN_BITS-1:0] word_res;

    generate
        if (ENABLE_RV64 && (XLEN_BITS == 64)) begin : gen_rv64_word_datapath
            logic [31:0] word_op1;
            logic [4:0]  word_shamt;
            logic        word_shift_left;
            logic        word_shift_rot;
            logic        word_shift_arith;
            logic [31:0] word_shift_in;
            logic [31:0] word_shift_fill;
            logic [63:0] word_shift_ext;
            logic [46:0] word_s0;
            logic [34:0] word_s1;
            logic [31:0] word_shift_raw;
            logic [31:0] word_shift_res;
            logic [31:0] word_res32;

            assign word_op1         = mux_op1[31:0];
            assign word_shamt       = mux_op2[4:0];
            assign word_shift_left  = (alu_result_sel_i == `ALU_RESULT_SLL) ||
                                      (ENABLE_ZBB && (alu_result_sel_i == `ALU_RESULT_ROL));
            assign word_shift_rot   = ENABLE_ZBB &&
                                      ((alu_result_sel_i == `ALU_RESULT_ROL) ||
                                       (alu_result_sel_i == `ALU_RESULT_ROR));
            assign word_shift_arith = (alu_result_sel_i == `ALU_RESULT_SRA);

            assign word_shift_in   = word_shift_left ? bitrev32(word_op1) : word_op1;
            assign word_shift_fill = word_shift_rot ? word_shift_in : {32{word_shift_arith & word_op1[31]}};
            assign word_shift_ext  = {word_shift_fill, word_shift_in};

            always_comb begin
                word_s0 = word_shamt[4] ? word_shift_ext[62:16] : word_shift_ext[46:0];
                unique case (word_shamt[3:2])
                    2'd0:    word_s1 = word_s0[34:0];
                    2'd1:    word_s1 = word_s0[38:4];
                    2'd2:    word_s1 = word_s0[42:8];
                    default: word_s1 = word_s0[46:12];
                endcase
                unique case (word_shamt[1:0])
                    2'd0:    word_shift_raw = word_s1[31:0];
                    2'd1:    word_shift_raw = word_s1[32:1];
                    2'd2:    word_shift_raw = word_s1[33:2];
                    default: word_shift_raw = word_s1[34:3];
                endcase
            end

            assign word_shift_res = word_shift_left ? bitrev32(word_shift_raw) : word_shift_raw;

            always_comb begin
                unique case (alu_result_sel_i)
                    `ALU_RESULT_ADDER: word_res32 = adder_res[31:0];
                    `ALU_RESULT_SLL,
                    `ALU_RESULT_SRL,
                    `ALU_RESULT_SRA:   word_res32 = word_shift_res;
                    `ALU_RESULT_ROL,
                    `ALU_RESULT_ROR:   word_res32 = ENABLE_ZBB ? word_shift_res : 32'b0;
                    `ALU_RESULT_CLZ,
                    `ALU_RESULT_CTZ:   word_res32 = ENABLE_ZBB ? {26'b0, lz32_lo} : 32'b0;
                    `ALU_RESULT_CPOP:  word_res32 = ENABLE_ZBB ? {26'b0, cpop32_lo} : 32'b0;
                    default:           word_res32 = 32'b0;
                endcase
            end

            assign word_res = {{32{word_res32[31]}}, word_res32};
        end else begin : gen_no_rv64_word_datapath
            assign word_res = `ZeroWord;
        end
    endgenerate

    // ========================================================================
    // 7. 晚选结果选择树（非比较族与并行比较器同时求值，末级单级 6-LUT 汇合）
    // ========================================================================
    logic normal_compare_unsigned;
    logic normal_compare_lt;

    generate
        if (ENABLE_ZBB) begin : gen_compare_res_zbb
            assign normal_compare_unsigned =
                (alu_result_sel_i == `ALU_RESULT_SLTU) ||
                (alu_result_sel_i == `ALU_RESULT_MINU) ||
                (alu_result_sel_i == `ALU_RESULT_MAXU);
            assign normal_compare_lt = normal_compare_unsigned ? compare_lt_unsigned : compare_lt_signed;
        end else begin : gen_compare_res_basic
            assign normal_compare_unsigned = (alu_result_sel_i == `ALU_RESULT_SLTU);
            assign normal_compare_lt       = normal_compare_unsigned ? compare_lt_unsigned : compare_lt_signed;
        end
    endgenerate

    // BEXT 直接复用移位器 bit[0]，其余移位/旋转直通 shift_final_res
    logic [XLEN_BITS-1:0] normal_shift_family_res;
    generate
        if (ENABLE_ZBS) begin : gen_shift_family_bext
            assign normal_shift_family_res =
                (alu_result_sel_i == `ALU_RESULT_BEXT) ?
                    {{(XLEN_BITS-1){1'b0}}, shift_raw_res[0]} : shift_final_res;
        end else begin : gen_shift_family_basic
            assign normal_shift_family_res = shift_final_res;
        end
    endgenerate

    // 杂项族：逻辑（9 类合一）、LUI 及 Zbb 字节/计数结果
    logic [XLEN_BITS-1:0] normal_misc_res;
    generate
        if (ENABLE_ZBB) begin : gen_misc_res_zbb
            always_comb begin
                unique case (alu_result_sel_i)
                    `ALU_RESULT_LUI:    normal_misc_res = mux_op2;
                    `ALU_RESULT_CLZ,
                    `ALU_RESULT_CTZ,
                    `ALU_RESULT_CPOP:   normal_misc_res = normal_bitcount_res;
                    `ALU_RESULT_SEXT_B: normal_misc_res = sext_b_res;
                    `ALU_RESULT_SEXT_H: normal_misc_res = sext_h_res;
                    `ALU_RESULT_ZEXT_H: normal_misc_res = zext_h_res;
                    `ALU_RESULT_ORC_B:  normal_misc_res = orc_b_res;
                    `ALU_RESULT_REV8:   normal_misc_res = rev8_res;
                    default:            normal_misc_res = logic_res;
                endcase
            end
        end else begin : gen_misc_res_basic
            assign normal_misc_res = (alu_result_sel_i == `ALU_RESULT_LUI) ? mux_op2 : logic_res;
        end
    endgenerate

    // 将非比较族（加法/移位/杂项）与比较器并行归约，末级以单级 6-LUT 完成比较/MIN/MAX 晚选
    logic fast_adder;
    logic fast_shift;
    logic fast_compare_set;
    logic fast_compare_minmax;
    logic [XLEN_BITS-1:0] non_compare_res;

    assign fast_adder       = (alu_result_sel_i == `ALU_RESULT_ADDER);
    assign fast_shift       = (alu_result_sel_i == `ALU_RESULT_SLL) ||
                              (alu_result_sel_i == `ALU_RESULT_SRL) ||
                              (alu_result_sel_i == `ALU_RESULT_SRA) ||
                              (ENABLE_ZBB && ((alu_result_sel_i == `ALU_RESULT_ROL) ||
                                              (alu_result_sel_i == `ALU_RESULT_ROR))) ||
                              (ENABLE_ZBS && (alu_result_sel_i == `ALU_RESULT_BEXT));
    assign fast_compare_set = (alu_result_sel_i == `ALU_RESULT_SLT) ||
                              (alu_result_sel_i == `ALU_RESULT_SLTU);
    assign fast_compare_minmax = ENABLE_ZBB &&
                                 ((alu_result_sel_i == `ALU_RESULT_MIN)  ||
                                  (alu_result_sel_i == `ALU_RESULT_MAX)  ||
                                  (alu_result_sel_i == `ALU_RESULT_MINU) ||
                                  (alu_result_sel_i == `ALU_RESULT_MAXU));

    assign non_compare_res = fast_adder ? adder_res[XLEN_BITS-1:0] :
                             fast_shift ? normal_shift_family_res  :
                                          normal_misc_res;

    logic [XLEN_BITS-1:0] normal_res;
    generate
        if (ENABLE_ZBB) begin : gen_late_select_zbb
            logic late_cmp_max;
            logic late_cmp_pick_op1;
            assign late_cmp_max      = (alu_result_sel_i == `ALU_RESULT_MAX) ||
                                       (alu_result_sel_i == `ALU_RESULT_MAXU);
            assign late_cmp_pick_op1 = normal_compare_lt ^ late_cmp_max;

            assign normal_res[0] =
                fast_compare_set    ? normal_compare_lt :
                fast_compare_minmax ? (late_cmp_pick_op1 ? alu_op1[0] : mux_op2[0]) :
                                      non_compare_res[0];
            assign normal_res[XLEN_BITS-1:1] =
                fast_compare_set    ? {(XLEN_BITS-1){1'b0}} :
                fast_compare_minmax ? (late_cmp_pick_op1 ? alu_op1[XLEN_BITS-1:1] : mux_op2[XLEN_BITS-1:1]) :
                                      non_compare_res[XLEN_BITS-1:1];
        end else begin : gen_late_select_basic
            assign normal_res[0] = fast_compare_set ? normal_compare_lt : non_compare_res[0];
            assign normal_res[XLEN_BITS-1:1] =
                fast_compare_set ? {(XLEN_BITS-1){1'b0}} : non_compare_res[XLEN_BITS-1:1];
        end
    endgenerate

    logic [XLEN_BITS-1:0] alu_res_raw;
    generate
        if (ENABLE_RV64 && (XLEN_BITS == 64)) begin : gen_final_rv64
            assign alu_res_raw = op_word ? word_res : normal_res;
        end else begin : gen_final_rv32
            assign alu_res_raw = normal_res;
        end
    endgenerate

    // ========================================================================
    // 8. 写回与前递控制信号输出
    // ========================================================================
    logic                 alu_result_write_active;
    logic                 agu_forward_op;
    logic [XLEN_BITS-1:0] agu_forward_res;
    logic                 alu_r_we;
    logic [4:0]           alu_r_waddr;
    logic                 alu_completion_ticket_live;

    assign alu_result_write_active    = (int_assert_i != `INT_ASSERT) && req_alu_i && reg_we_i;
    assign agu_forward_op             = op_add | op_sub | op_lui | op_auipc | op_shift_add;
    assign agu_forward_res            = op_lui ? mux_op2 : adder_res[XLEN_BITS-1:0];
    assign alu_r_we                   = !int_assert_i && req_alu_i && reg_we_i;
    assign alu_r_waddr                = ((int_assert_i == `INT_ASSERT) || misaligned_fetch_i) ? 5'b0 : alu_rd_i;
    assign alu_completion_ticket_live = arch_result_ticket_valid_i && !misaligned_fetch_i;

    assign alu_stall_o              = reg_we_o & ~wb_ready_i;
    assign result_o                 = alu_res_raw;
    assign agu_forward_result_o     = agu_forward_res;
    assign agu_forward_valid_o      = alu_result_write_active && agu_forward_op;
    // 将旁路唤醒有效位与 link_misaligned 解耦：非对齐异常由 alu_r_waddr 强制清零并在下一拍由 CLINT 冲刷保护架构状态
    assign bypass_valid_o           = alu_r_we && arch_result_ticket_valid_i;
    assign agu_forward_arch_valid_o = agu_forward_valid_o && alu_completion_ticket_live;
    assign compare_eq_o             = compare_eq;
    assign compare_lt_signed_o      = compare_lt_signed;
    assign compare_lt_unsigned_o    = compare_lt_unsigned;
    assign reg_we_o                 = alu_r_we;
    assign reg_waddr_o              = COMPACT_STAGE3_WADDR ? `ZeroReg : alu_r_waddr;
    assign commit_id_o              = commit_id_i;

endmodule

// ============================================================================
// 子模块：exu_alu_bitcount32
// 功能说明：平衡树 32 位前导零（通过外部位反转同时支持尾零）与 1 位计数（CPOP）
// 设计要点：
//   CPOP 采用纯 3:2 全加器 / 2:2 半加器构成的 6:3 进位保留压缩树（CSA）+ 末级 3:2 压缩，
//   不含查找表 ROM 或厂商原语，兼顾 ASIC 标准单元面积/门级深度（CMOS2 深度 34->23）
//   与 FPGA 6 输入 LUT 映射深度（严格 4 级 LUT6）。
// ============================================================================
module exu_alu_bitcount32 (
    input  wire [31:0] lz_data_i,    // 前导零输入（CTZ 时外部已位反转）
    input  wire [31:0] cpop_data_i,  // CPOP 输入原值
    output wire [5:0]  lz_o,         // 前导零计数（0..32）
    output wire [5:0]  cpop_o        // 置位比特计数（0..32）
);

    // 3:2 全加器基本单元：{cout, sum}
    function automatic [1:0] fa3;
        input a;
        input b;
        input c;
        begin
            fa3 = {(a & b) | (b & c) | (a & c), a ^ b ^ c};
        end
    endfunction

    // 2:2 半加器基本单元：{cout, sum}
    function automatic [1:0] ha2;
        input a;
        input b;
        begin
            ha2 = {a & b, a ^ b};
        end
    endfunction

    // 6:3 进位保留压缩器（3 个 FA3 + 1 个 HA2）：
    //   - ASIC 综合为紧凑标准单元全加器树，无大面积真值表解码开销
    //   - FPGA 6 输入逻辑锥自动打包为单级 LUT6
    function automatic [2:0] csa6to3;
        input [5:0] x;
        reg [1:0] a;
        reg [1:0] b;
        reg [1:0] s0;
        reg [1:0] s1;
        begin
            a       = fa3(x[0], x[1], x[2]);
            b       = fa3(x[3], x[4], x[5]);
            s0      = ha2(a[0], b[0]);
            s1      = fa3(a[1], b[1], s0[1]);
            csa6to3 = {s1[1], s1[0], s0[0]};
        end
    endfunction

    // 平衡树 32 位前导零编码器（4 -> 8 -> 16 -> 32，ASIC/FPGA 通用）
    logic [7:0]  lz_v4;
    logic [1:0]  lz_p4  [0:7];
    logic [3:0]  lz_v8;
    logic [2:0]  lz_p8  [0:3];
    logic [1:0]  lz_v16;
    logic [3:0]  lz_p16 [0:1];

    genvar i;
    generate
        for (i = 0; i < 8; i = i + 1) begin : gen_lz4
            logic [3:0] nib;
            assign nib      = lz_data_i[4*i +: 4];
            assign lz_v4[i] = |nib;
            assign lz_p4[i] = nib[3] ? 2'd0 :
                              nib[2] ? 2'd1 :
                              nib[1] ? 2'd2 : 2'd3;
        end
        for (i = 0; i < 4; i = i + 1) begin : gen_lz8
            assign lz_v8[i] = lz_v4[2*i+1] | lz_v4[2*i];
            assign lz_p8[i] = lz_v4[2*i+1] ? {1'b0, lz_p4[2*i+1]} : {1'b1, lz_p4[2*i]};
        end
        for (i = 0; i < 2; i = i + 1) begin : gen_lz16
            assign lz_v16[i] = lz_v8[2*i+1] | lz_v8[2*i];
            assign lz_p16[i] = lz_v8[2*i+1] ? {1'b0, lz_p8[2*i+1]} : {1'b1, lz_p8[2*i]};
        end
    endgenerate

    assign lz_o = lz_v16[1] ? {2'b00, lz_p16[1]} :
                  lz_v16[0] ? {2'b01, lz_p16[0]} : 6'd32;

    // 第 1 级：5 组 6:3 CSA 与 1 组 2:2 HA 并行压缩 32 位输入
    logic [2:0] pop6 [0:4];
    logic [1:0] pop2;

    generate
        for (i = 0; i < 5; i = i + 1) begin : gen_pop6
            assign pop6[i] = csa6to3(cpop_data_i[6*i +: 6]);
        end
    endgenerate

    assign pop2 = ha2(cpop_data_i[30], cpop_data_i[31]);

    // 第 2 级：按权值 2^0 / 2^1 / 2^2 并行做 6:3 与 5:3 位列压缩
    logic [2:0] col0;
    logic [2:0] col1;
    logic [2:0] col2;

    assign col0 = csa6to3({pop6[4][0], pop6[3][0], pop6[2][0], pop6[1][0], pop6[0][0], pop2[0]});
    assign col1 = csa6to3({pop6[4][1], pop6[3][1], pop6[2][1], pop6[1][1], pop6[0][1], pop2[1]});
    assign col2 = csa6to3({1'b0,       pop6[4][2], pop6[3][2], pop6[2][2], pop6[1][2], pop6[0][2]});

    // 第 3 级：两级 3:2 FA 将三列部分和（col0 + 2*col1 + 4*col2）压缩为双行，再由单级末级加法器求和
    logic [1:0] m2;
    logic [1:0] m3;
    logic [5:0] final_a;
    logic [5:0] final_b;

    assign m2      = fa3(col0[2], col1[1], col2[0]);
    assign m3      = fa3(col1[2], col2[1], m2[1]);
    assign final_a = {1'b0, col2[2], m3[0], m2[0], col0[1], col0[0]};
    assign final_b = {1'b0, m3[1],   1'b0,  1'b0,  col1[0], 1'b0};
    assign cpop_o  = final_a + final_b;

endmodule
