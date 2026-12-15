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

// 译码模块
// 纯组合逻辑电路
// 译码器把 RV32/RV64 与可选扩展编码转换为统一 DECINFO 控制字
// 控制字按功能类别分组，后级仅取所需位，避免重复进行 opcode 比较
// 未启用扩展输出非法或零控制，参数选择不增加基础配置的执行逻辑
module idu_decode #(
    parameter bit ENABLE_RV64 = 1'b0,
    parameter bit ENABLE_ZBA  = 1'b0,
    parameter bit ENABLE_ZBB  = 1'b0,
    parameter bit ENABLE_ZBS  = 1'b0,
    parameter bit ENABLE_ZBC  = 1'b0,
    parameter bit ENABLE_A    = 1'b0
) (
    input wire rst_n,

    // 来自 IF/ID 寄存器的指令和地址
    input wire [`INST_DATA_WIDTH-1:0] inst_i,       // 指令内容
    input wire [`INST_ADDR_WIDTH-1:0] inst_addr_i,  // 指令地址
    input wire                        inst_valid_i,

    // 输出到通用寄存器堆的读地址
    output wire [`REG_ADDR_WIDTH-1:0] reg1_raddr_o,  // 读通用寄存器1地址
    output wire [`REG_ADDR_WIDTH-1:0] reg2_raddr_o,  // 读通用寄存器2地址

    output wire rs1_re_o,
    output wire rs2_re_o,

    // 输出到 EXU 的译码控制信息
    output wire [ `REG_DATA_WIDTH-1:0] dec_imm_o,       // 立即数
    output wire [    `DECINFO_WIDTH-1:0] dec_info_bus_o,  // 译码信息  [18:0] 
    output wire [  `INST_ADDR_WIDTH-1:0] inst_addr_o,     // 指令地址
    output wire                          reg_we_o,        // 写通用寄存器标志
    output wire [   `REG_ADDR_WIDTH-1:0] reg_waddr_o,     // 写通用寄存器地址
    output wire                          csr_we_o,        // 写CSR寄存器标志
    output wire                          illegal_inst_o,
    output wire [`EX_INFO_BUS_WIDTH-1:0] ex_info_bus_o    // ex单元类型输出
);

    assign inst_addr_o = inst_addr_i;

    logic [31:0] inst;
    assign inst = inst_i;
    //取出指令域
    logic [6:0] opcode;
    assign opcode = inst_i[6:0];
    logic [2:0] funct3;
    assign funct3 = inst_i[14:12];
    logic [6:0] funct7;
    assign funct7 = inst_i[31:25];
    logic [5:0] funct6;
    assign funct6 = inst_i[31:26];
    logic [4:0] funct5;
    assign funct5 = inst_i[31:27];
    logic [4:0] rd;
    assign rd = inst_i[11:7];
    logic [4:0] rs1;
    assign rs1 = inst_i[19:15];
    logic [4:0] rs2;
    assign rs2 = inst_i[24:20];
    logic rs2_00000;
    assign rs2_00000 = (rs2 == 5'b00000);
    logic rs2_00001;
    assign rs2_00001 = (rs2 == 5'b00001);
    logic rs2_00010;
    assign rs2_00010 = (rs2 == 5'b00010);
    logic rs2_00100;
    assign rs2_00100 = (rs2 == 5'b00100);
    logic rs2_00101;
    assign rs2_00101 = (rs2 == 5'b00101);
    logic rs2_00111;
    assign rs2_00111 = (rs2 == 5'b00111);
    logic rs2_11000;
    assign rs2_11000 = (rs2 == 5'b11000);
    // 立即数按位共享折叠生成，见下方 dec_imm_o 归约逻辑

    // 指令opcode域的取值
    logic opcode_0110111;
    assign opcode_0110111 = (opcode == 7'b0110111);
    logic opcode_0010111;
    assign opcode_0010111 = (opcode == 7'b0010111);
    logic opcode_1101111;
    assign opcode_1101111 = (opcode == 7'b1101111);
    logic opcode_1100111;
    assign opcode_1100111 = (opcode == 7'b1100111);
    logic opcode_1100011;
    assign opcode_1100011 = (opcode == 7'b1100011);
    logic opcode_0000011;
    assign opcode_0000011 = (opcode == 7'b0000011);
    logic opcode_0100011;
    assign opcode_0100011 = (opcode == 7'b0100011);
    logic opcode_0010011;
    assign opcode_0010011 = (opcode == 7'b0010011);
    logic opcode_0011011;
    assign opcode_0011011 = (opcode == 7'b0011011);
    logic opcode_0110011;
    assign opcode_0110011 = (opcode == 7'b0110011);
    logic opcode_0111011;
    assign opcode_0111011 = (opcode == 7'b0111011);
    logic opcode_0001111;
    assign opcode_0001111 = (opcode == 7'b0001111);
    logic opcode_0101111;
    assign opcode_0101111 = (opcode == 7'b0101111);
    logic opcode_1110011;
    assign opcode_1110011 = (opcode == 7'b1110011);

    // 指令funct3域的取值
    logic funct3_000;
    assign funct3_000 = (funct3 == 3'b000);
    logic funct3_001;
    assign funct3_001 = (funct3 == 3'b001);
    logic funct3_010;
    assign funct3_010 = (funct3 == 3'b010);
    logic funct3_011;
    assign funct3_011 = (funct3 == 3'b011);
    logic funct3_100;
    assign funct3_100 = (funct3 == 3'b100);
    logic funct3_101;
    assign funct3_101 = (funct3 == 3'b101);
    logic funct3_110;
    assign funct3_110 = (funct3 == 3'b110);
    logic funct3_111;
    assign funct3_111 = (funct3 == 3'b111);

    // 指令funct7域的取值
    logic funct7_0000000;
    assign funct7_0000000 = (funct7 == 7'b0000000);
    logic funct7_0000100;
    assign funct7_0000100 = (funct7 == 7'b0000100);
    logic funct7_0000101;
    assign funct7_0000101 = (funct7 == 7'b0000101);
    logic funct7_0010100;
    assign funct7_0010100 = (funct7 == 7'b0010100);
    logic funct7_0010000;
    assign funct7_0010000 = (funct7 == 7'b0010000);
    logic funct7_0100000;
    assign funct7_0100000 = (funct7 == 7'b0100000);
    logic funct7_0100100;
    assign funct7_0100100 = (funct7 == 7'b0100100);
    logic funct7_0110100;
    assign funct7_0110100 = (funct7 == 7'b0110100);
    logic funct7_0110000;
    assign funct7_0110000 = (funct7 == 7'b0110000);
    logic funct7_0110101;
    assign funct7_0110101 = (funct7 == 7'b0110101);
    logic funct7_0000001;
    assign funct7_0000001 = (funct7 == 7'b0000001);
    logic funct6_000000;
    assign funct6_000000 = (funct6 == 6'b000000);
    logic funct6_000010;
    assign funct6_000010 = (funct6 == 6'b000010);
    logic funct6_001010;
    assign funct6_001010 = (funct6 == 6'b001010);
    logic funct6_010000;
    assign funct6_010000 = (funct6 == 6'b010000);
    logic funct6_010010;
    assign funct6_010010 = (funct6 == 6'b010010);
    logic funct6_011010;
    assign funct6_011010 = (funct6 == 6'b011010);
    logic funct6_011000;
    assign funct6_011000 = (funct6 == 6'b011000);

    logic inst_slli_funct_valid;
    logic inst_srli_funct_valid;
    logic inst_srai_funct_valid;
    logic inst_rev8_funct_valid;
    logic inst_rori_funct_valid;
    logic inst_zext_h_opcode;
    logic inst_bseti_funct_valid;
    logic inst_bexti_funct_valid;
    logic inst_bclri_funct_valid;
    logic inst_binvi_funct_valid;

    generate
        if (ENABLE_RV64) begin : gen_rv64_decode_fields
            assign inst_slli_funct_valid = funct6_000000;
            assign inst_srli_funct_valid = funct6_000000;
            assign inst_srai_funct_valid = funct6_010000;
            assign inst_rev8_funct_valid = funct7_0110101;
            assign inst_rori_funct_valid = funct6_011000;
            assign inst_zext_h_opcode = opcode_0111011;
            assign inst_bseti_funct_valid = funct6_001010;
            assign inst_bexti_funct_valid = funct6_010010;
            assign inst_bclri_funct_valid = funct6_010010;
            assign inst_binvi_funct_valid = funct6_011010;
        end else begin : gen_rv32_decode_fields
            assign inst_slli_funct_valid = funct7_0000000;
            assign inst_srli_funct_valid = funct7_0000000;
            assign inst_srai_funct_valid = funct7_0100000;
            assign inst_rev8_funct_valid = funct7_0110100;
            assign inst_rori_funct_valid = funct7_0110000;
            assign inst_zext_h_opcode = opcode_0110011;
            assign inst_bseti_funct_valid = funct7_0010100;
            assign inst_bexti_funct_valid = funct7_0100100;
            assign inst_bclri_funct_valid = funct7_0100100;
            assign inst_binvi_funct_valid = funct7_0110100;
        end
    endgenerate

    // 译码出具体指令控制信号
    logic inst_lui;
    assign inst_lui = opcode_0110111;
    logic inst_auipc;
    assign inst_auipc = opcode_0010111;
    logic inst_jal;
    assign inst_jal = opcode_1101111;
    logic inst_jalr;
    assign inst_jalr = opcode_1100111 & funct3_000;
    logic inst_beq;
    assign inst_beq = opcode_1100011 & funct3_000;
    logic inst_bne;
    assign inst_bne = opcode_1100011 & funct3_001;
    logic inst_blt;
    assign inst_blt = opcode_1100011 & funct3_100;
    logic inst_bge;
    assign inst_bge = opcode_1100011 & funct3_101;
    logic inst_bltu;
    assign inst_bltu = opcode_1100011 & funct3_110;
    logic inst_bgeu;
    assign inst_bgeu = opcode_1100011 & funct3_111;
    logic inst_lb;
    assign inst_lb = opcode_0000011 & funct3_000;
    logic inst_lh;
    assign inst_lh = opcode_0000011 & funct3_001;
    logic inst_lw;
    assign inst_lw = opcode_0000011 & funct3_010;
    logic inst_lwu;
    assign inst_lwu = (ENABLE_RV64) & opcode_0000011 & funct3_110;
    logic inst_ld;
    assign inst_ld = (ENABLE_RV64) & opcode_0000011 & funct3_011;
    logic inst_lbu;
    assign inst_lbu = opcode_0000011 & funct3_100;
    logic inst_lhu;
    assign inst_lhu = opcode_0000011 & funct3_101;
    logic inst_sb;
    assign inst_sb = opcode_0100011 & funct3_000;
    logic inst_sh;
    assign inst_sh = opcode_0100011 & funct3_001;
    logic inst_sw;
    assign inst_sw = opcode_0100011 & funct3_010;
    logic inst_sd;
    assign inst_sd = (ENABLE_RV64) & opcode_0100011 & funct3_011;
    logic inst_addi;
    assign inst_addi = opcode_0010011 & funct3_000;
    logic inst_slti;
    assign inst_slti = opcode_0010011 & funct3_010;
    logic inst_sltiu;
    assign inst_sltiu = opcode_0010011 & funct3_011;
    logic inst_xori;
    assign inst_xori = opcode_0010011 & funct3_100;
    logic inst_ori;
    assign inst_ori = opcode_0010011 & funct3_110;
    logic inst_andi;
    assign inst_andi = opcode_0010011 & funct3_111;
    logic inst_slli;
    assign inst_slli = opcode_0010011 & funct3_001 & inst_slli_funct_valid;
    logic inst_srli;
    assign inst_srli = opcode_0010011 & funct3_101 & inst_srli_funct_valid;
    logic inst_srai;
    assign inst_srai = opcode_0010011 & funct3_101 & inst_srai_funct_valid;
    logic inst_addiw;
    assign inst_addiw = (ENABLE_RV64) & opcode_0011011 & funct3_000;
    logic inst_slliw;
    assign inst_slliw = (ENABLE_RV64) & opcode_0011011 & funct3_001 & funct7_0000000;
    logic inst_srliw;
    assign inst_srliw = (ENABLE_RV64) & opcode_0011011 & funct3_101 & funct7_0000000;
    logic inst_sraiw;
    assign inst_sraiw = (ENABLE_RV64) & opcode_0011011 & funct3_101 & funct7_0100000;
    logic inst_add;
    assign inst_add = opcode_0110011 & funct3_000 & funct7_0000000;
    logic inst_sub;
    assign inst_sub = opcode_0110011 & funct3_000 & funct7_0100000;
    logic inst_sll;
    assign inst_sll = opcode_0110011 & funct3_001 & funct7_0000000;
    logic inst_slt;
    assign inst_slt = opcode_0110011 & funct3_010 & funct7_0000000;
    logic inst_sltu;
    assign inst_sltu = opcode_0110011 & funct3_011 & funct7_0000000;
    logic inst_xor;
    assign inst_xor = opcode_0110011 & funct3_100 & funct7_0000000;
    logic inst_srl;
    assign inst_srl = opcode_0110011 & funct3_101 & funct7_0000000;
    logic inst_sra;
    assign inst_sra = opcode_0110011 & funct3_101 & funct7_0100000;
    logic inst_or;
    assign inst_or = opcode_0110011 & funct3_110 & funct7_0000000;
    logic inst_and;
    assign inst_and = opcode_0110011 & funct3_111 & funct7_0000000;
    logic inst_addw;
    assign inst_addw = (ENABLE_RV64) & opcode_0111011 & funct3_000 & funct7_0000000;
    logic inst_subw;
    assign inst_subw = (ENABLE_RV64) & opcode_0111011 & funct3_000 & funct7_0100000;
    logic inst_sllw;
    assign inst_sllw = (ENABLE_RV64) & opcode_0111011 & funct3_001 & funct7_0000000;
    logic inst_srlw;
    assign inst_srlw = (ENABLE_RV64) & opcode_0111011 & funct3_101 & funct7_0000000;
    logic inst_sraw;
    assign inst_sraw = (ENABLE_RV64) & opcode_0111011 & funct3_101 & funct7_0100000;
    logic inst_slli_uw;
    assign inst_slli_uw = ((ENABLE_RV64) && (ENABLE_ZBA)) & opcode_0011011 & funct3_001 & funct6_000010;
    logic inst_add_uw;
    assign inst_add_uw = ((ENABLE_RV64) && (ENABLE_ZBA)) & opcode_0111011 & funct3_000 & funct7_0000100;
    logic inst_sh1add;
    assign inst_sh1add = (ENABLE_ZBA) & opcode_0110011 & funct3_010 & funct7_0010000;
    logic inst_sh2add;
    assign inst_sh2add = (ENABLE_ZBA) & opcode_0110011 & funct3_100 & funct7_0010000;
    logic inst_sh3add;
    assign inst_sh3add = (ENABLE_ZBA) & opcode_0110011 & funct3_110 & funct7_0010000;
    logic inst_sh1add_uw;
    assign inst_sh1add_uw = ((ENABLE_RV64) && (ENABLE_ZBA)) & opcode_0111011 & funct3_010 & funct7_0010000;
    logic inst_sh2add_uw;
    assign inst_sh2add_uw = ((ENABLE_RV64) && (ENABLE_ZBA)) & opcode_0111011 & funct3_100 & funct7_0010000;
    logic inst_sh3add_uw;
    assign inst_sh3add_uw = ((ENABLE_RV64) && (ENABLE_ZBA)) & opcode_0111011 & funct3_110 & funct7_0010000;
    logic inst_andn;
    assign inst_andn = (ENABLE_ZBB) & opcode_0110011 & funct3_111 & funct7_0100000;
    logic inst_orn;
    assign inst_orn = (ENABLE_ZBB) & opcode_0110011 & funct3_110 & funct7_0100000;
    logic inst_xnor;
    assign inst_xnor = (ENABLE_ZBB) & opcode_0110011 & funct3_100 & funct7_0100000;
    logic inst_clz;
    assign inst_clz = (ENABLE_ZBB) & opcode_0010011 & funct3_001 & funct7_0110000 & rs2_00000;
    logic inst_ctz;
    assign inst_ctz = (ENABLE_ZBB) & opcode_0010011 & funct3_001 & funct7_0110000 & rs2_00001;
    logic inst_cpop;
    assign inst_cpop = (ENABLE_ZBB) & opcode_0010011 & funct3_001 & funct7_0110000 & rs2_00010;
    logic inst_clzw;
    assign inst_clzw = ((ENABLE_RV64) && (ENABLE_ZBB)) & opcode_0011011 & funct3_001 & funct7_0110000 & rs2_00000;
    logic inst_ctzw;
    assign inst_ctzw = ((ENABLE_RV64) && (ENABLE_ZBB)) & opcode_0011011 & funct3_001 & funct7_0110000 & rs2_00001;
    logic inst_cpopw;
    assign inst_cpopw = ((ENABLE_RV64) && (ENABLE_ZBB)) & opcode_0011011 & funct3_001 & funct7_0110000 & rs2_00010;
    logic inst_min;
    assign inst_min = (ENABLE_ZBB) & opcode_0110011 & funct3_100 & funct7_0000101;
    logic inst_minu;
    assign inst_minu = (ENABLE_ZBB) & opcode_0110011 & funct3_101 & funct7_0000101;
    logic inst_max;
    assign inst_max = (ENABLE_ZBB) & opcode_0110011 & funct3_110 & funct7_0000101;
    logic inst_maxu;
    assign inst_maxu = (ENABLE_ZBB) & opcode_0110011 & funct3_111 & funct7_0000101;
    logic inst_orc_b;
    assign inst_orc_b = (ENABLE_ZBB) & opcode_0010011 & funct3_101 & funct7_0010100 & rs2_00111;
    logic inst_rev8;
    assign inst_rev8 = (ENABLE_ZBB) & opcode_0010011 & funct3_101 &
                     inst_rev8_funct_valid & rs2_11000;
    logic inst_rol;
    assign inst_rol = (ENABLE_ZBB) & opcode_0110011 & funct3_001 & funct7_0110000;
    logic inst_ror;
    assign inst_ror = (ENABLE_ZBB) & opcode_0110011 & funct3_101 & funct7_0110000;
    logic inst_rolw;
    assign inst_rolw = ((ENABLE_RV64) && (ENABLE_ZBB)) & opcode_0111011 & funct3_001 & funct7_0110000;
    logic inst_rorw;
    assign inst_rorw = ((ENABLE_RV64) && (ENABLE_ZBB)) & opcode_0111011 & funct3_101 & funct7_0110000;
    logic inst_rori;
    assign inst_rori = (ENABLE_ZBB) & opcode_0010011 & funct3_101 &
                     inst_rori_funct_valid;
    logic inst_roriw;
    assign inst_roriw = ((ENABLE_RV64) && (ENABLE_ZBB)) & opcode_0011011 & funct3_101 & funct7_0110000;
    logic inst_sext_b;
    assign inst_sext_b = (ENABLE_ZBB) & opcode_0010011 & funct3_001 & funct7_0110000 & rs2_00100;
    logic inst_sext_h;
    assign inst_sext_h = (ENABLE_ZBB) & opcode_0010011 & funct3_001 & funct7_0110000 & rs2_00101;
    logic inst_zext_h;
    assign inst_zext_h = (ENABLE_ZBB) & inst_zext_h_opcode &
                       funct3_100 & funct7_0000100 & rs2_00000;
    logic inst_bset;
    assign inst_bset = (ENABLE_ZBS) & opcode_0110011 & funct3_001 & funct7_0010100;
    logic inst_bext;
    assign inst_bext = (ENABLE_ZBS) & opcode_0110011 & funct3_101 & funct7_0100100;
    logic inst_bseti;
    assign inst_bseti = (ENABLE_ZBS) & opcode_0010011 & funct3_001 &
                      inst_bseti_funct_valid;
    logic inst_bexti;
    assign inst_bexti = (ENABLE_ZBS) & opcode_0010011 & funct3_101 &
                      inst_bexti_funct_valid;
    logic inst_bclr;
    assign inst_bclr = (ENABLE_ZBS) & opcode_0110011 & funct3_001 & funct7_0100100;
    logic inst_bclri;
    assign inst_bclri = (ENABLE_ZBS) & opcode_0010011 & funct3_001 &
                      inst_bclri_funct_valid;
    logic inst_binv;
    assign inst_binv = (ENABLE_ZBS) & opcode_0110011 & funct3_001 & funct7_0110100;
    logic inst_binvi;
    assign inst_binvi = (ENABLE_ZBS) & opcode_0010011 & funct3_001 &
                      inst_binvi_funct_valid;
    logic inst_clmul;
    assign inst_clmul = (ENABLE_ZBC) & opcode_0110011 & funct3_001 & funct7_0000101;
    logic inst_clmulr;
    assign inst_clmulr = (ENABLE_ZBC) & opcode_0110011 & funct3_010 & funct7_0000101;
    logic inst_clmulh;
    assign inst_clmulh = (ENABLE_ZBC) & opcode_0110011 & funct3_011 & funct7_0000101;
    logic inst_fence;
    assign inst_fence = opcode_0001111 & funct3_000;
    logic inst_ecall;
    assign inst_ecall = (inst == `INST_ECALL);
    logic inst_ebreak;
    assign inst_ebreak = (inst == `INST_EBREAK);
    logic inst_fence_i;
    assign inst_fence_i = opcode_0001111 & funct3_001;
    logic inst_csrrw;
    assign inst_csrrw = opcode_1110011 & funct3_001;
    logic inst_csrrs;
    assign inst_csrrs = opcode_1110011 & funct3_010;
    logic inst_csrrc;
    assign inst_csrrc = opcode_1110011 & funct3_011;
    logic inst_csrrwi;
    assign inst_csrrwi = opcode_1110011 & funct3_101;
    logic inst_csrrsi;
    assign inst_csrrsi = opcode_1110011 & funct3_110;
    logic inst_csrrci;
    assign inst_csrrci = opcode_1110011 & funct3_111;
    logic inst_mul_type;
    assign inst_mul_type = opcode_0110011 | ((ENABLE_RV64) & opcode_0111011);
    logic inst_div_type;
    assign inst_div_type = opcode_0110011 | ((ENABLE_RV64) & opcode_0111011);
    logic inst_mulw;
    assign inst_mulw = (ENABLE_RV64) & opcode_0111011 & funct3_000 & funct7_0000001;
    logic inst_divw;
    assign inst_divw = (ENABLE_RV64) & opcode_0111011 & funct3_100 & funct7_0000001;
    logic inst_divuw;
    assign inst_divuw = (ENABLE_RV64) & opcode_0111011 & funct3_101 & funct7_0000001;
    logic inst_remw;
    assign inst_remw = (ENABLE_RV64) & opcode_0111011 & funct3_110 & funct7_0000001;
    logic inst_remuw;
    assign inst_remuw = (ENABLE_RV64) & opcode_0111011 & funct3_111 & funct7_0000001;
    logic inst_mul_low;
    assign inst_mul_low = opcode_0110011 & funct3_000 & funct7_0000001;
    logic inst_mul;
    assign inst_mul = inst_mul_low | inst_mulw;
    logic inst_mulh;
    assign inst_mulh = opcode_0110011 & funct3_001 & funct7_0000001;
    logic inst_mulhsu;
    assign inst_mulhsu = opcode_0110011 & funct3_010 & funct7_0000001;
    logic inst_mulhu;
    assign inst_mulhu = opcode_0110011 & funct3_011 & funct7_0000001;
    logic inst_div;
    assign inst_div = inst_div_type & funct3_100 & funct7_0000001;
    logic inst_divu;
    assign inst_divu = inst_div_type & funct3_101 & funct7_0000001;
    logic inst_rem;
    assign inst_rem = inst_div_type & funct3_110 & funct7_0000001;
    logic inst_remu;
    assign inst_remu = inst_div_type & funct3_111 & funct7_0000001;
    logic inst_nop;
    assign inst_nop = (inst == `INST_NOP);
    logic inst_wfi;
    assign inst_wfi = (inst == `INST_WFI);
    logic inst_mret;
    assign inst_mret = (inst == `INST_MRET);
    logic inst_dret;
    assign inst_dret = (inst == `INST_DRET);
    logic inst_sret;
    assign inst_sret = (inst == 32'h10200073);
    logic inst_sfence_vma;
    assign inst_sfence_vma = opcode_1110011 & funct3_000 & (funct7 == 7'b0001001);
    logic amo_width_w;
    assign amo_width_w = funct3_010;
    logic amo_width_d;
    assign amo_width_d = ((ENABLE_RV64) && (ENABLE_A)) & funct3_011;
    logic inst_amo_width_valid;
    logic inst_amo_base;
    logic [`AMO_OP_WIDTH-1:0] inst_amo_op;
    logic inst_amo_known;
    logic inst_lr;
    logic inst_sc;
    logic inst_type_amo_rmw;
    logic inst_type_atomic;
    logic inst_amo_d;
    logic inst_amo_w;

    generate
        if (ENABLE_A) begin : gen_a_decode
            assign inst_amo_width_valid = amo_width_w | amo_width_d;
            assign inst_amo_base = opcode_0101111 & inst_amo_width_valid;

            always_comb begin
                inst_amo_op = `AMO_OP_NONE;
                inst_amo_known = 1'b0;
                if (inst_amo_base) begin
                    unique case (funct5)
                        5'b00010: begin
                            inst_amo_op = `AMO_OP_LR;
                            inst_amo_known = rs2_00000;
                        end
                        5'b00011: begin
                            inst_amo_op = `AMO_OP_SC;
                            inst_amo_known = 1'b1;
                        end
                        5'b00001: begin
                            inst_amo_op = `AMO_OP_SWAP;
                            inst_amo_known = 1'b1;
                        end
                        5'b00000: begin
                            inst_amo_op = `AMO_OP_ADD;
                            inst_amo_known = 1'b1;
                        end
                        5'b00100: begin
                            inst_amo_op = `AMO_OP_XOR;
                            inst_amo_known = 1'b1;
                        end
                        5'b01100: begin
                            inst_amo_op = `AMO_OP_AND;
                            inst_amo_known = 1'b1;
                        end
                        5'b01000: begin
                            inst_amo_op = `AMO_OP_OR;
                            inst_amo_known = 1'b1;
                        end
                        5'b10000: begin
                            inst_amo_op = `AMO_OP_MIN;
                            inst_amo_known = 1'b1;
                        end
                        5'b10100: begin
                            inst_amo_op = `AMO_OP_MAX;
                            inst_amo_known = 1'b1;
                        end
                        5'b11000: begin
                            inst_amo_op = `AMO_OP_MINU;
                            inst_amo_known = 1'b1;
                        end
                        5'b11100: begin
                            inst_amo_op = `AMO_OP_MAXU;
                            inst_amo_known = 1'b1;
                        end
                        default: begin
                            inst_amo_op = `AMO_OP_NONE;
                            inst_amo_known = 1'b0;
                        end
                    endcase
                end
            end

            assign inst_lr = inst_amo_known && (inst_amo_op == `AMO_OP_LR);
            assign inst_sc = inst_amo_known && (inst_amo_op == `AMO_OP_SC);
            assign inst_type_amo_rmw = inst_amo_known && !inst_lr && !inst_sc;
            assign inst_type_atomic = inst_amo_known;
            assign inst_amo_d = inst_type_atomic & amo_width_d;
            assign inst_amo_w = inst_type_atomic & amo_width_w;
        end else begin : gen_no_a_decode
            assign inst_amo_width_valid = 1'b0;
            assign inst_amo_base = 1'b0;
            always_comb begin
                inst_amo_op = `AMO_OP_NONE;
                inst_amo_known = 1'b0;
            end
            assign inst_lr = 1'b0;
            assign inst_sc = 1'b0;
            assign inst_type_amo_rmw = 1'b0;
            assign inst_type_atomic = 1'b0;
            assign inst_amo_d = 1'b0;
            assign inst_amo_w = 1'b0;
        end
    endgenerate

    // 将指令分类 - 提前计算常用指令类型分组，避免重复判断
    logic inst_type_load;
    assign inst_type_load = inst_lb | inst_lh | inst_lw | inst_lbu | inst_lhu | inst_lwu | inst_ld;
    logic inst_type_store;
    assign inst_type_store = inst_sb | inst_sh | inst_sw | inst_sd;
    logic inst_type_branch;
    assign inst_type_branch = inst_beq | inst_bne | inst_blt | inst_bge | inst_bltu | inst_bgeu;
    logic inst_type_op_imm;
    assign inst_type_op_imm = inst_addi | inst_slti | inst_sltiu | inst_xori | inst_ori | inst_andi |
                            inst_slli | inst_srli | inst_srai;
    logic inst_type_op;
    assign inst_type_op = inst_add | inst_sub | inst_sll | inst_slt | inst_sltu | inst_xor |
                        inst_srl | inst_sra | inst_or | inst_and;
    logic inst_type_op_imm_32;
    assign inst_type_op_imm_32 = inst_addiw | inst_slliw | inst_srliw | inst_sraiw;
    logic inst_type_op_32;
    assign inst_type_op_32 = inst_addw | inst_subw | inst_sllw | inst_srlw | inst_sraw;
    logic inst_type_op_imm_zba;
    assign inst_type_op_imm_zba = inst_slli_uw;
    logic inst_type_op_zba;
    assign inst_type_op_zba = inst_add_uw | inst_sh1add | inst_sh2add | inst_sh3add |
                             inst_sh1add_uw | inst_sh2add_uw | inst_sh3add_uw;
    logic inst_type_op_imm_zbb;
    assign inst_type_op_imm_zbb = inst_clz | inst_ctz | inst_cpop |
                                inst_clzw | inst_ctzw | inst_cpopw |
                                inst_orc_b | inst_rev8 | inst_rori | inst_roriw |
                                inst_sext_b | inst_sext_h | inst_zext_h;
    logic inst_type_op_zbb;
    assign inst_type_op_zbb = inst_andn | inst_orn | inst_xnor |
                            inst_min | inst_max | inst_minu | inst_maxu |
                            inst_rol | inst_ror | inst_rolw | inst_rorw;
    logic inst_type_op_zbs;
    assign inst_type_op_zbs = inst_bset | inst_bext | inst_bclr | inst_binv;
    logic inst_type_op_imm_zbs;
    assign inst_type_op_imm_zbs = inst_bseti | inst_bexti | inst_bclri | inst_binvi;
    logic inst_type_op_mul_low;
    assign inst_type_op_mul_low = 1'b0;
    logic inst_type_csr;
    assign inst_type_csr = inst_csrrw | inst_csrrs | inst_csrrc | inst_csrrwi | inst_csrrsi | inst_csrrci;
    // CSR 指令只能访问本核实现的寄存器。未实现地址必须进入
    // illegal-instruction 处理，不能当作返回零的普通 CSR 读改写。
    logic implemented_csr;
    assign implemented_csr = (inst[31:20] == `CSR_MSTATUS) || (inst[31:20] == `CSR_MISA) ||
        (inst[31:20] == `CSR_MEDELEG) || (inst[31:20] == `CSR_MIDELEG) ||
        (inst[31:20] == `CSR_MIE) || (inst[31:20] == `CSR_MTVEC) ||
        (inst[31:20] == `CSR_MCOUNTEREN) || (inst[31:20] == `CSR_MSCRATCH) ||
        (inst[31:20] == `CSR_MEPC) || (inst[31:20] == `CSR_MCAUSE) ||
        (inst[31:20] == `CSR_MTVAL) || (inst[31:20] == `CSR_MIP) ||
        (inst[31:20] == `CSR_MCOUNTINHIBIT) ||
        (inst[31:20] == `CSR_MCYCLE) || (inst[31:20] == `CSR_MINSTRET) ||
        (!ENABLE_RV64 && ((inst[31:20] == `CSR_MCYCLEH) ||
                          (inst[31:20] == `CSR_MINSTRETH))) ||
        (inst[31:20] == `CSR_CYCLE) || (inst[31:20] == `CSR_TIME) ||
        (!ENABLE_RV64 && ((inst[31:20] == `CSR_CYCLEH) ||
                          (inst[31:20] == `CSR_TIMEH))) ||
        (inst[31:20] == `CSR_MVENDORID) || (inst[31:20] == `CSR_MARCHID) ||
        (inst[31:20] == `CSR_MIMPID) || (inst[31:20] == `CSR_MHARTID);
    logic csr_write_attempt;
    assign csr_write_attempt = inst_csrrw || inst_csrrwi ||
        ((inst_csrrs || inst_csrrc) && (rs1 != 5'd0)) ||
        ((inst_csrrsi || inst_csrrci) && (rs1 != 5'd0));
    logic csr_read_only;
    assign csr_read_only = (inst[31:30] == 2'b11);
    logic unsupported_csr;
    assign unsupported_csr = inst_type_csr &&
        (!implemented_csr || (csr_read_only && csr_write_attempt));

    // 优化乘除法类型指令判断，避免重复逻辑
    logic inst_type_mul;
    assign inst_type_mul = inst_mul | inst_mulh | inst_mulhsu | inst_mulhu |
                         inst_clmul | inst_clmulh | inst_clmulr;
    logic inst_type_div;
    assign inst_type_div = inst_div | inst_divu | inst_rem | inst_remu;
    logic inst_type_muldiv;
    assign inst_type_muldiv = inst_type_mul | inst_type_div;

    // 立即数指令分组
    logic inst_i_type;
    assign inst_i_type = inst_addi | inst_addiw | inst_slti | inst_sltiu | inst_xori | inst_ori | inst_andi | inst_type_load | inst_jalr;
    logic inst_shift_i_type;
    assign inst_shift_i_type = inst_slli | inst_srli | inst_srai | inst_slli_uw | inst_rori |
                             inst_bseti | inst_bexti | inst_bclri | inst_binvi;
    logic inst_shiftw_i_type;
    assign inst_shiftw_i_type = inst_slliw | inst_srliw | inst_sraiw | inst_roriw;
    logic inst_csr_i_type;
    assign inst_csr_i_type = inst_csrrwi | inst_csrrsi | inst_csrrci;

    // 立即数选择控制（inst_jalr 已并入 inst_i_type，消除重复的 jr 立即数通道）
    logic inst_sel_u_imm;
    logic inst_sel_j_imm;
    logic inst_sel_b_imm;
    logic inst_sel_s_imm;
    logic inst_sel_i_imm;
    logic inst_sel_csr_imm;
    logic inst_sel_shift_imm;
    logic inst_sel_shiftw_imm;

    assign inst_sel_u_imm      = inst_lui | inst_auipc;
    assign inst_sel_j_imm      = inst_jal;
    assign inst_sel_b_imm      = inst_type_branch;
    assign inst_sel_s_imm      = inst_type_store;
    assign inst_sel_i_imm      = inst_i_type;
    assign inst_sel_csr_imm    = inst_csr_i_type;
    assign inst_sel_shift_imm  = inst_shift_i_type;
    assign inst_sel_shiftw_imm = inst_shiftw_i_type;

    // 按 RISC-V 立即数位段共享规律折叠多路选择，显著减少 LUT 与 MUXF 开销
    logic        imm_sel_bsi;
    logic        imm_sel_jbsi;
    logic        imm_sel_uj;
    logic        imm_sel_jis_low;
    logic        imm_sel_bs;
    logic        imm_sel_is_bit0;
    logic        imm_sign_jbsi;
    logic        imm_sign_bsi;
    logic [31:0] dec_imm_low32;

    assign imm_sel_bsi     = inst_sel_b_imm | inst_sel_s_imm | inst_sel_i_imm;
    assign imm_sel_jbsi    = inst_sel_j_imm | imm_sel_bsi;
    assign imm_sel_uj      = inst_sel_u_imm | inst_sel_j_imm;
    assign imm_sel_jis_low = inst_sel_j_imm | inst_sel_i_imm | inst_sel_shift_imm | inst_sel_shiftw_imm;
    assign imm_sel_bs      = inst_sel_b_imm | inst_sel_s_imm;
    assign imm_sel_is_bit0 = inst_sel_i_imm | inst_sel_shift_imm | inst_sel_shiftw_imm;
    assign imm_sign_jbsi   = imm_sel_jbsi & inst[31];
    assign imm_sign_bsi    = imm_sel_bsi  & inst[31];

    assign dec_imm_low32[31:20] = ({12{inst_sel_u_imm}} & inst[31:20]) | {12{imm_sign_jbsi}};
    assign dec_imm_low32[19:12] = ({8{imm_sel_uj}} & inst[19:12])      | {8{imm_sign_bsi}};
    assign dec_imm_low32[11]    = (inst_sel_j_imm & inst[20]) |
                                  (inst_sel_b_imm & inst[7])  |
                                  ((inst_sel_s_imm | inst_sel_i_imm) & inst[31]);
    assign dec_imm_low32[10:6]  = {5{imm_sel_jbsi}} & inst[30:26];
    assign dec_imm_low32[5]     = (imm_sel_jbsi | inst_sel_shift_imm) & inst[25];
    assign dec_imm_low32[4:1]   = ({4{imm_sel_jis_low}}  & inst[24:21]) |
                                  ({4{imm_sel_bs}}       & inst[11:8])  |
                                  ({4{inst_sel_csr_imm}} & inst[19:16]);
    assign dec_imm_low32[0]     = (imm_sel_is_bit0  & inst[20]) |
                                  (inst_sel_s_imm   & inst[7])  |
                                  (inst_sel_csr_imm & inst[15]);

    generate
        if (ENABLE_RV64) begin : gen_rv64_imm_ext
            logic imm_sign_ext64;
            assign imm_sign_ext64 = (inst_sel_u_imm | imm_sel_jbsi) & inst[31];
            assign dec_imm_o      = {{(`REG_DATA_WIDTH-32){imm_sign_ext64}}, dec_imm_low32};
        end else begin : gen_rv32_imm_ext
            assign dec_imm_o = dec_imm_low32[`REG_DATA_WIDTH-1:0];
        end
    endgenerate

    logic [`DECINFO_ALU_BUS_WIDTH-1:0] dec_alu_info_bus;
    assign dec_alu_info_bus[`DECINFO_GRP_BUS]    = `DECINFO_GRP_ALU;
    assign dec_alu_info_bus[`DECINFO_ALU_LUI]    = inst_lui;
    assign dec_alu_info_bus[`DECINFO_ALU_AUIPC]  = inst_auipc;
    assign dec_alu_info_bus[`DECINFO_ALU_ADD]    = inst_add | inst_addi | inst_addw | inst_addiw | inst_add_uw;
    assign dec_alu_info_bus[`DECINFO_ALU_SUB]    = inst_sub | inst_subw;
    assign dec_alu_info_bus[`DECINFO_ALU_SLL]    = inst_sll | inst_slli | inst_sllw | inst_slliw | inst_slli_uw;
    assign dec_alu_info_bus[`DECINFO_ALU_SLT]    = inst_slt | inst_slti;
    assign dec_alu_info_bus[`DECINFO_ALU_SLTU]   = inst_sltu | inst_sltiu;
    assign dec_alu_info_bus[`DECINFO_ALU_XOR]    = (inst_xor | inst_xori);
    assign dec_alu_info_bus[`DECINFO_ALU_SRL]    = inst_srl | inst_srli | inst_srlw | inst_srliw;
    assign dec_alu_info_bus[`DECINFO_ALU_SRA]    = inst_sra | inst_srai | inst_sraw | inst_sraiw;
    assign dec_alu_info_bus[`DECINFO_ALU_OR]     = inst_or | inst_ori;
    assign dec_alu_info_bus[`DECINFO_ALU_AND]    = inst_and | inst_andi;
    assign dec_alu_info_bus[`DECINFO_ALU_OP2IMM] = opcode_0010011 | opcode_0011011 | inst_lui | inst_auipc;
    assign dec_alu_info_bus[`DECINFO_ALU_OP1PC]  = inst_auipc;
    assign dec_alu_info_bus[`DECINFO_ALU_WORD]   = inst_addiw | inst_slliw | inst_srliw | inst_sraiw |
                                                   inst_addw | inst_subw | inst_sllw | inst_srlw | inst_sraw |
                                                   inst_clzw | inst_ctzw | inst_cpopw |
                                                   inst_rolw | inst_rorw | inst_roriw;
    assign dec_alu_info_bus[`DECINFO_ALU_ZEXT32] = inst_slli_uw | inst_add_uw |
                                                   inst_sh1add_uw | inst_sh2add_uw | inst_sh3add_uw;
    assign dec_alu_info_bus[`DECINFO_ALU_SH1ADD] = inst_sh1add | inst_sh1add_uw;
    assign dec_alu_info_bus[`DECINFO_ALU_SH2ADD] = inst_sh2add | inst_sh2add_uw;
    assign dec_alu_info_bus[`DECINFO_ALU_SH3ADD] = inst_sh3add | inst_sh3add_uw;
    assign dec_alu_info_bus[`DECINFO_ALU_ANDN]   = inst_andn;
    assign dec_alu_info_bus[`DECINFO_ALU_MIN]    = inst_min;
    assign dec_alu_info_bus[`DECINFO_ALU_MAX]    = inst_max;
    assign dec_alu_info_bus[`DECINFO_ALU_MINU]   = inst_minu;
    assign dec_alu_info_bus[`DECINFO_ALU_MAXU]   = inst_maxu;
    assign dec_alu_info_bus[`DECINFO_ALU_SEXT_H] = inst_sext_h;
    assign dec_alu_info_bus[`DECINFO_ALU_ZEXT_H] = inst_zext_h;
    assign dec_alu_info_bus[`DECINFO_ALU_BSET]   = inst_bset | inst_bseti;
    assign dec_alu_info_bus[`DECINFO_ALU_BEXT]   = inst_bext | inst_bexti;
    assign dec_alu_info_bus[`DECINFO_ALU_BCLR]   = inst_bclr | inst_bclri;
    assign dec_alu_info_bus[`DECINFO_ALU_BINV]   = inst_binv | inst_binvi;
    generate
        if (ENABLE_ZBB) begin : gen_zbb_dec_alu_info_ext
            assign dec_alu_info_bus[`DECINFO_ALU_ORN]    = inst_orn;
            assign dec_alu_info_bus[`DECINFO_ALU_XNOR]   = inst_xnor;
            assign dec_alu_info_bus[`DECINFO_ALU_CLZ]    = inst_clz | inst_clzw;
            assign dec_alu_info_bus[`DECINFO_ALU_CTZ]    = inst_ctz | inst_ctzw;
            assign dec_alu_info_bus[`DECINFO_ALU_CPOP]   = inst_cpop | inst_cpopw;
            assign dec_alu_info_bus[`DECINFO_ALU_SEXT_B] = inst_sext_b;
            assign dec_alu_info_bus[`DECINFO_ALU_ORC_B]  = inst_orc_b;
            assign dec_alu_info_bus[`DECINFO_ALU_REV8]   = inst_rev8;
            assign dec_alu_info_bus[`DECINFO_ALU_ROL]    = inst_rol | inst_rolw;
            assign dec_alu_info_bus[`DECINFO_ALU_ROR]    = inst_ror | inst_rorw | inst_rori | inst_roriw;
        end else begin : gen_no_zbb_dec_alu_info_ext
            assign dec_alu_info_bus[`DECINFO_ALU_ORN]    = 1'b0;
            assign dec_alu_info_bus[`DECINFO_ALU_XNOR]   = 1'b0;
            assign dec_alu_info_bus[`DECINFO_ALU_CLZ]    = 1'b0;
            assign dec_alu_info_bus[`DECINFO_ALU_CTZ]    = 1'b0;
            assign dec_alu_info_bus[`DECINFO_ALU_CPOP]   = 1'b0;
            assign dec_alu_info_bus[`DECINFO_ALU_SEXT_B] = 1'b0;
            assign dec_alu_info_bus[`DECINFO_ALU_ORC_B]  = 1'b0;
            assign dec_alu_info_bus[`DECINFO_ALU_REV8]   = 1'b0;
            assign dec_alu_info_bus[`DECINFO_ALU_ROL]    = 1'b0;
            assign dec_alu_info_bus[`DECINFO_ALU_ROR]    = 1'b0;
        end
    endgenerate

    logic [`DECINFO_BJP_BUS_WIDTH-1:0] dec_bjp_info_bus;
    assign dec_bjp_info_bus[`DECINFO_GRP_BUS]    = `DECINFO_GRP_BJP;
    assign dec_bjp_info_bus[`DECINFO_BJP_JUMP]   = inst_jal | inst_jalr;
    assign dec_bjp_info_bus[`DECINFO_BJP_BEQ]    = inst_beq;
    assign dec_bjp_info_bus[`DECINFO_BJP_BNE]    = inst_bne;
    assign dec_bjp_info_bus[`DECINFO_BJP_BLT]    = inst_blt;
    assign dec_bjp_info_bus[`DECINFO_BJP_BGE]    = inst_bge;
    assign dec_bjp_info_bus[`DECINFO_BJP_BLTU]   = inst_bltu;
    assign dec_bjp_info_bus[`DECINFO_BJP_BGEU]   = inst_bgeu;
    assign dec_bjp_info_bus[`DECINFO_BJP_OP1RS1] = inst_jalr;

    logic [`DECINFO_MULDIV_BUS_WIDTH-1:0] dec_muldiv_info_bus;
    assign dec_muldiv_info_bus[`DECINFO_GRP_BUS]       = `DECINFO_GRP_MULDIV;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_MUL]    = inst_mul;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_MULH]   = inst_mulh | inst_mulw;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_MULHSU] = inst_mulhsu;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_MULHU]  = inst_mulhu;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_CLMUL]  = inst_clmul;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_CLMULH] = inst_clmulh;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_CLMULR] = inst_clmulr;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_DIV]    = inst_div;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_DIVU]   = inst_divu;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_REM]    = inst_rem;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_REMU]   = inst_remu;

    assign dec_muldiv_info_bus[`DECINFO_MULDIV_OP_MUL] = inst_type_mul;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_OP_DIV] = inst_type_div;
    assign dec_muldiv_info_bus[`DECINFO_MULDIV_WORD]   = inst_mulw | inst_divw | inst_divuw | inst_remw | inst_remuw;

    logic [`DECINFO_CSR_BUS_WIDTH-1:0] dec_csr_info_bus;
    assign dec_csr_info_bus[`DECINFO_GRP_BUS]     = `DECINFO_GRP_CSR;
    assign dec_csr_info_bus[`DECINFO_CSR_CSRRW]   = inst_csrrw | inst_csrrwi;
    assign dec_csr_info_bus[`DECINFO_CSR_CSRRS]   = inst_csrrs | inst_csrrsi;
    assign dec_csr_info_bus[`DECINFO_CSR_CSRRC]   = inst_csrrc | inst_csrrci;
    assign dec_csr_info_bus[`DECINFO_CSR_RS1IMM]  = inst_csrrwi | inst_csrrsi | inst_csrrci;
    assign dec_csr_info_bus[`DECINFO_CSR_CSRADDR] = inst[31:20];

    logic [`DECINFO_MEM_BUS_WIDTH-1:0] dec_mem_info_bus;
    assign dec_mem_info_bus[`DECINFO_GRP_BUS]      = `DECINFO_GRP_MEM;
    assign dec_mem_info_bus[`DECINFO_MEM_LB]       = inst_lb;
    assign dec_mem_info_bus[`DECINFO_MEM_LH]       = inst_lh;
    assign dec_mem_info_bus[`DECINFO_MEM_LBU]      = inst_lbu;
    assign dec_mem_info_bus[`DECINFO_MEM_LHU]      = inst_lhu;
    assign dec_mem_info_bus[`DECINFO_MEM_LWU]      = inst_lwu;
    assign dec_mem_info_bus[`DECINFO_MEM_SB]       = inst_sb;
    assign dec_mem_info_bus[`DECINFO_MEM_SH]       = inst_sh;
    // 直接使用之前定义的类型信号
    generate
        if (ENABLE_A) begin : gen_a_dec_mem_info_ext
            assign dec_mem_info_bus[`DECINFO_MEM_LW]       = inst_lw | inst_amo_w;
            assign dec_mem_info_bus[`DECINFO_MEM_LD]       = inst_ld | inst_amo_d;
            assign dec_mem_info_bus[`DECINFO_MEM_SW]       = inst_sw | (inst_amo_w & ~inst_lr);
            assign dec_mem_info_bus[`DECINFO_MEM_SD]       = inst_sd | (inst_amo_d & ~inst_lr);
            assign dec_mem_info_bus[`DECINFO_MEM_OP_LOAD]  = inst_type_load | inst_lr | inst_type_amo_rmw;
            assign dec_mem_info_bus[`DECINFO_MEM_OP_STORE] = inst_type_store | inst_sc | inst_type_amo_rmw;
            assign dec_mem_info_bus[`DECINFO_MEM_WORD64]   = inst_lwu | inst_ld | inst_sd | inst_amo_d;
            assign dec_mem_info_bus[`DECINFO_MEM_AMO]    = inst_type_atomic;
            assign dec_mem_info_bus[`DECINFO_MEM_AMO_OP] = inst_amo_op;
            if (ENABLE_RV64) begin : gen_rv64_dec_mem_info_ext
                assign dec_mem_info_bus[`DECINFO_MEM_AMO_D] = inst_amo_d;
            end else begin : gen_no_rv64_dec_mem_info_ext
                assign dec_mem_info_bus[`DECINFO_MEM_AMO_D] = 1'b0;
            end
        end else begin : gen_no_a_dec_mem_info_ext
            assign dec_mem_info_bus[`DECINFO_MEM_LW]       = inst_lw;
            assign dec_mem_info_bus[`DECINFO_MEM_LD]       = inst_ld;
            assign dec_mem_info_bus[`DECINFO_MEM_SW]       = inst_sw;
            assign dec_mem_info_bus[`DECINFO_MEM_SD]       = inst_sd;
            assign dec_mem_info_bus[`DECINFO_MEM_OP_LOAD]  = inst_type_load;
            assign dec_mem_info_bus[`DECINFO_MEM_OP_STORE] = inst_type_store;
            assign dec_mem_info_bus[`DECINFO_MEM_WORD64]   = inst_lwu | inst_ld | inst_sd;
            assign dec_mem_info_bus[`DECINFO_MEM_AMO]      = 1'b0;
            assign dec_mem_info_bus[`DECINFO_MEM_AMO_OP]   = `AMO_OP_NONE;
            assign dec_mem_info_bus[`DECINFO_MEM_AMO_D]    = 1'b0;
        end
    endgenerate

    logic [`DECINFO_SYS_BUS_WIDTH-1:0] dec_sys_info_bus;
    assign dec_sys_info_bus[`DECINFO_GRP_BUS]    = `DECINFO_GRP_SYS;
    assign dec_sys_info_bus[`DECINFO_SYS_ECALL]  = inst_ecall;
    assign dec_sys_info_bus[`DECINFO_SYS_EBREAK] = inst_ebreak;
    assign dec_sys_info_bus[`DECINFO_SYS_NOP]    = inst_nop | inst_wfi;  // WFI作为NOP处理
    assign dec_sys_info_bus[`DECINFO_SYS_MRET]   = inst_mret;
    assign dec_sys_info_bus[`DECINFO_SYS_DRET]   = inst_dret;
    assign dec_sys_info_bus[`DECINFO_SYS_FENCE]  = inst_fence | inst_fence_i;

    // 操作码逻辑优化
    logic op_alu;
    assign op_alu = inst_lui | inst_auipc | inst_type_op_imm | inst_type_op |
                  inst_type_op_imm_32 | inst_type_op_32 | inst_type_op_imm_zba | inst_type_op_zba |
                  inst_type_op_imm_zbb | inst_type_op_zbb | inst_type_op_zbs |
                  inst_type_op_imm_zbs;
    logic op_bjp;
    assign op_bjp = inst_jal | inst_jalr | inst_type_branch;
    logic op_muldiv;
    assign op_muldiv = inst_type_muldiv;
    logic op_csr;
    assign op_csr = inst_type_csr && !unsupported_csr;
    logic op_sys;
    assign op_sys = inst_ebreak | inst_ecall | inst_nop | inst_wfi | inst_mret | inst_fence | inst_fence_i | inst_dret;
    logic op_mem;
    assign op_mem = inst_type_load | inst_type_store | inst_type_atomic;
    logic valid_inst;
    assign valid_inst = op_alu | op_bjp | op_muldiv | op_csr | op_sys | op_mem;

    logic [`DECINFO_WIDTH-1:0] dec_alu_info_ext;
    assign dec_alu_info_ext = dec_alu_info_bus;
    logic [`DECINFO_WIDTH-1:0] dec_bjp_info_ext;
    assign dec_bjp_info_ext = {{(`DECINFO_WIDTH-`DECINFO_BJP_BUS_WIDTH){1'b0}}, dec_bjp_info_bus};
    logic [`DECINFO_WIDTH-1:0] dec_muldiv_info_ext;
    assign dec_muldiv_info_ext = {{(`DECINFO_WIDTH-`DECINFO_MULDIV_BUS_WIDTH){1'b0}}, dec_muldiv_info_bus};
    logic [`DECINFO_WIDTH-1:0] dec_csr_info_ext;
    assign dec_csr_info_ext = {{(`DECINFO_WIDTH-`DECINFO_CSR_BUS_WIDTH){1'b0}}, dec_csr_info_bus};
    logic [`DECINFO_WIDTH-1:0] dec_mem_info_ext;
    assign dec_mem_info_ext = {{(`DECINFO_WIDTH-`DECINFO_MEM_BUS_WIDTH){1'b0}}, dec_mem_info_bus};
    logic [`DECINFO_WIDTH-1:0] dec_sys_info_ext;
    assign dec_sys_info_ext = {{(`DECINFO_WIDTH-`DECINFO_SYS_BUS_WIDTH){1'b0}}, dec_sys_info_bus};

    // 下列 ALU 操作位都由完整的合法 ALU 译码条件直接产生，因此每一位本身已经包含 op_alu 条件
    // 这些操作位绕过共享分组选择器，宽类别位继续使用原有有效条件
    // 这样可从保留栈到 ID 寄存器的数据路径中移除公共 op_alu 归约
    // 该处理不改变非法 funct 编码的译码结果
    function automatic [`DECINFO_WIDTH-1:0]
        make_alu_self_qualified_mask;
        logic [`DECINFO_WIDTH-1:0] mask;
        begin
            mask = {`DECINFO_WIDTH{1'b0}};
            mask[`DECINFO_ALU_LUI] = 1'b1;
            mask[`DECINFO_ALU_AUIPC] = 1'b1;
            mask[`DECINFO_ALU_ADD] = 1'b1;
            mask[`DECINFO_ALU_SLL] = 1'b1;
            mask[`DECINFO_ALU_SLT] = 1'b1;
            mask[`DECINFO_ALU_SLTU] = 1'b1;
            mask[`DECINFO_ALU_XOR] = 1'b1;
            mask[`DECINFO_ALU_SRL] = 1'b1;
            mask[`DECINFO_ALU_SRA] = 1'b1;
            mask[`DECINFO_ALU_MIN] = 1'b1;
            mask[`DECINFO_ALU_MAX] = 1'b1;
            mask[`DECINFO_ALU_MINU] = 1'b1;
            mask[`DECINFO_ALU_MAXU] = 1'b1;
            make_alu_self_qualified_mask = mask;
        end
    endfunction

    localparam logic [`DECINFO_WIDTH-1:0] ALU_SELF_QUALIFIED_MASK =
        make_alu_self_qualified_mask();
    logic [`DECINFO_WIDTH-1:0] qualified_dec_alu_info;
    assign qualified_dec_alu_info = dec_alu_info_ext &
        ({`DECINFO_WIDTH{op_alu}} | ALU_SELF_QUALIFIED_MASK);

    // 每个 SYS 操作位同样由形成 op_sys 的完整译码条件直接产生，只有共享分组字段需要汇总选择器
    // 直接放行精确操作位，可以使 DRET 等无关译码结果不进入 NOP 和 EBREAK 的组合逻辑
    function automatic [`DECINFO_WIDTH-1:0]
        make_sys_self_qualified_mask;
        logic [`DECINFO_WIDTH-1:0] mask;
        begin
            mask = {`DECINFO_WIDTH{1'b0}};
            mask[`DECINFO_SYS_ECALL] = 1'b1;
            mask[`DECINFO_SYS_EBREAK] = 1'b1;
            mask[`DECINFO_SYS_NOP] = 1'b1;
            mask[`DECINFO_SYS_MRET] = 1'b1;
            mask[`DECINFO_SYS_FENCE] = 1'b1;
            mask[`DECINFO_SYS_DRET] = 1'b1;
            make_sys_self_qualified_mask = mask;
        end
    endfunction

    localparam logic [`DECINFO_WIDTH-1:0] SYS_SELF_QUALIFIED_MASK =
        make_sys_self_qualified_mask();
    logic [`DECINFO_WIDTH-1:0] qualified_dec_sys_info;
    assign qualified_dec_sys_info = dec_sys_info_ext &
        ({`DECINFO_WIDTH{op_sys}} | SYS_SELF_QUALIFIED_MASK);

    assign dec_info_bus_o = qualified_dec_alu_info |
                            ({`DECINFO_WIDTH{op_bjp}} & dec_bjp_info_ext) |
                            ({`DECINFO_WIDTH{op_muldiv}} & dec_muldiv_info_ext) |
                            ({`DECINFO_WIDTH{op_csr}} & dec_csr_info_ext) |
                            ({`DECINFO_WIDTH{op_mem}} & dec_mem_info_ext) |
                            qualified_dec_sys_info;


    // 是否需要访问rs1寄存器 - 优化为使用指令类型判断
    logic access_rs1;
    assign access_rs1 = (~inst_lui) & (~inst_auipc) & (~inst_jal) & 
                      (~inst_ecall) & (~inst_ebreak) & (~inst_csr_i_type) & 
                      (~inst_nop) & (~inst_wfi) & (~inst_fence) & (~inst_fence_i) & (~inst_mret);

    // rs1_re_o 表示当前指令是否实际读取 rs1
    // reg1_raddr_o 始终保留原始指令中的寄存器编号
    // 操作数未使用时，ID 寄存器不需要额外的五位清零选择器
    assign reg1_raddr_o = rs1;
    assign rs1_re_o     = access_rs1 && (rs1 != 0);

    // 是否需要访问rs2寄存器
    logic access_rs2;
    assign access_rs2 = inst_type_op | inst_type_op_32 | inst_type_op_zba | inst_type_op_zbb |
                      inst_type_op_zbs |
                      inst_type_muldiv | inst_type_store | inst_type_branch |
                      inst_sc | inst_type_amo_rmw;

    assign reg2_raddr_o = rs2;
    assign rs2_re_o     = access_rs2 && (rs2 != 0);

    // 是否需要访问rd寄存器，优化逻辑：
    // 1. 只有真正需要写回的指令才会置位access_rd
    // 2. 当rd=x0时不进行写回操作（RISC-V架构规定）
    logic rd_not_zero;
    assign rd_not_zero = (rd != 5'h0);
    logic access_rd;
    assign access_rd = (inst_lui | inst_auipc | inst_jal | inst_jalr | 
                     inst_type_load | inst_type_op_imm | inst_type_op_imm_32 | inst_type_op |
                     inst_type_op_32 | inst_type_op_imm_zba | inst_type_op_zba |
                     inst_type_op_imm_zbb | inst_type_op_zbb | inst_type_op_zbs |
                     inst_type_op_imm_zbs |
                     inst_type_muldiv | inst_type_atomic |
                     op_csr) & rd_not_zero;

    assign reg_waddr_o = rd;
    assign reg_we_o    = access_rd;

    assign csr_we_o    = op_csr;

    // 非法指令标志直接由所有合法指令分组的公共归约结果取反得到，移除冗余未用特例连线
    assign illegal_inst_o = !valid_inst;

    // ex_info_bus_o类型编码
    assign ex_info_bus_o =
        op_alu        ? `EX_INFO_ALU   :
        inst_type_mul ? `EX_INFO_MUL   :
        inst_type_div ? `EX_INFO_DIV   :
        op_csr        ? `EX_INFO_CSR   :
        op_bjp        ? `EX_INFO_BJP   :
        (inst_type_load | inst_type_atomic) ? `EX_INFO_LOAD :
        `EX_INFO_OTHER; // 默认设置为其他类型

endmodule
