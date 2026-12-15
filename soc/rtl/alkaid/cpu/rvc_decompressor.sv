`include "defines.svh"

/*
 * RVC 指令展开器
 *
 * 取指级将 16 位压缩指令在此转换成内部统一使用的 32 位 RV 指令编码展开器
 * 只包含组合逻辑，因此不能保存上一条指令的状态；所有保留编码均输出 INST_NONE，
 * 交由后续非法指令处理
 *
 * 使用局部编码函数可以把立即数的位拼接集中在本模块，减少译码级重复的拼接逻辑
 * 设计目标是维持很短的组合延迟，同时避免为少量 RV64 指令复制完整译码器
 */
module rvc_decompressor #(
    parameter bit ENABLE_RV64 = 1'b0
) (
    input  wire  [15:0] inst_i, // 16 位 RVC 压缩指令输入
    output logic [31:0] inst_o  // 解压后的 32 位标准指令输出
);
    // 提取 RVC 压缩指令公共字段与压缩寄存器索引（x8..x15）
    logic [1:0] op;
    logic [2:0] funct3;
    logic [4:0] rd;
    logic [4:0] rs1;
    logic [4:0] rs2;
    logic [4:0] rd_p;
    logic [4:0] rs1_p;
    logic [4:0] rs2_p;

    assign op     = inst_i[1:0];
    assign funct3 = inst_i[15:13];
    assign rd     = inst_i[11:7];
    assign rs1    = inst_i[11:7];
    assign rs2    = inst_i[6:2];
    assign rd_p   = {2'b01, inst_i[4:2]};
    assign rs1_p  = {2'b01, inst_i[9:7]};
    assign rs2_p  = {2'b01, inst_i[4:2]};

    // 以下函数仅负责生成标准 32 位格式，不判断指令的具体功能
    function automatic [31:0] enc_i;
        input [11:0] imm;
        input [4:0]  rs1_f;
        input [2:0]  funct3_f;
        input [4:0]  rd_f;
        input [6:0]  opcode_f;
        begin
            enc_i = {imm, rs1_f, funct3_f, rd_f, opcode_f};
        end
    endfunction

    function automatic [31:0] enc_r;
        input [6:0]  funct7_f;
        input [4:0]  rs2_f;
        input [4:0]  rs1_f;
        input [2:0]  funct3_f;
        input [4:0]  rd_f;
        input [6:0]  opcode_f;
        begin
            enc_r = {funct7_f, rs2_f, rs1_f, funct3_f, rd_f, opcode_f};
        end
    endfunction

    function automatic [31:0] enc_s;
        input [11:0] imm;
        input [4:0]  rs2_f;
        input [4:0]  rs1_f;
        input [2:0]  funct3_f;
        begin
            enc_s = {imm[11:5], rs2_f, rs1_f, funct3_f, imm[4:0], 7'b0100011};
        end
    endfunction

    function automatic [31:0] enc_b;
        input [12:0] imm;
        input [4:0]  rs2_f;
        input [4:0]  rs1_f;
        input [2:0]  funct3_f;
        begin
            enc_b = {imm[12], imm[10:5], rs2_f, rs1_f, funct3_f,
                     imm[4:1], imm[11], 7'b1100011};
        end
    endfunction

    function automatic [31:0] enc_u;
        input [19:0] imm;
        input [4:0]  rd_f;
        input [6:0]  opcode_f;
        begin
            enc_u = {imm, rd_f, opcode_f};
        end
    endfunction

    function automatic [31:0] enc_j;
        input [20:0] imm;
        input [4:0]  rd_f;
        begin
            enc_j = {imm[20], imm[10:1], imm[11], imm[19:12], rd_f, 7'b1101111};
        end
    endfunction

    // 压缩指令的立即数字段分散在不同位段，先分别拼好以减少 case 分支复杂度
    logic [11:0] imm_addi;
    assign imm_addi = {{6{inst_i[12]}}, inst_i[12], inst_i[6:2]};
    logic [11:0] imm_addi4spn;
    assign imm_addi4spn =
        {2'b00, inst_i[10:7], inst_i[12:11], inst_i[5], inst_i[6], 2'b00};
    logic [11:0] imm_addi16sp;
    assign imm_addi16sp =
        {{3{inst_i[12]}}, inst_i[4:3], inst_i[5], inst_i[2], inst_i[6], 4'b0000};
    logic [19:0] imm_lui;
    assign imm_lui =
        {{14{inst_i[12]}}, inst_i[12], inst_i[6:2]};
    logic [11:0] imm_lw;
    assign imm_lw =
        {5'b00000, inst_i[5], inst_i[12:10], inst_i[6], 2'b00};
    logic [11:0] imm_ld;
    assign imm_ld =
        {4'b0000, inst_i[6:5], inst_i[12:10], 3'b000};
    logic [11:0] imm_lwsp;
    assign imm_lwsp =
        {4'b0000, inst_i[3:2], inst_i[12], inst_i[6:4], 2'b00};
    logic [11:0] imm_ldsp;
    assign imm_ldsp =
        {3'b000, inst_i[4:2], inst_i[12], inst_i[6:5], 3'b000};
    logic [11:0] imm_swsp;
    assign imm_swsp =
        {4'b0000, inst_i[8:7], inst_i[12:9], 2'b00};
    logic [11:0] imm_sdsp;
    assign imm_sdsp =
        {3'b000, inst_i[9:7], inst_i[12:10], 3'b000};
    logic [20:0] imm_j;
    assign imm_j =
        {{9{inst_i[12]}}, inst_i[12], inst_i[8], inst_i[10:9], inst_i[6],
         inst_i[7], inst_i[2], inst_i[11], inst_i[5:3], 1'b0};
    logic [12:0] imm_b;
    assign imm_b =
        {{4{inst_i[12]}}, inst_i[12], inst_i[6:5], inst_i[2],
         inst_i[11:10], inst_i[4:3], 1'b0};
    logic [11:0] shamt;
    assign shamt =
        {6'b000000, inst_i[12], inst_i[6:2]};

    // 三个 op 大类分别覆盖紧凑寄存器访存、算术与转移、栈指针访存
    // 默认输出 INST_NONE，保证未实现和保留编码不会被误执行
    always_comb begin
        inst_o = `INST_NONE;
        unique case (op)
            2'b00: begin
                unique case (funct3)
                    3'b000: begin
                        // C.ADDI4SPN 的零立即数是保留编码
                        if (imm_addi4spn != 12'b0) begin
                            inst_o = enc_i(imm_addi4spn, 5'd2, 3'b000, rd_p, 7'b0010011);
                        end
                    end
                    3'b010: inst_o = enc_i(imm_lw, rs1_p, 3'b010, rd_p, 7'b0000011);
                    3'b011: begin
                        // C.LD/C.SD 仅在 RV64 配置可见
                        if (ENABLE_RV64) begin
                            inst_o = enc_i(imm_ld, rs1_p, 3'b011, rd_p, 7'b0000011);
                        end
                    end
                    3'b110: inst_o = enc_s(imm_lw, rs2_p, rs1_p, 3'b010);
                    3'b111: begin
                        if (ENABLE_RV64) begin
                            inst_o = enc_s(imm_ld, rs2_p, rs1_p, 3'b011);
                        end
                    end
                    default: inst_o = `INST_NONE;
                endcase
            end
            2'b01: begin
                unique case (funct3)
                    3'b000: inst_o = enc_i(imm_addi, rs1, 3'b000, rd, 7'b0010011);
                    3'b001: begin
                        if (ENABLE_RV64) begin
                            inst_o = enc_i(imm_addi, rs1, 3'b000, rd, 7'b0011011);
                        end else begin
                            inst_o = enc_j(imm_j, 5'd1);
                        end
                    end
                    3'b010: inst_o = enc_i(imm_addi, 5'd0, 3'b000, rd, 7'b0010011);
                    3'b011: begin
                        // C.ADDI16SP 与 C.LUI 共用该编码，需要按 rd 区分
                        if (rd == 5'd2) begin
                            inst_o = enc_i(imm_addi16sp, 5'd2, 3'b000, 5'd2, 7'b0010011);
                        end else if (rd != 5'd0) begin
                            inst_o = enc_u(imm_lui, rd, 7'b0110111);
                        end
                    end
                    3'b100: begin
                        // 算术子类使用 funct2 和高位共同选择移位、逻辑和算术操作
                        unique case (inst_i[11:10])
                            2'b00: inst_o = enc_i({6'b000000, inst_i[12], inst_i[6:2]},
                                                  rs1_p, 3'b101, rs1_p, 7'b0010011);
                            2'b01: inst_o = enc_i({6'b010000, inst_i[12], inst_i[6:2]},
                                                  rs1_p, 3'b101, rs1_p, 7'b0010011);
                            2'b10: inst_o = enc_i(imm_addi, rs1_p, 3'b111, rs1_p, 7'b0010011);
                            default: begin
                                // 高位为 1 时是紧凑寄存器算术子集
                                unique case ({inst_i[12], inst_i[6:5]})
                                    3'b000: inst_o = enc_r(7'b0100000, rs2_p, rs1_p, 3'b000, rs1_p, 7'b0110011);
                                    3'b001: inst_o = enc_r(7'b0000000, rs2_p, rs1_p, 3'b100, rs1_p, 7'b0110011);
                                    3'b010: inst_o = enc_r(7'b0000000, rs2_p, rs1_p, 3'b110, rs1_p, 7'b0110011);
                                    3'b011: inst_o = enc_r(7'b0000000, rs2_p, rs1_p, 3'b111, rs1_p, 7'b0110011);
                                    3'b100: begin
                                        if (ENABLE_RV64) begin
                                            inst_o = enc_r(7'b0100000, rs2_p, rs1_p, 3'b000, rs1_p, 7'b0111011);
                                        end
                                    end
                                    3'b101: begin
                                        if (ENABLE_RV64) begin
                                            inst_o = enc_r(7'b0000000, rs2_p, rs1_p, 3'b000, rs1_p, 7'b0111011);
                                        end
                                    end
                                    default: inst_o = `INST_NONE;
                                endcase
                            end
                        endcase
                    end
                    3'b101: inst_o = enc_j(imm_j, 5'd0);
                    3'b110: inst_o = enc_b(imm_b, 5'd0, rs1_p, 3'b000);
                    3'b111: inst_o = enc_b(imm_b, 5'd0, rs1_p, 3'b001);
                    default: inst_o = `INST_NONE;
                endcase
            end
            2'b10: begin
                unique case (funct3)
                    3'b000: inst_o = enc_i(shamt, rs1, 3'b001, rd, 7'b0010011);
                    3'b010: begin
                        if (rd != 5'd0) begin
                            inst_o = enc_i(imm_lwsp, 5'd2, 3'b010, rd, 7'b0000011);
                        end
                    end
                    3'b011: begin
                        if (ENABLE_RV64 && (rd != 5'd0)) begin
                            inst_o = enc_i(imm_ldsp, 5'd2, 3'b011, rd, 7'b0000011);
                        end
                    end
                    3'b100: begin
                        // 此子类覆盖 JR、MV、EBREAK、JALR 和 ADD；条件按 ISA
                        // 编码顺序排列，保证同一输入只命中一种结果
                        if (!inst_i[12] && (rs2 == 5'd0) && (rs1 != 5'd0)) begin
                            inst_o = enc_i(12'b0, rs1, 3'b000, 5'd0, 7'b1100111);
                        end else if (!inst_i[12] && (rs2 != 5'd0)) begin
                            inst_o = enc_r(7'b0000000, rs2, 5'd0, 3'b000, rd, 7'b0110011);
                        end else if (inst_i[12] && (rd == 5'd0) && (rs2 == 5'd0)) begin
                            inst_o = `INST_EBREAK;
                        end else if (inst_i[12] && (rs2 == 5'd0) && (rs1 != 5'd0)) begin
                            inst_o = enc_i(12'b0, rs1, 3'b000, 5'd1, 7'b1100111);
                        end else if (inst_i[12] && (rs2 != 5'd0)) begin
                            inst_o = enc_r(7'b0000000, rs2, rd, 3'b000, rd, 7'b0110011);
                        end
                    end
                    3'b110: inst_o = enc_s(imm_swsp, rs2, 5'd2, 3'b010);
                    3'b111: begin
                        // C.SDSP 仅在 RV64 下生成双字存储
                        if (ENABLE_RV64) begin
                            inst_o = enc_s(imm_sdsp, rs2, 5'd2, 3'b011);
                        end
                    end
                    default: inst_o = `INST_NONE;
                endcase
            end
            default: inst_o = `INST_NONE;
        endcase
    end
endmodule
