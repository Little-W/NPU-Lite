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
// 模块名称：dispatch_logic
// 功能说明：发射级组合译码分发与地址生成单元
//   1. 将 dec_info_bus_i 按指令类别拆分为 ALU、BJP、MUL、DIV、CSR、MEM、SYS 控制位；
//   2. 按参数隔离 RV64/Zba/Zbb/Zbs/A 等可选扩展控制位，基础配置下常量置零以裁剪面积；
//   3. 支持共享加法器、拆分加法器与增强 BPU 预计算三种地址生成模式。
// ============================================================================
module dispatch_logic #(
    parameter bit ENABLE_RV64            = 1'b0,  // RV64 扩展使能
    parameter bit ENABLE_ZBA             = 1'b0,  // Zba 地址生成扩展使能
    parameter bit ENABLE_ZBB             = 1'b0,  // Zbb 基础位操作扩展使能
    parameter bit ENABLE_ZBS             = 1'b0,  // Zbs 单比特操作扩展使能
    parameter bit ENABLE_A               = 1'b0,  // A 原子扩展使能
    parameter bit ENABLE_MISALIGNED_DATA = 1'b0,  // 非对齐访存硬件支持使能
    parameter bit ENABLE_BPU_ENHANCED    = 1'b0,  // 增强分支预测（外部预计算地址）使能
    parameter bit USE_PRECOMP_MEM_ADDR   = 1'b0,  // 外部预计算访存地址使能
    parameter bit USE_SPLIT_ADDR_ADDERS  = 1'b0   // 访存/分支地址加法器拆分使能
) (
    input  logic [`DECINFO_WIDTH-1:0]      dec_info_bus_i,          // 译码信息总线
    input  logic                           op_alu_i,                // ALU 类别使能
    input  logic                           op_bjp_i,                // 分支/跳转类别使能
    input  logic                           op_muldiv_i,             // 乘除类别使能
    input  logic                           op_csr_i,                // CSR 类别使能
    input  logic                           op_mem_i,                // 访存类别使能
    input  logic                           op_sys_i,                // 系统指令类别使能
    input  logic [`REG_DATA_WIDTH-1:0]     dec_imm_i,               // 译码立即数
    input  logic [`INST_ADDR_WIDTH-1:0]    dec_pc_i,                // 当前指令 PC
    input  logic [`INST_ADDR_WIDTH-1:0]    bjp_addr_precomputed_i,  // 预计算分支目标地址（增强 BPU）
    input  logic [`REG_DATA_WIDTH-1:0]     rs1_rdata_i,             // rs1 读数据（保留端口）
    input  logic [`BUS_ADDR_WIDTH-1:0]     mem_rs1_rdata_i,         // 访存基址 rs1 数据
    input  logic [`BUS_ADDR_WIDTH-1:0]     mem_addr_precomputed_i,  // 预计算访存地址（增强 BPU）

    // ALU 请求及运算编码输出
    output logic                           req_alu_o,
    output logic [`ALU_OP_WIDTH-1:0]       alu_op_info_o,

    // 分支与跳转执行单元请求输出
    output logic                           req_bjp_o,
    output logic                           bjp_op_jal_o,
    output logic                           bjp_op_beq_o,
    output logic                           bjp_op_bne_o,
    output logic                           bjp_op_blt_o,
    output logic                           bjp_op_bltu_o,
    output logic                           bjp_op_bge_o,
    output logic                           bjp_op_bgeu_o,
    output logic                           bjp_op_jalr_o,
    output logic [`INST_ADDR_WIDTH-1:0]    bjp_adder_result_o,

    // 乘法及无进位乘法请求输出
    output logic                           mul_op_mul_o,
    output logic                           mul_op_mulh_o,
    output logic                           mul_op_mulhsu_o,
    output logic                           mul_op_mulhu_o,
    output logic                           mul_op_clmul_o,
    output logic                           mul_op_clmulh_o,
    output logic                           mul_op_clmulr_o,
    output logic                           req_mul_o,

    // 除法与余数请求输出
    output logic                           div_op_div_o,
    output logic                           div_op_divu_o,
    output logic                           div_op_rem_o,
    output logic                           div_op_remu_o,
    output logic                           div_op_word_o,
    output logic                           req_div_o,

    // CSR 读写请求输出
    output logic                           req_csr_o,
    output logic                           csr_csrrw_o,
    output logic                           csr_csrrs_o,
    output logic                           csr_csrrc_o,

    // 访存与原子操作请求输出
    output logic                           req_mem_o,
    output logic                           mem_op_lb_o,
    output logic                           mem_op_lh_o,
    output logic                           mem_op_lw_o,
    output logic                           mem_op_lbu_o,
    output logic                           mem_op_lhu_o,
    output logic                           mem_op_lwu_o,
    output logic                           mem_op_ld_o,
    output logic                           mem_op_load_o,
    output logic                           mem_op_store_o,
    output logic                           mem_op_sb_o,
    output logic                           mem_op_sh_o,
    output logic                           mem_op_sw_o,
    output logic                           mem_op_sd_o,
    output logic                           mem_op_amo_o,
    output logic [`AMO_OP_WIDTH-1:0]       mem_amo_op_o,
    output logic                           mem_op_amo_d_o,
    output logic [`BUS_ADDR_WIDTH-1:0]     mem_addr_o,
    output logic [(`BUS_DATA_WIDTH/8)-1:0] mem_wmask_o,
    output logic                           misaligned_load_o,
    output logic                           misaligned_store_o,

    // 特权系统操作请求输出
    output logic                           sys_op_nop_o,
    output logic                           sys_op_mret_o,
    output logic                           sys_op_ecall_o,
    output logic                           sys_op_ebreak_o,
    output logic                           sys_op_fence_o,
    output logic                           sys_op_dret_o
);

    // 吸收未直接参与地址计算的保留端口，避免 lint 警告
    logic unused_dispatch_logic_inputs;
    assign unused_dispatch_logic_inputs = (^rs1_rdata_i) ^
                                          (^bjp_addr_precomputed_i) ^
                                          (^mem_addr_precomputed_i);

    // ------------------------------------------------------------------------
    // 1. 访存与分支地址生成（三种配置按参数隔离）
    // ------------------------------------------------------------------------
    logic [`BUS_ADDR_WIDTH-1:0]  mem_addr_sum;
    logic [`INST_ADDR_WIDTH-1:0] bjp_addr_sum;

    generate
        if (ENABLE_BPU_ENHANCED || USE_PRECOMP_MEM_ADDR) begin : gen_precomputed_mem_addr
            assign mem_addr_sum = mem_addr_precomputed_i;
            assign bjp_addr_sum = bjp_addr_precomputed_i;
        end else if (USE_SPLIT_ADDR_ADDERS) begin : gen_split_addr_adders
            // P5 分离访存地址加法器：采用 4-bit 进位选择 + Kogge-Stone 并行前缀进位树，
            // 将 32/64 位访存地址加法关键路径压缩至 O(log N) 级 6-LUT，零周期开销
            localparam int CSA_BLK_W    = 4;
            localparam int CSA_NUM_BLK  = `BUS_ADDR_WIDTH / CSA_BLK_W;
            localparam int CSA_TREE_LVL = $clog2(CSA_NUM_BLK);

            logic [CSA_BLK_W-1:0] csa_sum0 [0:CSA_NUM_BLK-1];
            logic [CSA_BLK_W-1:0] csa_sum1 [0:CSA_NUM_BLK-1];
            logic                 csa_g    [0:CSA_TREE_LVL][0:CSA_NUM_BLK-1];
            logic                 csa_p    [0:CSA_TREE_LVL][0:CSA_NUM_BLK-1];

            for (genvar blk = 0; blk < CSA_NUM_BLK; blk = blk + 1) begin : g_csa_blk
                logic [CSA_BLK_W-1:0] blk_a;
                logic [CSA_BLK_W-1:0] blk_b;
                logic [CSA_BLK_W:0]   blk_res0;
                logic [CSA_BLK_W:0]   blk_res1;

                assign blk_a        = mem_rs1_rdata_i[blk*CSA_BLK_W +: CSA_BLK_W];
                assign blk_b        = dec_imm_i[blk*CSA_BLK_W +: CSA_BLK_W];
                assign blk_res0     = {1'b0, blk_a} + {1'b0, blk_b};
                assign blk_res1     = {1'b0, blk_a} + {1'b0, blk_b} + {{CSA_BLK_W{1'b0}}, 1'b1};
                assign csa_sum0[blk] = blk_res0[CSA_BLK_W-1:0];
                assign csa_sum1[blk] = blk_res1[CSA_BLK_W-1:0];
                assign csa_g[0][blk] = blk_res0[CSA_BLK_W];
                assign csa_p[0][blk] = blk_res1[CSA_BLK_W];
            end

            for (genvar lvl = 0; lvl < CSA_TREE_LVL; lvl = lvl + 1) begin : g_csa_lvl
                localparam int STRIDE = 1 << lvl;
                for (genvar blk = 0; blk < CSA_NUM_BLK; blk = blk + 1) begin : g_csa_node
                    if (blk >= STRIDE) begin : g_combine
                        assign csa_g[lvl+1][blk] = csa_g[lvl][blk] | (csa_p[lvl][blk] & csa_g[lvl][blk-STRIDE]);
                        assign csa_p[lvl+1][blk] = csa_p[lvl][blk] & csa_p[lvl][blk-STRIDE];
                    end else begin : g_pass
                        assign csa_g[lvl+1][blk] = csa_g[lvl][blk];
                        assign csa_p[lvl+1][blk] = csa_p[lvl][blk];
                    end
                end
            end

            assign mem_addr_sum[CSA_BLK_W-1:0] = csa_sum0[0];
            for (genvar blk = 1; blk < CSA_NUM_BLK; blk = blk + 1) begin : g_csa_mux
                assign mem_addr_sum[blk*CSA_BLK_W +: CSA_BLK_W] =
                    csa_g[CSA_TREE_LVL][blk-1] ? csa_sum1[blk] : csa_sum0[blk];
            end

            assign bjp_addr_sum = dec_pc_i + dec_imm_i[`INST_ADDR_WIDTH-1:0];
        end else begin : gen_shared_addr_adder
            logic [`BUS_ADDR_WIDTH-1:0] shared_addr_op1;
            logic [`BUS_ADDR_WIDTH-1:0] shared_addr_sum;
            assign shared_addr_op1 = op_mem_i ? mem_rs1_rdata_i : dec_pc_i[`BUS_ADDR_WIDTH-1:0];
            assign shared_addr_sum = shared_addr_op1 + dec_imm_i[`BUS_ADDR_WIDTH-1:0];
            assign mem_addr_sum    = shared_addr_sum;
            assign bjp_addr_sum    = shared_addr_sum[`INST_ADDR_WIDTH-1:0];
        end
    endgenerate

    // ------------------------------------------------------------------------
    // 2. 分支与跳转译码拆分
    // ------------------------------------------------------------------------
    logic [`DECINFO_WIDTH-1:0] bjp_info;
    logic                      bjp_op1_rs1;
    logic                      bjp_wb_req;
    logic                      bjp_cond_req;

    assign bjp_info     = {`DECINFO_WIDTH{op_bjp_i}} & dec_info_bus_i;
    assign bjp_op1_rs1  = bjp_info[`DECINFO_BJP_OP1RS1];
    assign bjp_wb_req   = bjp_info[`DECINFO_BJP_JUMP];
    assign bjp_cond_req = op_bjp_i && !bjp_wb_req;

    assign req_bjp_o     = op_bjp_i;
    assign bjp_op_beq_o  = bjp_info[`DECINFO_BJP_BEQ];
    assign bjp_op_bne_o  = bjp_info[`DECINFO_BJP_BNE];
    assign bjp_op_blt_o  = bjp_info[`DECINFO_BJP_BLT];
    assign bjp_op_bltu_o = bjp_info[`DECINFO_BJP_BLTU];
    assign bjp_op_bge_o  = bjp_info[`DECINFO_BJP_BGE];
    assign bjp_op_bgeu_o = bjp_info[`DECINFO_BJP_BGEU];
    assign bjp_op_jal_o  = bjp_wb_req && !bjp_op1_rs1;
    assign bjp_op_jalr_o = bjp_op1_rs1;
    // 分支目标地址直接输出加法结果，由 req_bjp_o 门控有效性（省去 32 位零门控）
    assign bjp_adder_result_o = bjp_addr_sum;

    // ------------------------------------------------------------------------
    // 3. ALU 控制编码拆分（按 RV64 / Zba / Zbb / Zbs 参数裁剪）
    // ------------------------------------------------------------------------
    logic bjp_eq_compare_alu;
    logic bjp_signed_compare_alu;
    logic bjp_unsigned_compare_alu;

    generate
        if (ENABLE_RV64) begin : gen_rv64_bjp_compare
            assign bjp_eq_compare_alu       = 1'b0;
            assign bjp_signed_compare_alu   = 1'b0;
            assign bjp_unsigned_compare_alu = 1'b0;
        end else begin : gen_rv32_bjp_compare
            // RV32 条件分支复用 ALU 减法与比较结果
            assign bjp_eq_compare_alu       = bjp_cond_req && (bjp_info[`DECINFO_BJP_BEQ]  | bjp_info[`DECINFO_BJP_BNE]);
            assign bjp_signed_compare_alu   = bjp_cond_req && (bjp_info[`DECINFO_BJP_BLT]  | bjp_info[`DECINFO_BJP_BGE]);
            assign bjp_unsigned_compare_alu = bjp_cond_req && (bjp_info[`DECINFO_BJP_BLTU] | bjp_info[`DECINFO_BJP_BGEU]);
        end
    endgenerate

    logic [`DECINFO_WIDTH-1:0] alu_info;
    assign alu_info = {`DECINFO_WIDTH{op_alu_i}} & dec_info_bus_i;

    logic [9:0] zbb_hi_ops;
    logic [3:0] zbs_ops;
    logic [6:0] zbb_lo_ops;
    logic [2:0] zba_ops;
    logic [1:0] rv64_alu_ops;

    assign zbb_hi_ops = ENABLE_ZBB ? {
        alu_info[`DECINFO_ALU_ROR],
        alu_info[`DECINFO_ALU_ROL],
        alu_info[`DECINFO_ALU_REV8],
        alu_info[`DECINFO_ALU_ORC_B],
        alu_info[`DECINFO_ALU_SEXT_B],
        alu_info[`DECINFO_ALU_CPOP],
        alu_info[`DECINFO_ALU_CTZ],
        alu_info[`DECINFO_ALU_CLZ],
        alu_info[`DECINFO_ALU_XNOR],
        alu_info[`DECINFO_ALU_ORN]
    } : 10'b0;

    assign zbs_ops = ENABLE_ZBS ? {
        alu_info[`DECINFO_ALU_BINV],
        alu_info[`DECINFO_ALU_BCLR],
        alu_info[`DECINFO_ALU_BEXT],
        alu_info[`DECINFO_ALU_BSET]
    } : 4'b0;

    assign zbb_lo_ops = ENABLE_ZBB ? {
        alu_info[`DECINFO_ALU_ZEXT_H],
        alu_info[`DECINFO_ALU_SEXT_H],
        alu_info[`DECINFO_ALU_MAXU],
        alu_info[`DECINFO_ALU_MINU],
        alu_info[`DECINFO_ALU_MAX],
        alu_info[`DECINFO_ALU_MIN],
        alu_info[`DECINFO_ALU_ANDN]
    } : 7'b0;

    assign zba_ops = ENABLE_ZBA ? {
        alu_info[`DECINFO_ALU_SH3ADD],
        alu_info[`DECINFO_ALU_SH2ADD],
        alu_info[`DECINFO_ALU_SH1ADD]
    } : 3'b0;

    assign rv64_alu_ops = ENABLE_RV64 ? {
        alu_info[`DECINFO_ALU_ZEXT32],
        alu_info[`DECINFO_ALU_WORD]
    } : 2'b0;

    assign alu_op_info_o = {
        zbb_hi_ops,
        zbs_ops,
        zbb_lo_ops,
        zba_ops,
        rv64_alu_ops,
        bjp_wb_req,
        alu_info[`DECINFO_ALU_AUIPC],
        alu_info[`DECINFO_ALU_LUI],
        alu_info[`DECINFO_ALU_AND],
        alu_info[`DECINFO_ALU_OR],
        alu_info[`DECINFO_ALU_SRA],
        alu_info[`DECINFO_ALU_SRL],
        alu_info[`DECINFO_ALU_XOR],
        (alu_info[`DECINFO_ALU_SLTU] | bjp_unsigned_compare_alu),
        (alu_info[`DECINFO_ALU_SLT]  | bjp_signed_compare_alu),
        alu_info[`DECINFO_ALU_SLL],
        (alu_info[`DECINFO_ALU_SUB]  | bjp_eq_compare_alu),
        alu_info[`DECINFO_ALU_ADD]
    };

    // 条件分支与带链接跳转同样需要 ALU 参与运算
    assign req_alu_o = op_alu_i | bjp_wb_req | bjp_cond_req;

    // ------------------------------------------------------------------------
    // 4. 乘除译码拆分
    // ------------------------------------------------------------------------
    logic [`DECINFO_WIDTH-1:0] muldiv_info;
    assign muldiv_info = {`DECINFO_WIDTH{op_muldiv_i}} & dec_info_bus_i;

    assign req_mul_o       = muldiv_info[`DECINFO_MULDIV_OP_MUL];
    assign mul_op_mul_o    = muldiv_info[`DECINFO_MULDIV_MUL];
    assign mul_op_mulh_o   = muldiv_info[`DECINFO_MULDIV_MULH];
    assign mul_op_mulhu_o  = muldiv_info[`DECINFO_MULDIV_MULHU];
    assign mul_op_mulhsu_o = muldiv_info[`DECINFO_MULDIV_MULHSU];
    assign mul_op_clmul_o  = muldiv_info[`DECINFO_MULDIV_CLMUL];
    assign mul_op_clmulh_o = muldiv_info[`DECINFO_MULDIV_CLMULH];
    assign mul_op_clmulr_o = muldiv_info[`DECINFO_MULDIV_CLMULR];

    assign req_div_o       = muldiv_info[`DECINFO_MULDIV_OP_DIV];
    assign div_op_div_o    = muldiv_info[`DECINFO_MULDIV_DIV];
    assign div_op_divu_o   = muldiv_info[`DECINFO_MULDIV_DIVU];
    assign div_op_rem_o    = muldiv_info[`DECINFO_MULDIV_REM];
    assign div_op_remu_o   = muldiv_info[`DECINFO_MULDIV_REMU];

    generate
        if (ENABLE_RV64) begin : gen_rv64_div_word
            assign div_op_word_o = muldiv_info[`DECINFO_MULDIV_WORD];
        end else begin : gen_no_rv64_div_word
            assign div_op_word_o = 1'b0;
        end
    endgenerate

    // ------------------------------------------------------------------------
    // 5. CSR 译码拆分
    // ------------------------------------------------------------------------
    logic [`DECINFO_WIDTH-1:0] csr_info;
    assign csr_info    = {`DECINFO_WIDTH{op_csr_i}} & dec_info_bus_i;
    assign req_csr_o   = op_csr_i;
    assign csr_csrrw_o = csr_info[`DECINFO_CSR_CSRRW];
    assign csr_csrrs_o = csr_info[`DECINFO_CSR_CSRRS];
    assign csr_csrrc_o = csr_info[`DECINFO_CSR_CSRRC];

    // ------------------------------------------------------------------------
    // 6. 访存与原子操作译码拆分及 AGU 例化
    // ------------------------------------------------------------------------
    logic [`DECINFO_WIDTH-1:0] mem_info;
    assign mem_info    = {`DECINFO_WIDTH{op_mem_i}} & dec_info_bus_i;
    assign req_mem_o   = op_mem_i;
    assign mem_op_sb_o = mem_info[`DECINFO_MEM_SB];
    assign mem_op_sh_o = mem_info[`DECINFO_MEM_SH];
    assign mem_op_sw_o = mem_info[`DECINFO_MEM_SW];

    generate
        if (ENABLE_RV64) begin : gen_rv64_mem_sd
            assign mem_op_sd_o = mem_info[`DECINFO_MEM_SD];
        end else begin : gen_no_rv64_mem_sd
            assign mem_op_sd_o = 1'b0;
        end
    endgenerate

    generate
        if (ENABLE_A) begin : gen_a_mem
            assign mem_op_amo_o = mem_info[`DECINFO_MEM_AMO];
            assign mem_amo_op_o = mem_info[`DECINFO_MEM_AMO_OP];
            if (ENABLE_RV64) begin : gen_rv64_amo_d
                assign mem_op_amo_d_o = mem_info[`DECINFO_MEM_AMO_D];
            end else begin : gen_no_rv64_amo_d
                assign mem_op_amo_d_o = 1'b0;
            end
        end else begin : gen_no_a_mem
            assign mem_op_amo_o   = 1'b0;
            assign mem_amo_op_o   = `AMO_OP_NONE;
            assign mem_op_amo_d_o = 1'b0;
        end
    endgenerate

    agu #(
        .ENABLE_RV64           (ENABLE_RV64),
        .ENABLE_MISALIGNED_DATA(ENABLE_MISALIGNED_DATA)
    ) u_dispatch_agu (
        .op_mem            (op_mem_i),
        .mem_info          (mem_info),
        .mem_addr_i        (mem_addr_sum),
        .mem_op_lb_o       (mem_op_lb_o),
        .mem_op_lh_o       (mem_op_lh_o),
        .mem_op_lw_o       (mem_op_lw_o),
        .mem_op_lbu_o      (mem_op_lbu_o),
        .mem_op_lhu_o      (mem_op_lhu_o),
        .mem_op_lwu_o      (mem_op_lwu_o),
        .mem_op_ld_o       (mem_op_ld_o),
        .mem_op_load_o     (mem_op_load_o),
        .mem_op_store_o    (mem_op_store_o),
        .mem_addr_o        (mem_addr_o),
        .mem_wmask_o       (mem_wmask_o),
        .misaligned_load_o (misaligned_load_o),
        .misaligned_store_o(misaligned_store_o)
    );

    // ------------------------------------------------------------------------
    // 7. 系统指令译码拆分
    // ------------------------------------------------------------------------
    logic [`DECINFO_WIDTH-1:0] sys_info;
    assign sys_info        = {`DECINFO_WIDTH{op_sys_i}} & dec_info_bus_i;
    assign sys_op_nop_o    = sys_info[`DECINFO_SYS_NOP];
    assign sys_op_mret_o   = sys_info[`DECINFO_SYS_MRET];
    assign sys_op_ecall_o  = sys_info[`DECINFO_SYS_ECALL];
    assign sys_op_ebreak_o = sys_info[`DECINFO_SYS_EBREAK];
    assign sys_op_fence_o  = sys_info[`DECINFO_SYS_FENCE];
    assign sys_op_dret_o   = sys_info[`DECINFO_SYS_DRET];

endmodule
