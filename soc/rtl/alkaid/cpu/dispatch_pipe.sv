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
// 模块名称：dispatch_pipe
// 功能说明：Dispatch-to-EX 流水线寄存器级
//   1. PIPELINE_STAGES == 3 时采用组合直通模式以缩短一级延迟；
//   2. PIPELINE_STAGES == 4/5 时采用扁平化寄存器组寄存译码控制字、操作数与旁路
//      控制信息，并在 stall 期间冻结载荷寄存器以减少无效翻转；
//   3. 移除与 inst_q[31:20] 重复的 csr_addr_q，并按 ENABLE_C / ENABLE_A /
//      ENABLE_RV64 / ENABLE_BPU_ENHANCED / ENABLE_LSU_HOT_CACHE 严格隔离可选
//      特性寄存器与加法器，去除冗余数据通路零门控。
// ============================================================================
module dispatch_pipe #(
    parameter int PIPELINE_STAGES           = 5,     // 流水线级数（3/4/5）
    parameter bit ENABLE_RV64               = 1'b0,  // RV64 扩展使能
    parameter bit ENABLE_C                  = 1'b0,  // C 压缩指令扩展使能
    parameter bit ENABLE_A                  = 1'b0,  // A 原子扩展使能
    parameter bit ENABLE_BPU_ENHANCED       = 1'b0,  // 增强分支预测使能
    parameter bit ENABLE_LSU_HOT_CACHE      = 1'b0,  // LSU 热缓存使能
    parameter int LSU_HOT_CACHE_EPOCH_WIDTH = 1      // 热缓存纪元位宽
) (
    input  wire                                   clk,
    input  wire                                   rst_n,
    input  wire [`CU_BUS_WIDTH-1:0]               stall_flag_i,

    // 指令有效与基本信息输入
    input  wire                                   inst_valid_i,
    input  wire [`INST_DATA_WIDTH-1:0]            inst_i,
    input  wire                                   inst_len_2_i,
    input  wire [`INST_ADDR_WIDTH-1:0]            inst_addr_i,
    input  wire [`COMMIT_ID_WIDTH-1:0]            commit_id_i,
    input  wire                                   stage3_issue_ticket_valid_i,

    // 寄存器堆、CSR 与预测元数据输入
    input  wire                                   reg_we_i,
    input  wire [`REG_ADDR_WIDTH-1:0]             reg_waddr_i,
    input  wire                                   csr_we_i,
    input  wire [`REG_DATA_WIDTH-1:0]             rs1_rdata_i,
    input  wire [`REG_DATA_WIDTH-1:0]             rs2_rdata_i,
    input  wire                                   pred_taken_i,
    input  wire                                   is_pred_branch_i,
    input  wire                                   is_pred_jalr_i,
    input  wire [`INST_ADDR_WIDTH-1:0]            pred_target_i,
    input  wire                                   illegal_inst_i,

    // ALU 输入端口
    input  wire                                   req_alu_i,
    input  wire [`REG_DATA_WIDTH-1:0]             alu_op1_i,
    input  wire [`REG_DATA_WIDTH-1:0]             alu_op2_i,
    input  wire [`ALU_OP_WIDTH-1:0]               alu_op_info_i,
    input  wire                                   alu_result_sel_lsb_i,
    input  wire [`BYPASS_SRC_WIDTH-1:0]           bypass_src_op1_i,
    input  wire [`BYPASS_SRC_WIDTH-1:0]           bypass_src_op2_i,
    input  wire                                   bypass_bank_op1_i,
    input  wire                                   bypass_bank_op2_i,
    input  wire                                   alu_result_bank_i,

    // BJP 输入端口
    input  wire                                   req_bjp_i,
    input  wire                                   bjp_op_jal_i,
    input  wire                                   bjp_op_beq_i,
    input  wire                                   bjp_op_bne_i,
    input  wire                                   bjp_op_blt_i,
    input  wire                                   bjp_op_bltu_i,
    input  wire                                   bjp_op_bge_i,
    input  wire                                   bjp_op_bgeu_i,
    input  wire                                   bjp_op_jalr_i,
    input  wire [`INST_ADDR_WIDTH-1:0]            bjp_adder_result_i,

    // MUL 输入端口
    input  wire                                   req_mul_i,
    input  wire                                   mul_op_mul_i,
    input  wire                                   mul_op_mulh_i,
    input  wire                                   mul_op_mulhsu_i,
    input  wire                                   mul_op_mulhu_i,
    input  wire                                   mul_op_clmul_i,
    input  wire                                   mul_op_clmulh_i,
    input  wire                                   mul_op_clmulr_i,

    // DIV 输入端口
    input  wire                                   req_div_i,
    input  wire                                   div_op_div_i,
    input  wire                                   div_op_divu_i,
    input  wire                                   div_op_rem_i,
    input  wire                                   div_op_remu_i,
    input  wire                                   div_op_word_i,

    // CSR 输入端口
    input  wire                                   req_csr_i,
    input  wire [`CSR_READ_SEL_WIDTH-1:0]         csr_read_sel_i,
    input  wire                                   csr_csrrw_i,
    input  wire                                   csr_csrrs_i,
    input  wire                                   csr_csrrc_i,

    // MEM 输入端口
    input  wire                                   req_mem_i,
    input  wire                                   mem_op_lb_i,
    input  wire                                   mem_op_lh_i,
    input  wire                                   mem_op_lw_i,
    input  wire                                   mem_op_lbu_i,
    input  wire                                   mem_op_lhu_i,
    input  wire                                   mem_op_lwu_i,
    input  wire                                   mem_op_ld_i,
    input  wire                                   mem_op_load_i,
    input  wire                                   mem_op_store_i,
    input  wire                                   mem_op_sb_i,
    input  wire                                   mem_op_sh_i,
    input  wire                                   mem_op_sw_i,
    input  wire                                   mem_op_sd_i,
    input  wire                                   mem_op_amo_i,
    input  wire [`AMO_OP_WIDTH-1:0]               mem_amo_op_i,
    input  wire                                   mem_op_amo_d_i,
    input  wire [`BUS_ADDR_WIDTH-1:0]             mem_addr_i,
    input  wire [(`BUS_DATA_WIDTH/8)-1:0]         mem_wmask_i,
    input  wire                                   mem_misaligned_load_i,
    input  wire                                   mem_misaligned_store_i,
    input  wire                                   lsu_hot_cache_hit_i,
    input  wire                                   lsu_hot_cache_way_i,
    input  wire                                   lsu_hot_cache_raw_hit_i,
    input  wire                                   lsu_hot_cache_raw_way_i,
    input  wire [LSU_HOT_CACHE_EPOCH_WIDTH-1:0]   lsu_hot_cache_epoch_i,
    input  wire                                   lsu_hot_cache_meta_update_i,

    // SYS 输入端口
    input  wire                                   sys_op_nop_i,
    input  wire                                   sys_op_mret_i,
    input  wire                                   sys_op_ecall_i,
    input  wire                                   sys_op_ebreak_i,
    input  wire                                   sys_op_fence_i,
    input  wire                                   sys_op_dret_i,

    // 指令信息输出端口
    output wire [`INST_ADDR_WIDTH-1:0]            inst_addr_o,
    output wire [`COMMIT_ID_WIDTH-1:0]            commit_id_o,
    output wire                                   stage3_issue_ticket_valid_o,
    output wire                                   inst_valid_o,
    output wire [`INST_DATA_WIDTH-1:0]            inst_o,
    output wire                                   inst_len_2_o,

    // 寄存器与预测输出端口
    output wire                                   reg_we_o,
    output wire [`REG_ADDR_WIDTH-1:0]             reg_waddr_o,
    output wire                                   csr_we_o,
    output wire [`REG_DATA_WIDTH-1:0]             rs1_rdata_o,
    output wire                                   pred_taken_o,

    // ALU 输出端口
    output wire                                   req_alu_o,
    output wire [`REG_DATA_WIDTH-1:0]             alu_op1_o,
    output wire [`REG_DATA_WIDTH-1:0]             alu_op2_o,
    output wire [`ALU_OP_WIDTH-1:0]               alu_op_info_o,
    output wire [`ALU_RESULT_SEL_WIDTH-1:0]       alu_result_sel_o,
    output wire [`BYPASS_SRC_WIDTH-1:0]           bypass_src_op1_o,
    output wire [`BYPASS_SRC_WIDTH-1:0]           bypass_src_op2_o,
    output wire                                   bypass_bank_op1_o,
    output wire                                   bypass_bank_op2_o,
    output wire                                   alu_result_bank_o,

    // BJP 输出端口
    output wire                                   req_bjp_o,
    output wire                                   bjp_op_jal_o,
    output wire                                   bjp_op_beq_o,
    output wire                                   bjp_op_bne_o,
    output wire                                   bjp_op_blt_o,
    output wire                                   bjp_op_bltu_o,
    output wire                                   bjp_op_bge_o,
    output wire                                   bjp_op_bgeu_o,
    output wire                                   bjp_op_jalr_o,
    output wire [`INST_ADDR_WIDTH-1:0]            bjp_adder_result_o,
    output wire [`INST_ADDR_WIDTH-1:0]            bpu_cond_recovery_pc_o,

    // MUL 输出端口
    output wire                                   req_mul_o,
    output wire [`REG_DATA_WIDTH-1:0]             mul_op1_o,
    output wire [`REG_DATA_WIDTH-1:0]             mul_op2_o,
    output wire                                   mul_op_mul_o,
    output wire                                   mul_op_mulh_o,
    output wire                                   mul_op_mulhsu_o,
    output wire                                   mul_op_mulhu_o,
    output wire                                   mul_op_clmul_o,
    output wire                                   mul_op_clmulh_o,
    output wire                                   mul_op_clmulr_o,

    // DIV 输出端口
    output wire                                   req_div_o,
    output wire [`REG_DATA_WIDTH-1:0]             div_op1_o,
    output wire [`REG_DATA_WIDTH-1:0]             div_op2_o,
    output wire                                   div_op_div_o,
    output wire                                   div_op_divu_o,
    output wire                                   div_op_rem_o,
    output wire                                   div_op_remu_o,
    output wire                                   div_op_word_o,

    // CSR 输出端口
    output wire                                   req_csr_o,
    output wire [`BUS_ADDR_WIDTH-1:0]             csr_addr_o,
    output wire [`CSR_READ_SEL_WIDTH-1:0]         csr_read_sel_o,
    output wire [`REG_DATA_WIDTH-1:0]             csr_op1_o,
    output wire                                   csr_csrrw_o,
    output wire                                   csr_csrrs_o,
    output wire                                   csr_csrrc_o,

    // MEM 输出端口
    output wire                                   req_mem_o,
    output wire                                   mem_op_lb_o,
    output wire                                   mem_op_lh_o,
    output wire                                   mem_op_lw_o,
    output wire                                   mem_op_lbu_o,
    output wire                                   mem_op_lhu_o,
    output wire                                   mem_op_lwu_o,
    output wire                                   mem_op_ld_o,
    output wire                                   mem_op_load_o,
    output wire                                   mem_op_store_o,
    output wire                                   mem_op_sb_o,
    output wire                                   mem_op_sh_o,
    output wire                                   mem_op_sw_o,
    output wire                                   mem_op_sd_o,
    output wire                                   mem_op_amo_o,
    output wire [`AMO_OP_WIDTH-1:0]               mem_amo_op_o,
    output wire                                   mem_op_amo_d_o,
    output wire [`BUS_ADDR_WIDTH-1:0]             mem_addr_o,
    output wire [`REG_DATA_WIDTH-1:0]             mem_wdata_o,
    output wire [(`BUS_DATA_WIDTH/8)-1:0]         mem_wmask_o,
    output wire                                   mem_misaligned_load_o,
    output wire                                   mem_misaligned_store_o,
    output wire                                   lsu_hot_cache_hit_o,
    output wire                                   lsu_hot_cache_way_o,
    output wire [LSU_HOT_CACHE_EPOCH_WIDTH-1:0]   lsu_hot_cache_epoch_o,

    // SYS 与预测输出端口
    output wire                                   sys_op_nop_o,
    output wire                                   sys_op_mret_o,
    output wire                                   sys_op_ecall_o,
    output wire                                   sys_op_ebreak_o,
    output wire                                   sys_op_fence_o,
    output wire                                   sys_op_dret_o,
    output wire                                   is_pred_branch_o,
    output wire                                   is_pred_jalr_o,
    output wire [`INST_ADDR_WIDTH-1:0]            pred_target_o,
    output wire                                   illegal_inst_o
);

    // ------------------------------------------------------------------------
    // 公共辅助函数：ALU 结果选择器编码
    // ------------------------------------------------------------------------
    function automatic logic [`ALU_RESULT_SEL_WIDTH-1:0] encode_alu_result_sel(
        input logic [`ALU_OP_WIDTH-1:0] op_info
    );
        begin
            encode_alu_result_sel =
                ({`ALU_RESULT_SEL_WIDTH{
                    op_info[`ALU_OP_ADD]    |
                    op_info[`ALU_OP_SUB]    |
                    op_info[`ALU_OP_AUIPC]  |
                    op_info[`ALU_OP_JUMP]   |
                    op_info[`ALU_OP_SH1ADD] |
                    op_info[`ALU_OP_SH2ADD] |
                    op_info[`ALU_OP_SH3ADD]}} & `ALU_RESULT_ADDER) |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_SLL]}}    & `ALU_RESULT_SLL)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_SLT]}}    & `ALU_RESULT_SLT)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_SLTU]}}   & `ALU_RESULT_SLTU)   |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_XOR]}}    & `ALU_RESULT_XOR)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_SRL]}}    & `ALU_RESULT_SRL)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_SRA]}}    & `ALU_RESULT_SRA)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_OR]}}     & `ALU_RESULT_OR)     |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_AND]}}    & `ALU_RESULT_AND)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_LUI]}}    & `ALU_RESULT_LUI)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_ANDN]}}   & `ALU_RESULT_ANDN)   |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_MIN]}}    & `ALU_RESULT_MIN)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_MAX]}}    & `ALU_RESULT_MAX)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_MINU]}}   & `ALU_RESULT_MINU)   |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_MAXU]}}   & `ALU_RESULT_MAXU)   |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_SEXT_H]}} & `ALU_RESULT_SEXT_H) |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_ZEXT_H]}} & `ALU_RESULT_ZEXT_H) |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_BSET]}}   & `ALU_RESULT_BSET)   |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_BEXT]}}   & `ALU_RESULT_BEXT)   |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_BCLR]}}   & `ALU_RESULT_BCLR)   |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_BINV]}}   & `ALU_RESULT_BINV)   |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_ORN]}}    & `ALU_RESULT_ORN)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_XNOR]}}   & `ALU_RESULT_XNOR)   |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_CLZ]}}    & `ALU_RESULT_CLZ)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_CTZ]}}    & `ALU_RESULT_CTZ)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_CPOP]}}   & `ALU_RESULT_CPOP)   |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_SEXT_B]}} & `ALU_RESULT_SEXT_B) |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_ORC_B]}}  & `ALU_RESULT_ORC_B)  |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_REV8]}}   & `ALU_RESULT_REV8)   |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_ROL]}}    & `ALU_RESULT_ROL)    |
                ({`ALU_RESULT_SEL_WIDTH{op_info[`ALU_OP_ROR]}}    & `ALU_RESULT_ROR);
        end
    endfunction

    // ------------------------------------------------------------------------
    // 按流水线级数隔离：P3 组合直通 vs P4/P5 寄存打拍
    // ------------------------------------------------------------------------
    generate
        if (PIPELINE_STAGES == 3) begin : gen_three_stage_bypass
            logic action_valid;
            assign action_valid = inst_valid_i;

            // 吸收 P3 未使用的控制端口，避免 lint 警告
            logic unused_p3_inputs;
            assign unused_p3_inputs = clk ^ rst_n ^ (^stall_flag_i) ^ csr_we_i ^
                                      alu_result_sel_lsb_i;

            if (ENABLE_BPU_ENHANCED) begin : gen_direct_bpu_recovery
                assign bpu_cond_recovery_pc_o = pred_taken_i ?
                    (inst_addr_i + (ENABLE_C && inst_len_2_i ?
                        `INST_ADDR_WIDTH'd2 : `INST_ADDR_WIDTH'd4)) :
                    bjp_adder_result_i;
            end else begin : gen_no_direct_bpu_recovery
                assign bpu_cond_recovery_pc_o  = {`INST_ADDR_WIDTH{1'b0}};
            end

            assign inst_addr_o                 = inst_addr_i;
            assign commit_id_o                 = commit_id_i;
            assign stage3_issue_ticket_valid_o = action_valid && stage3_issue_ticket_valid_i;
            assign inst_valid_o                = action_valid;
            assign inst_o                      = inst_i;
            assign inst_len_2_o                = ENABLE_C ? inst_len_2_i : 1'b0;
            assign reg_we_o                    = action_valid && reg_we_i;
            assign reg_waddr_o                 = reg_waddr_i;
            assign csr_we_o                    = action_valid && req_csr_i;
            assign rs1_rdata_o                 = rs1_rdata_i;
            assign pred_taken_o                = ENABLE_BPU_ENHANCED ? (action_valid && pred_taken_i) : 1'b0;

            assign req_alu_o                   = action_valid && req_alu_i;
            assign alu_op1_o                   = alu_op1_i;
            assign alu_op2_o                   = alu_op2_i;
            assign alu_op_info_o               = alu_op_info_i;
            assign alu_result_sel_o            = encode_alu_result_sel(alu_op_info_i);
            assign bypass_src_op1_o            = bypass_src_op1_i;
            assign bypass_src_op2_o            = bypass_src_op2_i;
            assign bypass_bank_op1_o           = bypass_bank_op1_i;
            assign bypass_bank_op2_o           = bypass_bank_op2_i;
            assign alu_result_bank_o           = alu_result_bank_i;

            assign req_bjp_o                   = action_valid && req_bjp_i;
            assign bjp_op_jal_o                = bjp_op_jal_i;
            assign bjp_op_beq_o                = bjp_op_beq_i;
            assign bjp_op_bne_o                = bjp_op_bne_i;
            assign bjp_op_blt_o                = bjp_op_blt_i;
            assign bjp_op_bltu_o               = bjp_op_bltu_i;
            assign bjp_op_bge_o                = bjp_op_bge_i;
            assign bjp_op_bgeu_o               = bjp_op_bgeu_i;
            assign bjp_op_jalr_o               = bjp_op_jalr_i;
            assign bjp_adder_result_o          = bjp_adder_result_i;

            assign req_mul_o                   = action_valid && req_mul_i;
            assign mul_op1_o                   = rs1_rdata_i;
            assign mul_op2_o                   = rs2_rdata_i;
            assign mul_op_mul_o                = mul_op_mul_i;
            assign mul_op_mulh_o               = mul_op_mulh_i;
            assign mul_op_mulhsu_o             = mul_op_mulhsu_i;
            assign mul_op_mulhu_o              = mul_op_mulhu_i;
            assign mul_op_clmul_o              = mul_op_clmul_i;
            assign mul_op_clmulh_o             = mul_op_clmulh_i;
            assign mul_op_clmulr_o             = mul_op_clmulr_i;

            assign req_div_o                   = action_valid && req_div_i;
            assign div_op1_o                   = rs1_rdata_i;
            assign div_op2_o                   = rs2_rdata_i;
            assign div_op_div_o                = div_op_div_i;
            assign div_op_divu_o               = div_op_divu_i;
            assign div_op_rem_o                = div_op_rem_i;
            assign div_op_remu_o               = div_op_remu_i;
            assign div_op_word_o               = ENABLE_RV64 && div_op_word_i;

            assign req_csr_o                   = action_valid && req_csr_i;
            assign csr_addr_o                  = {{(`BUS_ADDR_WIDTH - `CSR_ADDR_WIDTH){1'b0}}, inst_i[31:20]};
            assign csr_read_sel_o              = csr_read_sel_i;
            assign csr_op1_o                   = inst_i[14] ?
                                                 {{(`REG_DATA_WIDTH - 5){1'b0}}, inst_i[19:15]} :
                                                 rs1_rdata_i;
            assign csr_csrrw_o                 = csr_csrrw_i;
            assign csr_csrrs_o                 = csr_csrrs_i;
            assign csr_csrrc_o                 = csr_csrrc_i;

            assign req_mem_o                   = action_valid && req_mem_i;
            assign mem_op_lb_o                 = mem_op_lb_i;
            assign mem_op_lh_o                 = mem_op_lh_i;
            assign mem_op_lw_o                 = mem_op_lw_i;
            assign mem_op_lbu_o                = mem_op_lbu_i;
            assign mem_op_lhu_o                = mem_op_lhu_i;
            assign mem_op_lwu_o                = ENABLE_RV64 && mem_op_lwu_i;
            assign mem_op_ld_o                 = ENABLE_RV64 && mem_op_ld_i;
            assign mem_op_load_o               = mem_op_load_i;
            assign mem_op_store_o              = mem_op_store_i;
            assign mem_op_sb_o                 = mem_op_sb_i;
            assign mem_op_sh_o                 = mem_op_sh_i;
            assign mem_op_sw_o                 = mem_op_sw_i;
            assign mem_op_sd_o                 = ENABLE_RV64 && mem_op_sd_i;
            assign mem_op_amo_o                = ENABLE_A && mem_op_amo_i;
            assign mem_amo_op_o                = ENABLE_A ? mem_amo_op_i : `AMO_OP_NONE;
            assign mem_op_amo_d_o              = ENABLE_A && ENABLE_RV64 && mem_op_amo_d_i;
            assign mem_addr_o                  = mem_addr_i;
            assign mem_wdata_o                 = rs2_rdata_i;
            assign mem_wmask_o                 = mem_wmask_i;
            assign mem_misaligned_load_o       = action_valid && mem_misaligned_load_i;
            assign mem_misaligned_store_o      = action_valid && mem_misaligned_store_i;
            assign lsu_hot_cache_hit_o         = ENABLE_LSU_HOT_CACHE && action_valid && req_mem_i &&
                                                 !lsu_hot_cache_meta_update_i &&
                                                 (lsu_hot_cache_hit_i || lsu_hot_cache_raw_hit_i);
            assign lsu_hot_cache_way_o         = ENABLE_LSU_HOT_CACHE && action_valid && req_mem_i &&
                                                 !lsu_hot_cache_meta_update_i &&
                                                 (lsu_hot_cache_way_i || lsu_hot_cache_raw_way_i);
            assign lsu_hot_cache_epoch_o       = ENABLE_LSU_HOT_CACHE ?
                                                 lsu_hot_cache_epoch_i :
                                                 {LSU_HOT_CACHE_EPOCH_WIDTH{1'b0}};

            assign {sys_op_nop_o, sys_op_mret_o, sys_op_ecall_o,
                    sys_op_ebreak_o, sys_op_fence_o, sys_op_dret_o} =
                {sys_op_nop_i, sys_op_mret_i, sys_op_ecall_i,
                 sys_op_ebreak_i, sys_op_fence_i, sys_op_dret_i} & {6{action_valid}};
            assign is_pred_branch_o            = action_valid && is_pred_branch_i;
            assign is_pred_jalr_o              = action_valid && is_pred_jalr_i;
            assign pred_target_o               = pred_target_i;
            assign illegal_inst_o              = action_valid && illegal_inst_i;

        end else begin : gen_registered_profiles
            // P4/P5 寄存流水级控制：flush 清除有效位，stall 冻结载荷寄存器
            logic flush_en;
            logic stall_en;
            logic reg_update_en;
            assign flush_en      = stall_flag_i[`CU_STALL_ID] || stall_flag_i[`CU_FLUSH];
            assign stall_en      = stall_flag_i[`CU_STALL_DISPATCH];
            assign reg_update_en = !stall_en;

            logic unused_reg_pipe_inputs;
            assign unused_reg_pipe_inputs = csr_we_i ^ stall_flag_i[`CU_STALL_IF];

            // 扁平化主载荷寄存器组：移除与 inst_q[31:20] 重复的 csr_addr_q，
            // 并按 ENABLE_RV64 / ENABLE_C / ENABLE_A / ENABLE_BPU_ENHANCED /
            // ENABLE_LSU_HOT_CACHE 隔离可选特性寄存器
            localparam int BYPASS_CTRL_WIDTH = (`BYPASS_SRC_WIDTH * 2) + 3;

            logic [`INST_ADDR_WIDTH-1:0]      inst_addr_q;
            logic [`COMMIT_ID_WIDTH-1:0]      commit_id_q;
            logic                             arch_result_ticket_valid_q;
            logic                             reg_we_q;
            logic [`REG_ADDR_WIDTH-1:0]       reg_waddr_q;
            logic [`REG_DATA_WIDTH-1:0]       rs1_rdata_q;
            logic [`REG_DATA_WIDTH-1:0]       rs2_rdata_q;
            logic [`REG_DATA_WIDTH-1:0]       alu_op1_q;
            logic [`REG_DATA_WIDTH-1:0]       alu_op2_q;
            logic [`INST_ADDR_WIDTH-1:0]      bjp_adder_result_q;
            logic [`BUS_ADDR_WIDTH-1:0]       mem_addr_q;
            logic [(`BUS_DATA_WIDTH/8)-1:0]   mem_wmask_q;
            logic                             mem_misaligned_load_q;
            logic                             mem_misaligned_store_q;
            logic                             is_pred_branch_q;
            logic                             is_pred_jalr_q;
            logic [`INST_ADDR_WIDTH-1:0]      pred_target_q;
            logic [`INST_DATA_WIDTH-1:0]      inst_q;
            logic [`ALU_OP_WIDTH-1:0]         alu_op_info_q;
            logic [`ALU_RESULT_SEL_WIDTH-1:0] alu_result_sel_q;
            logic [7:0]                       bjp_ctrl_q;
            logic [6:0]                       mul_ctrl_q;
            logic [3:0]                       div_ctrl_base_q;
            logic [2:0]                       csr_ctrl_q;
            logic [9:0]                       mem_ctrl_base_q;
            logic [BYPASS_CTRL_WIDTH-1:0]     bypass_ctrl_q;

            // 独立复位的有效位与执行单元请求标志寄存器
            logic       inst_valid_q;
            logic       illegal_inst_q;
            logic       req_alu_q;
            logic       req_bjp_q;
            logic       req_mul_q;
            logic       req_div_q;
            logic       req_csr_q;
            logic       req_mem_q;
            logic [5:0] sys_ctrl_q;

            logic [`ALU_RESULT_SEL_WIDTH-1:0] alu_result_sel_enc;
            logic [`ALU_RESULT_SEL_WIDTH-1:0] alu_result_sel_d;
            assign alu_result_sel_enc = encode_alu_result_sel(alu_op_info_i);
            assign alu_result_sel_d   = (PIPELINE_STAGES == 5) ?
                {alu_result_sel_enc[`ALU_RESULT_SEL_WIDTH-1:1], alu_result_sel_lsb_i} :
                alu_result_sel_enc;

            // 仅在启用 RV64 时寄存 64 位专用访存与除法控制位
            if (ENABLE_RV64) begin : gen_rv64_ctrl
                logic       div_op_word_q;
                logic [2:0] mem_ctrl_rv64_q;

                always_ff @(posedge clk) begin
                    if (reg_update_en) begin
                        div_op_word_q   <= div_op_word_i;
                        mem_ctrl_rv64_q <= {mem_op_lwu_i, mem_op_ld_i, mem_op_sd_i};
                    end
                end

                assign div_op_word_o = div_op_word_q;
                assign {mem_op_lwu_o, mem_op_ld_o, mem_op_sd_o} = mem_ctrl_rv64_q;
            end else begin : gen_no_rv64_ctrl
                assign div_op_word_o = 1'b0;
                assign mem_op_lwu_o  = 1'b0;
                assign mem_op_ld_o   = 1'b0;
                assign mem_op_sd_o   = 1'b0;
            end

            // C 扩展压缩指令长度标志寄存器（仅 ENABLE_C=1 生成）
            if (ENABLE_C) begin : gen_c_inst_len
                logic inst_len_2_q;
                always_ff @(posedge clk) begin
                    if (reg_update_en) begin
                        inst_len_2_q <= inst_len_2_i;
                    end
                end
                assign inst_len_2_o = inst_len_2_q;
            end else begin : gen_no_c_inst_len
                assign inst_len_2_o = 1'b0;
            end

            // A 扩展原子控制寄存器（仅 ENABLE_A=1 生成）
            if (ENABLE_A) begin : gen_a_amo_ctrl
                logic [`AMO_OP_WIDTH+1:0] amo_ctrl_q;
                logic [`AMO_OP_WIDTH+1:0] amo_ctrl_d;

                if (ENABLE_RV64) begin : gen_rv64_amo_ctrl
                    assign amo_ctrl_d = {mem_op_amo_i, mem_amo_op_i, mem_op_amo_d_i};
                end else begin : gen_rv32_amo_ctrl
                    assign amo_ctrl_d = {mem_op_amo_i, mem_amo_op_i, 1'b0};
                end

                always_ff @(posedge clk) begin
                    if (reg_update_en) begin
                        amo_ctrl_q <= amo_ctrl_d;
                    end
                end

                assign mem_op_amo_o = amo_ctrl_q[`AMO_OP_WIDTH+1];
                assign mem_amo_op_o = amo_ctrl_q[`AMO_OP_WIDTH:1];
                if (ENABLE_RV64) begin : gen_rv64_amo_out
                    assign mem_op_amo_d_o = amo_ctrl_q[0];
                end else begin : gen_rv32_amo_out
                    assign mem_op_amo_d_o = 1'b0;
                end
            end else begin : gen_no_a_amo_ctrl
                assign mem_op_amo_o   = 1'b0;
                assign mem_amo_op_o   = `AMO_OP_NONE;
                assign mem_op_amo_d_o = 1'b0;
            end

            // 增强 BPU 条件分支恢复 PC 及预测方向寄存（仅 ENABLE_BPU_ENHANCED=1 生成）
            if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_meta_out
                logic                        pred_taken_q;
                logic [`INST_ADDR_WIDTH-1:0] bpu_cond_recovery_pc_q;
                logic [`INST_ADDR_WIDTH-1:0] bpu_cond_recovery_pc_d;

                assign bpu_cond_recovery_pc_d = pred_taken_i ?
                    (inst_addr_i + (ENABLE_C && inst_len_2_i ?
                        `INST_ADDR_WIDTH'd2 : `INST_ADDR_WIDTH'd4)) :
                    bjp_adder_result_i;

                always_ff @(posedge clk) begin
                    if (reg_update_en) begin
                        pred_taken_q           <= pred_taken_i;
                        bpu_cond_recovery_pc_q <= bpu_cond_recovery_pc_d;
                    end
                end

                assign pred_taken_o           = inst_valid_q && pred_taken_q;
                assign bpu_cond_recovery_pc_o = bpu_cond_recovery_pc_q;
            end else begin : gen_no_enhanced_meta_out
                assign pred_taken_o           = 1'b0;
                assign bpu_cond_recovery_pc_o = {`INST_ADDR_WIDTH{1'b0}};
            end

            // LSU 热缓存 / 提前 DTCM 读命中寄存器
            localparam bit USE_EARLY_DTCM_READ =
                ENABLE_LSU_HOT_CACHE && !ENABLE_RV64 && (PIPELINE_STAGES == 5) && (`DTCM_REGISTER_RDATA == 0);
            if (USE_EARLY_DTCM_READ) begin : gen_early_dtcm_pipe
                logic lsu_hot_cache_action_valid_q;
                logic lsu_hot_cache_hit_q;

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        lsu_hot_cache_action_valid_q <= 1'b0;
                    end else if (reg_update_en) begin
                        lsu_hot_cache_action_valid_q <= flush_en ? 1'b0 : inst_valid_i;
                    end
                end

                // EX 阻塞保持同一指令时清除提前读标志，回退至常规 DTCM 读以防读数据过期；
                // 直接与门折叠 reg_update_en 以压平至末级 LUT
                always_ff @(posedge clk) begin
                    lsu_hot_cache_hit_q <= reg_update_en && lsu_hot_cache_hit_i;
                end

                assign lsu_hot_cache_hit_o   = lsu_hot_cache_action_valid_q && lsu_hot_cache_hit_q;
                assign lsu_hot_cache_way_o   = 1'b0;
                assign lsu_hot_cache_epoch_o = {LSU_HOT_CACHE_EPOCH_WIDTH{1'b0}};
            end else if (ENABLE_LSU_HOT_CACHE) begin : gen_hot_cache_pipe
                logic                                 lsu_hot_cache_action_valid_q;
                logic                                 lsu_hot_cache_hit_q;
                logic                                 lsu_hot_cache_way_q;
                logic                                 lsu_hot_cache_raw_hit_q;
                logic                                 lsu_hot_cache_raw_way_q;
                logic [LSU_HOT_CACHE_EPOCH_WIDTH-1:0] lsu_hot_cache_epoch_q;

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        lsu_hot_cache_action_valid_q <= 1'b0;
                    end else if (reg_update_en) begin
                        lsu_hot_cache_action_valid_q <= flush_en ? 1'b0 : inst_valid_i;
                    end
                end

                always_ff @(posedge clk) begin
                    if (reg_update_en) begin
                        lsu_hot_cache_hit_q     <= lsu_hot_cache_hit_i;
                        lsu_hot_cache_way_q     <= lsu_hot_cache_way_i;
                        lsu_hot_cache_raw_hit_q <= lsu_hot_cache_raw_hit_i;
                        lsu_hot_cache_raw_way_q <= lsu_hot_cache_raw_way_i;
                        lsu_hot_cache_epoch_q   <= lsu_hot_cache_epoch_i;
                    end else if (lsu_hot_cache_meta_update_i) begin
                        lsu_hot_cache_hit_q     <= 1'b0;
                        lsu_hot_cache_way_q     <= 1'b0;
                        lsu_hot_cache_raw_hit_q <= 1'b0;
                        lsu_hot_cache_raw_way_q <= 1'b0;
                    end
                end

                assign lsu_hot_cache_hit_o =
                    lsu_hot_cache_action_valid_q &&
                    !lsu_hot_cache_meta_update_i &&
                    (lsu_hot_cache_hit_q || lsu_hot_cache_raw_hit_q);
                assign lsu_hot_cache_way_o =
                    lsu_hot_cache_action_valid_q &&
                    !lsu_hot_cache_meta_update_i &&
                    (lsu_hot_cache_way_q || lsu_hot_cache_raw_way_q);
                assign lsu_hot_cache_epoch_o = lsu_hot_cache_epoch_q;
            end else begin : gen_no_hot_cache_pipe
                assign lsu_hot_cache_hit_o   = 1'b0;
                assign lsu_hot_cache_way_o   = 1'b0;
                assign lsu_hot_cache_epoch_o = {LSU_HOT_CACHE_EPOCH_WIDTH{1'b0}};
            end

            // 主载荷寄存器打拍（无需复位，stall 时保持，去除冗余数据通路零门控）
            always_ff @(posedge clk) begin
                if (reg_update_en) begin
                    inst_addr_q                <= inst_addr_i;
                    commit_id_q                <= commit_id_i;
                    arch_result_ticket_valid_q <= stage3_issue_ticket_valid_i;
                    reg_we_q                   <= reg_we_i;
                    reg_waddr_q                <= reg_waddr_i;
                    rs1_rdata_q                <= rs1_rdata_i;
                    rs2_rdata_q                <= rs2_rdata_i;
                    alu_op1_q                  <= alu_op1_i;
                    alu_op2_q                  <= alu_op2_i;
                    bjp_adder_result_q         <= bjp_adder_result_i;
                    mem_addr_q                 <= mem_addr_i;
                    mem_wmask_q                <= mem_wmask_i;
                    mem_misaligned_load_q      <= req_mem_i && mem_misaligned_load_i;
                    mem_misaligned_store_q     <= req_mem_i && mem_misaligned_store_i;
                    is_pred_branch_q           <= is_pred_branch_i;
                    is_pred_jalr_q             <= is_pred_jalr_i;
                    pred_target_q              <= pred_target_i;
                    inst_q                     <= inst_i;
                    alu_op_info_q              <= alu_op_info_i;
                    alu_result_sel_q           <= alu_result_sel_d;
                    bjp_ctrl_q                 <= {bjp_op_jal_i, bjp_op_beq_i, bjp_op_bne_i,
                                                   bjp_op_blt_i, bjp_op_bltu_i, bjp_op_bge_i,
                                                   bjp_op_bgeu_i, bjp_op_jalr_i};
                    mul_ctrl_q                 <= {mul_op_mul_i, mul_op_mulh_i,
                                                   mul_op_mulhsu_i, mul_op_mulhu_i,
                                                   mul_op_clmul_i, mul_op_clmulh_i,
                                                   mul_op_clmulr_i};
                    div_ctrl_base_q            <= {div_op_div_i, div_op_divu_i,
                                                   div_op_rem_i, div_op_remu_i};
                    csr_ctrl_q                 <= {csr_csrrw_i, csr_csrrs_i, csr_csrrc_i};
                    mem_ctrl_base_q            <= {mem_op_lb_i, mem_op_lh_i, mem_op_lw_i,
                                                   mem_op_lbu_i, mem_op_lhu_i,
                                                   mem_op_load_i, mem_op_store_i,
                                                   mem_op_sb_i, mem_op_sh_i, mem_op_sw_i};
                    bypass_ctrl_q              <= {alu_result_bank_i, bypass_bank_op2_i,
                                                   bypass_bank_op1_i, bypass_src_op2_i,
                                                   bypass_src_op1_i};
                end
            end

            // 有效位与请求标志打拍（异步复位清零）
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    inst_valid_q   <= 1'b0;
                    illegal_inst_q <= 1'b0;
                    req_alu_q      <= 1'b0;
                    req_bjp_q      <= 1'b0;
                    req_mul_q      <= 1'b0;
                    req_div_q      <= 1'b0;
                    req_csr_q      <= 1'b0;
                    req_mem_q      <= 1'b0;
                    sys_ctrl_q     <= 6'b0;
                end else if (reg_update_en) begin
                    inst_valid_q   <= flush_en ? 1'b0 : inst_valid_i;
                    illegal_inst_q <= illegal_inst_i;
                    req_alu_q      <= req_alu_i;
                    req_bjp_q      <= req_bjp_i;
                    req_mul_q      <= req_mul_i;
                    req_div_q      <= req_div_i;
                    req_csr_q      <= req_csr_i;
                    req_mem_q      <= req_mem_i;
                    sys_ctrl_q     <= {sys_op_nop_i, sys_op_mret_i, sys_op_ecall_i,
                                       sys_op_ebreak_i, sys_op_fence_i, sys_op_dret_i};
                end
            end

            // 寄存输出映射（所有动作类信号统一由 inst_valid_q 门控）
            assign inst_addr_o                 = inst_addr_q;
            assign commit_id_o                 = commit_id_q;
            assign stage3_issue_ticket_valid_o = inst_valid_q && arch_result_ticket_valid_q;
            assign inst_valid_o                = inst_valid_q;
            assign inst_o                      = inst_q;
            assign reg_we_o                    = inst_valid_q && reg_we_q;
            assign reg_waddr_o                 = reg_waddr_q;
            assign csr_we_o                    = inst_valid_q && req_csr_q;
            assign rs1_rdata_o                 = rs1_rdata_q;

            assign req_alu_o                   = inst_valid_q && req_alu_q;
            assign alu_op1_o                   = alu_op1_q;
            assign alu_op2_o                   = alu_op2_q;
            assign alu_op_info_o               = alu_op_info_q;
            assign alu_result_sel_o            = alu_result_sel_q;
            assign bypass_src_op1_o            = bypass_ctrl_q[`BYPASS_SRC_WIDTH-1:0];
            assign bypass_src_op2_o            = bypass_ctrl_q[(`BYPASS_SRC_WIDTH*2)-1:`BYPASS_SRC_WIDTH];
            assign bypass_bank_op1_o           = bypass_ctrl_q[`BYPASS_SRC_WIDTH*2];
            assign bypass_bank_op2_o           = bypass_ctrl_q[`BYPASS_SRC_WIDTH*2+1];
            assign alu_result_bank_o           = bypass_ctrl_q[BYPASS_CTRL_WIDTH-1];

            assign req_bjp_o                   = inst_valid_q && req_bjp_q;
            assign {bjp_op_jal_o, bjp_op_beq_o, bjp_op_bne_o,
                    bjp_op_blt_o, bjp_op_bltu_o, bjp_op_bge_o,
                    bjp_op_bgeu_o, bjp_op_jalr_o} = bjp_ctrl_q;
            assign bjp_adder_result_o          = bjp_adder_result_q;

            assign req_mul_o                   = inst_valid_q && req_mul_q;
            assign mul_op1_o                   = rs1_rdata_q;
            assign mul_op2_o                   = rs2_rdata_q;
            assign {mul_op_mul_o, mul_op_mulh_o, mul_op_mulhsu_o,
                    mul_op_mulhu_o, mul_op_clmul_o, mul_op_clmulh_o,
                    mul_op_clmulr_o}           = mul_ctrl_q;

            assign req_div_o                   = inst_valid_q && req_div_q;
            assign div_op1_o                   = rs1_rdata_q;
            assign div_op2_o                   = rs2_rdata_q;
            assign {div_op_div_o, div_op_divu_o, div_op_rem_o,
                    div_op_remu_o}             = div_ctrl_base_q;

            assign req_csr_o                   = inst_valid_q && req_csr_q;
            assign csr_addr_o                  = {{(`BUS_ADDR_WIDTH - `CSR_ADDR_WIDTH){1'b0}}, inst_q[31:20]};
            // CSR 读预译码寄存器（仅 ENABLE_CSR_READ_PREDECODE=1 生成，输入已在 dispatch 提前预译码）
            if (`ENABLE_CSR_READ_PREDECODE) begin : gen_csr_read_sel_pipe
                logic [`CSR_READ_SEL_WIDTH-1:0] csr_read_sel_q;
                always_ff @(posedge clk) begin
                    if (reg_update_en) begin
                        csr_read_sel_q <= csr_read_sel_i;
                    end
                end
                assign csr_read_sel_o = csr_read_sel_q;
            end else begin : gen_no_csr_read_sel_pipe
                logic unused_csr_read_sel;
                assign unused_csr_read_sel = ^csr_read_sel_i;
                assign csr_read_sel_o      = `CSR_READ_NONE;
            end
            assign csr_op1_o                   = inst_q[14] ?
                                                 {{(`REG_DATA_WIDTH - 5){1'b0}}, inst_q[19:15]} :
                                                 rs1_rdata_q;
            assign {csr_csrrw_o, csr_csrrs_o, csr_csrrc_o} = csr_ctrl_q;

            assign req_mem_o                   = inst_valid_q && req_mem_q;
            assign {mem_op_lb_o, mem_op_lh_o, mem_op_lw_o, mem_op_lbu_o,
                    mem_op_lhu_o, mem_op_load_o, mem_op_store_o,
                    mem_op_sb_o, mem_op_sh_o, mem_op_sw_o} = mem_ctrl_base_q;
            assign mem_addr_o                  = mem_addr_q;
            assign mem_wdata_o                 = rs2_rdata_q;
            assign mem_wmask_o                 = mem_wmask_q;
            assign mem_misaligned_load_o       = mem_misaligned_load_q;
            assign mem_misaligned_store_o      = mem_misaligned_store_q;

            assign {sys_op_nop_o, sys_op_mret_o, sys_op_ecall_o,
                    sys_op_ebreak_o, sys_op_fence_o, sys_op_dret_o} =
                sys_ctrl_q & {6{inst_valid_q}};
            assign is_pred_branch_o            = is_pred_branch_q;
            assign is_pred_jalr_o              = is_pred_jalr_q;
            assign pred_target_o               = pred_target_q;
            assign illegal_inst_o              = inst_valid_q && illegal_inst_q;
        end
    endgenerate

endmodule
