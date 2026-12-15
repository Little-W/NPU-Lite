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
// 模块名称：exu_bru（分支与跳转执行单元）
// 功能说明：根据分支比较结果、JALR 目标计算和前端预测字段，生成取指地址修正、
//           冲刷信号、非对齐取指异常以及传统/增强 BPU 训练更新信号。
//           优化：3:2 CSA 免进位 JALR 比较、并行 jalr_target_next_pc、
//                 折叠 bjp_next_next_pc、以及 cond_branch_taken 末级 2:1 选择。
// ============================================================================
module exu_bru #(
    parameter bit ENABLE_C            = 1'b0, // 是否启用 RVC 16 位压缩指令
    parameter bit ENABLE_BPU_LEGACY   = 1'b1, // 是否启用传统分支预测器
    parameter bit ENABLE_BPU_ENHANCED = 1'b0, // 是否启用增强分支预测器
    parameter int PIPELINE_STAGES     = 5     // 流水线级数（保留位置参数顺序）
) (
    input  wire                        rst_n,                   // 低有效复位（供仿真断言使用）

    // 译码分支/跳转控制输入
    input  wire                        req_bjp_i,               // 分支/跳转指令请求有效
    input  wire                        bjp_op_jal_i,            // JAL 指令标志
    input  wire                        bjp_op_beq_i,            // BEQ 指令标志
    input  wire                        bjp_op_bne_i,            // BNE 指令标志
    input  wire                        bjp_op_blt_i,            // BLT 指令标志
    input  wire                        bjp_op_bltu_i,           // BLTU 指令标志
    input  wire                        bjp_op_bge_i,            // BGE 指令标志
    input  wire                        bjp_op_bgeu_i,           // BGEU 指令标志
    input  wire                        bjp_op_jalr_i,           // JALR 指令标志

    // 前端分支预测信息输入
    input  wire                        pred_taken_i,            // 前端预测是否跳转
    input  wire                        is_pred_branch_i,        // 传统 BPU 条件分支预测命中
    input  wire                        is_pred_jalr_i,          // 传统 BPU JALR 预测命中
    input  wire [`INST_ADDR_WIDTH-1:0] pred_target_i,           // 前端预测目标地址

    // 地址、指令与操作数输入
    input  wire [`INST_ADDR_WIDTH-1:0] bjp_adder_result_i,      // PC + imm 预计算目标地址
    input  wire [`INST_DATA_WIDTH-1:0] inst_i,                  // 当前指令编码（供增强 BPU 识别 CALL/RET）
    input  wire                        inst_len_2_i,            // 压缩指令 2 字节长度标志
    input  wire [ `REG_DATA_WIDTH-1:0] dec_imm_i,               // 译码立即数
    input  wire [`INST_ADDR_WIDTH-1:0] bp_update_pc_i,          // 当前指令 PC
    input  wire [ `REG_DATA_WIDTH-1:0] reg1_rdata_i,            // rs1 寄存器读数据
    input  wire                        bjp_pass_op1_i,          // rs1 旁路使能
    input  wire [ `REG_DATA_WIDTH-1:0] bjp_bypass_data_op1_i,   // rs1 旁路数据
    input  wire                        cond_branch_taken_i,     // 条件分支比较结果（是否跳转）
    input  wire                        sys_op_fence_i,          // FENCE.I/FENCE 刷新指令标志
    input  wire                        int_assert_i,            // 中断/异常屏蔽信号

    // 跳转与冲刷控制输出
    output wire                        jump_flag_o,             // IFU PC 修正有效标志（屏蔽非对齐与中断）
    output wire                        flush_flag_o,            // 流水线冲刷标志（非对齐时仍取消错误路径指令）
    output wire [`INST_ADDR_WIDTH-1:0] jump_addr_o,             // 修正后的跳转目标地址
    output wire [`INST_ADDR_WIDTH-1:0] jump_sequential_addr_o,  // 目标后的顺序地址（仅接口/增强 BPU 保留）
    output wire                        ifu_generic_redirect_o,  // IFU 通用重定向请求
    output wire                        cond_taken_redirect_o,   // 固定宽度增强 BPU 条件跳转漏预测重定向
    output wire                        cond_rollback_redirect_o,// 固定宽度增强 BPU 条件不跳转回滚重定向

    // 传统 BPU 训练接口输出
    output wire                        bp_update_valid_o,       // 传统 BPU 条件分支更新有效
    output wire [`INST_ADDR_WIDTH-1:0] bp_update_pc_o,          // 传统 BPU 更新 PC
    output wire                        bp_update_taken_o,       // 传统 BPU 实际跳转方向
    output wire                        bp_update_static_taken_o,// 静态预测倾向（向后跳或高频前向分支）
    output wire                        bp_update_backward_o,    // 是否为向后分支

    // 增强 BPU 训练接口输出
    output wire                        bp_enh_update_valid_o,   // 增强 BPU 更新有效
    output wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_pc_o,      // 增强 BPU 更新 PC
    output wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_target_o,  // 增强 BPU 实际目标地址
    output wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_next_o,    // 增强 BPU 顺序下一条 PC
    output wire [  `BP_KIND_WIDTH-1:0] bp_enh_update_kind_o,    // 增强 BPU 控制流类别
    output wire                        bp_enh_update_taken_o,   // 增强 BPU 实际跳转方向

    // JALR 预测器训练接口输出
    output wire                        jalr_update_valid_o,     // JALR 目标缓存更新有效
    output wire [`INST_ADDR_WIDTH-1:0] jalr_update_pc_o,        // JALR 指令 PC
    output wire [`INST_ADDR_WIDTH-1:0] jalr_update_target_o,    // JALR 实际目标地址

    // 非对齐取指异常输出
    output wire                        misaligned_fetch_o,      // 跳转目标地址非对齐异常
    output wire                        link_misaligned_o        // JAL/JALR 链接跳转目标非对齐标志
);

    // 内部控制与地址信号
    logic                        jump_flag;
    logic                        jump_flag_t0;
    logic                        jump_flag_t1;
    logic [`INST_ADDR_WIDTH-1:0] jalr_target_addr;
    logic                        branch_cond;
    logic                        ifu_generic_redirect_raw;
    logic                        fixed_legacy_no_c;

    assign fixed_legacy_no_c = ENABLE_BPU_LEGACY && !ENABLE_BPU_ENHANCED && !ENABLE_C;

    // JALR 基址操作数旁路选择
    logic [`REG_DATA_WIDTH-1:0] bru_op1;
    assign bru_op1 = bjp_pass_op1_i ? bjp_bypass_data_op1_i : reg1_rdata_i;

    // 条件分支实际方向与传统 BPU 预测失配检测
    logic cond_branch_taken;
    logic pred_rollback;
    logic pred_jalr_miss;
    logic cond_branch_req;
    logic legacy_noncond_redirect;
    logic pred_branch_target_miss;

    assign cond_branch_taken = cond_branch_taken_i;
    assign branch_cond       = cond_branch_taken | (req_bjp_i & bjp_op_jalr_i);
    assign pred_rollback     = is_pred_branch_i & req_bjp_i & ~cond_branch_taken;
    // 3:2 CSA 免进位传播 JALR 预测目标比较：直接判断 ((bru_op1 + dec_imm_i) & ~1) != pred_target_i
    logic [`INST_ADDR_WIDTH-1:0] jalr_a;
    logic [`INST_ADDR_WIDTH-1:0] jalr_b;
    logic [`INST_ADDR_WIDTH-1:0] jalr_c_inv;
    logic [`INST_ADDR_WIDTH-1:0] jalr_csa_p;
    logic [`INST_ADDR_WIDTH-1:0] jalr_csa_g;
    logic [`INST_ADDR_WIDTH-1:0] jalr_csa_g_shifted;
    logic                        jalr_eq_mismatch;

    assign jalr_a             = bru_op1[`INST_ADDR_WIDTH-1:0];
    assign jalr_b             = dec_imm_i[`INST_ADDR_WIDTH-1:0];
    assign jalr_c_inv         = ~pred_target_i;
    assign jalr_csa_p         = jalr_a ^ jalr_b ^ jalr_c_inv;
    assign jalr_csa_g         = (jalr_a & jalr_b) | (jalr_a & jalr_c_inv) | (jalr_b & jalr_c_inv);
    assign jalr_csa_g_shifted = {jalr_csa_g[`INST_ADDR_WIDTH-2:1], (jalr_a[0] & jalr_b[0]), 1'b0};
    assign jalr_eq_mismatch   = pred_target_i[0] ||
                                (|(jalr_csa_p[`INST_ADDR_WIDTH-1:1] ^
                                   ~jalr_csa_g_shifted[`INST_ADDR_WIDTH-1:1]));

    assign pred_jalr_miss    = is_pred_jalr_i & req_bjp_i & bjp_op_jalr_i &
                               jalr_eq_mismatch;
    assign cond_branch_req   = req_bjp_i & (
        bjp_op_beq_i | bjp_op_bne_i | bjp_op_blt_i |
        bjp_op_bltu_i | bjp_op_bge_i | bjp_op_bgeu_i
    );
    assign legacy_noncond_redirect =
        pred_jalr_miss | sys_op_fence_i |
        (req_bjp_i && bjp_op_jalr_i && !is_pred_branch_i && !is_pred_jalr_i);

    generate
        if (ENABLE_C) begin : gen_c_branch_target_check
            assign pred_branch_target_miss =
                is_pred_branch_i && cond_branch_req && cond_branch_taken &&
                (bjp_adder_result_i != pred_target_i);
        end else begin : gen_no_c_branch_target_check
            assign pred_branch_target_miss = 1'b0;
        end
    endgenerate

    // JALR 目标地址计算（按 RISC-V 规范清除最低位）
    logic [`INST_ADDR_WIDTH-1:0] jalr_target_sum;
    assign jalr_target_sum  = bru_op1[`INST_ADDR_WIDTH-1:0] + dec_imm_i[`INST_ADDR_WIDTH-1:0];
    assign jalr_target_addr = jalr_target_sum & ~`INST_ADDR_WIDTH'h1;

    // 顺序下一条指令 PC（共享 PC+4/PC+2 增量器）
    logic [`INST_ADDR_WIDTH-1:0] inst_step;
    logic [`INST_ADDR_WIDTH-1:0] bjp_next_pc;

    generate
        if (ENABLE_C) begin : gen_c_pc_step
            assign inst_step = inst_len_2_i ? `INST_ADDR_WIDTH'd2 : `INST_ADDR_WIDTH'd4;
        end else begin : gen_no_c_pc_step
            assign inst_step = `INST_ADDR_WIDTH'd4;
        end
    endgenerate

    assign bjp_next_pc = bp_update_pc_i + inst_step;

    // 按预测器模式生成跳转标志、目标地址与增强 BPU 更新信息
    generate
        if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_bpu_controls
            // 仅在增强 BPU 启用时生成目标+4 与 PC+8 顺序地址增量器
            logic [`INST_ADDR_WIDTH-1:0] branch_target_next_pc;
            logic [`INST_ADDR_WIDTH-1:0] jalr_target_next_pc;
            logic [`INST_ADDR_WIDTH-1:0] bjp_next_next_pc;

            logic [`INST_ADDR_WIDTH-1:0] dec_imm_plus4;
            assign dec_imm_plus4         = dec_imm_i[`INST_ADDR_WIDTH-1:0] + `INST_ADDR_WIDTH'd4;
            assign branch_target_next_pc = bjp_adder_result_i + `INST_ADDR_WIDTH'd4;
            assign jalr_target_next_pc   = (bru_op1[`INST_ADDR_WIDTH-1:0] + dec_imm_plus4) &
                                           ~`INST_ADDR_WIDTH'h1;

            if (ENABLE_C) begin : gen_c_rollback_next_pc
                assign bjp_next_next_pc = bp_update_pc_i +
                                          (inst_len_2_i ? `INST_ADDR_WIDTH'd6 : `INST_ADDR_WIDTH'd8);
            end else begin : gen_no_c_rollback_next_pc
                assign bjp_next_next_pc = bp_update_pc_i + `INST_ADDR_WIDTH'd8;
            end

            logic redirect_actual_taken;
            logic noncond_actual_taken;
            logic noncond_direction_miss;
            logic [`INST_ADDR_WIDTH-1:0] redirect_target;
            logic redirect_not_taken;
            logic cond_redirect_target_miss;
            logic noncond_redirect_target_miss;
            logic redirect_target_miss;

            assign redirect_actual_taken =
                req_bjp_i &&
                (bjp_op_jal_i || bjp_op_jalr_i || (cond_branch_req && cond_branch_taken));
            assign noncond_actual_taken = req_bjp_i && (bjp_op_jal_i || bjp_op_jalr_i);
            assign noncond_direction_miss =
                !cond_branch_req &&
                ((pred_taken_i && !noncond_actual_taken) ||
                 (!pred_taken_i && noncond_actual_taken));
            assign redirect_target    = bjp_op_jalr_i ? jalr_target_addr : bjp_adder_result_i;
            assign redirect_not_taken = pred_taken_i && !redirect_actual_taken;

            // 将条件分支与 JAL/JALR 目标比较分离，避免 JALR 加法结果选择器进入条件恢复路径
            logic bjp_adder_target_diff;
            assign bjp_adder_target_diff = (pred_target_i != bjp_adder_result_i);
            assign cond_redirect_target_miss =
                cond_branch_req && pred_taken_i && cond_branch_taken &&
                bjp_adder_target_diff;
            assign noncond_redirect_target_miss =
                !cond_branch_req && pred_taken_i && noncond_actual_taken &&
                (bjp_op_jalr_i ? jalr_eq_mismatch : bjp_adder_target_diff);
            assign redirect_target_miss =
                cond_redirect_target_miss || noncond_redirect_target_miss;

            logic jump_target_diff;
            assign jump_target_diff = bjp_op_jalr_i ? jalr_eq_mismatch : bjp_adder_target_diff;

            // 将较晚到达的 cond_branch_taken 推至最终单级 2:1 选择器，
            // 提前并行计算 cond_branch_taken=0 与 cond_branch_taken=1 两种跳转标志
            assign jump_flag_t0 =
                (pred_taken_i ^ noncond_actual_taken) |
                (pred_taken_i & noncond_actual_taken & jump_target_diff) |
                sys_op_fence_i;
            assign jump_flag_t1 = cond_branch_req ?
                (!pred_taken_i | jump_target_diff | sys_op_fence_i) :
                jump_flag_t0;
            assign jump_flag = cond_branch_taken ? jump_flag_t1 : jump_flag_t0;

            // 固定宽度增强 BPU 下条件方向失配走专用单比特通道，其余走通用重定向
            if (!ENABLE_C) begin : gen_no_c_enhanced_generic_redirect
                assign ifu_generic_redirect_raw =
                    sys_op_fence_i || redirect_target_miss || noncond_direction_miss;
            end else begin : gen_c_enhanced_generic_redirect
                assign ifu_generic_redirect_raw = jump_flag;
            end

            // 2-bit 目标选择器：2'b00 顺序 PC，2'b01 分支/JAL 目标，2'b10 JALR 目标
            logic [1:0]                  enh_target_sel;
            logic [`INST_ADDR_WIDTH-1:0] enh_jump_addr;
            logic [`INST_ADDR_WIDTH-1:0] enh_jump_seq_addr;

            always_comb begin
                if (redirect_not_taken || sys_op_fence_i) begin
                    enh_target_sel = 2'b00;
                end else if (bjp_op_jalr_i) begin
                    enh_target_sel = 2'b10;
                end else begin
                    enh_target_sel = 2'b01;
                end
            end

            always_comb begin
                case (enh_target_sel)
                    2'b00: begin
                        enh_jump_addr     = bjp_next_pc;
                        enh_jump_seq_addr = bjp_next_next_pc;
                    end
                    2'b10: begin
                        enh_jump_addr     = jalr_target_addr;
                        enh_jump_seq_addr = jalr_target_next_pc;
                    end
                    default: begin
                        enh_jump_addr     = bjp_adder_result_i;
                        enh_jump_seq_addr = branch_target_next_pc;
                    end
                endcase
            end

            assign jump_addr_o            = enh_jump_addr;
            assign jump_sequential_addr_o = enh_jump_seq_addr;

            // 增强 BPU 类别译码（BRANCH / JAL / CALL / RET / ICALL / INDIRECT）
            logic [`REG_ADDR_WIDTH-1:0] bpu_inst_rd;
            logic [`REG_ADDR_WIDTH-1:0] bpu_inst_rs1;
            logic                       bpu_link_rd;
            logic                       bpu_ret_rs1;
            logic                       bpu_jalr_ret;
            logic [ `BP_KIND_WIDTH-1:0] bpu_update_kind;

            assign bpu_inst_rd  = inst_i[11:7];
            assign bpu_inst_rs1 = inst_i[19:15];
            assign bpu_link_rd  = (bpu_inst_rd == 5'd1) || (bpu_inst_rd == 5'd5);
            assign bpu_ret_rs1  = (bpu_inst_rs1 == 5'd1) || (bpu_inst_rs1 == 5'd5);
            assign bpu_jalr_ret =
                bjp_op_jalr_i && (bpu_inst_rd == 5'd0) && bpu_ret_rs1 &&
                (dec_imm_i[`INST_ADDR_WIDTH-1:0] == {`INST_ADDR_WIDTH{1'b0}});
            assign bpu_update_kind =
                !req_bjp_i ? `BPKIND_INVALID :
                cond_branch_req ? `BPKIND_BRANCH :
                bjp_op_jal_i ? (bpu_link_rd ? `BPKIND_CALL : `BPKIND_JAL) :
                bjp_op_jalr_i ?
                    (bpu_jalr_ret ? `BPKIND_RET :
                     (bpu_link_rd ? `BPKIND_ICALL : `BPKIND_INDIRECT)) :
                `BPKIND_INVALID;

            assign bp_enh_update_valid_o  = (req_bjp_i || pred_taken_i) && ~int_assert_i;
            assign bp_enh_update_pc_o     = bp_update_pc_i;
            assign bp_enh_update_target_o = redirect_target;
            assign bp_enh_update_next_o   = bjp_next_pc;
            assign bp_enh_update_kind_o   = bpu_update_kind;
            assign bp_enh_update_taken_o  = redirect_actual_taken;

        end else if (ENABLE_BPU_LEGACY) begin : gen_legacy_bpu_controls
            if (!ENABLE_C) begin : gen_no_c_jump_flag
                // 固定宽度传统预测器不检查条件分支目标失配，
                // 提前并行形成 cond_branch_taken=0/1 两个候选，将比较结果推至最后一级 LUT
                logic independent_redirect;
                logic unpred_inst;
                assign independent_redirect = pred_jalr_miss | sys_op_fence_i;
                assign unpred_inst          = ~is_pred_branch_i & ~is_pred_jalr_i;

                assign jump_flag_t0 =
                    independent_redirect |
                    (req_bjp_i & bjp_op_jalr_i & unpred_inst) |
                    (is_pred_branch_i & req_bjp_i);
                assign jump_flag_t1 =
                    independent_redirect | unpred_inst;
                assign jump_flag =
                    cond_branch_taken ? jump_flag_t1 : jump_flag_t0;
            end else begin : gen_c_jump_flag
                logic unpred_inst;
                logic base_redirect;
                logic c_target_diff;
                assign unpred_inst = ~is_pred_branch_i & ~is_pred_jalr_i;
                assign base_redirect =
                    pred_jalr_miss | sys_op_fence_i |
                    (req_bjp_i & bjp_op_jalr_i & unpred_inst);
                assign c_target_diff =
                    is_pred_branch_i & cond_branch_req &
                    (bjp_adder_result_i != pred_target_i);

                assign jump_flag_t0 =
                    base_redirect | (is_pred_branch_i & req_bjp_i);
                assign jump_flag_t1 =
                    base_redirect | unpred_inst | c_target_diff;
                assign jump_flag =
                    cond_branch_taken ? jump_flag_t1 : jump_flag_t0;
            end

            // 2-bit 扁平化目标选择器：2'b00 顺序 PC，2'b01 分支/JAL 目标，2'b10 JALR 目标
            logic [1:0]                  legacy_target_sel;
            logic [`INST_ADDR_WIDTH-1:0] legacy_jump_addr;
            always_comb begin
                if (pred_jalr_miss) begin
                    legacy_target_sel = 2'b10;
                end else if (pred_branch_target_miss) begin
                    legacy_target_sel = 2'b01;
                end else if (sys_op_fence_i || pred_rollback) begin
                    legacy_target_sel = 2'b00;
                end else if (bjp_op_jalr_i) begin
                    legacy_target_sel = 2'b10;
                end else begin
                    legacy_target_sel = 2'b01;
                end
            end

            always_comb begin
                case (legacy_target_sel)
                    2'b00:   legacy_jump_addr = bjp_next_pc;
                    2'b10:   legacy_jump_addr = jalr_target_addr;
                    default: legacy_jump_addr = bjp_adder_result_i;
                endcase
            end

            assign jump_addr_o = legacy_jump_addr;

            // 下游 IFU 未使用 jump_sequential_addr_i，直接复用 bjp_next_pc 省去 64 位增量器
            assign jump_sequential_addr_o = bjp_next_pc;

            assign ifu_generic_redirect_raw =
                fixed_legacy_no_c ? legacy_noncond_redirect : jump_flag;

            assign bp_enh_update_valid_o  = 1'b0;
            assign bp_enh_update_pc_o     = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_target_o = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_next_o   = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_kind_o   = `BPKIND_INVALID;
            assign bp_enh_update_taken_o  = 1'b0;

        end else begin : gen_no_bpu_controls
            // 未启用预测器时，所有控制转移（含 JAL）均在 BRU 生成修正请求
            logic [1:0]                  nobpu_target_sel;
            logic [`INST_ADDR_WIDTH-1:0] nobpu_jump_addr;

            assign jump_flag_t0 =
                (req_bjp_i && (bjp_op_jal_i || bjp_op_jalr_i)) || sys_op_fence_i;
            assign jump_flag_t1 = req_bjp_i || sys_op_fence_i;
            assign jump_flag    = cond_branch_taken ? jump_flag_t1 : jump_flag_t0;

            // 2-bit 目标选择器：2'b00 顺序 PC，2'b01 分支/JAL 目标，2'b10 JALR 目标
            always_comb begin
                if (sys_op_fence_i) begin
                    nobpu_target_sel = 2'b00;
                end else if (bjp_op_jalr_i) begin
                    nobpu_target_sel = 2'b10;
                end else begin
                    nobpu_target_sel = 2'b01;
                end
            end

            always_comb begin
                case (nobpu_target_sel)
                    2'b00:   nobpu_jump_addr = bjp_next_pc;
                    2'b10:   nobpu_jump_addr = jalr_target_addr;
                    default: nobpu_jump_addr = bjp_adder_result_i;
                endcase
            end

            assign jump_addr_o = nobpu_jump_addr;

            // 下游 IFU 未使用 jump_sequential_addr_i，直接复用 bjp_next_pc 省去 64 位增量器
            assign jump_sequential_addr_o = bjp_next_pc;

            assign ifu_generic_redirect_raw = jump_flag;

            assign bp_enh_update_valid_o  = 1'b0;
            assign bp_enh_update_pc_o     = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_target_o = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_next_o   = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_kind_o   = `BPKIND_INVALID;
            assign bp_enh_update_taken_o  = 1'b0;
        end
    endgenerate

    // 传统 BPU 与 JALR 目标预测训练输出
    logic bp_update_backward;
    logic bp_update_forward_likely;

    assign bp_update_valid_o        = cond_branch_req & ~int_assert_i;
    assign bp_update_pc_o           = bp_update_pc_i;
    assign bp_update_taken_o        = branch_cond;
    assign bp_update_backward       = dec_imm_i[`INST_ADDR_WIDTH-1];
    assign bp_update_forward_likely = !bp_update_backward && (bjp_op_bne_i || bjp_op_bgeu_i);
    assign bp_update_static_taken_o = bp_update_backward || bp_update_forward_likely;
    assign bp_update_backward_o     = bp_update_backward;

    assign jalr_update_valid_o  = req_bjp_i & bjp_op_jalr_i & ~int_assert_i;
    assign jalr_update_pc_o     = bp_update_pc_i;
    assign jalr_update_target_o = jalr_target_addr;

    // 跳转目标地址对齐异常检查（启用 C 扩展时 2 字节对齐，否则 4 字节对齐）
    logic jal_target_misaligned;
    logic jalr_target_misaligned;

    generate
        if (ENABLE_C) begin : gen_c_target_alignment
            assign jal_target_misaligned  = bjp_adder_result_i[0];
            assign jalr_target_misaligned = jalr_target_addr[0];
        end else begin : gen_no_c_target_alignment
            assign jal_target_misaligned  = bjp_adder_result_i[1];
            // 直接由最低 2 位计算 JALR 目标地址 bit[1]，避免 32 位进位链进入非对齐判定
            assign jalr_target_misaligned =
                bru_op1[1] ^ dec_imm_i[1] ^ (bru_op1[0] & dec_imm_i[0]);
        end
    endgenerate

    assign link_misaligned_o =
        req_bjp_i &&
        ((bjp_op_jal_i && jal_target_misaligned) ||
         (bjp_op_jalr_i && jalr_target_misaligned));
    assign misaligned_fetch_o =
        link_misaligned_o ||
        (req_bjp_i && cond_branch_taken && jal_target_misaligned);

    // 通用重定向仅检查本次实际采用的目标地址是否对齐，回滚到顺序 PC 不受分支目标非对齐抑制
    logic generic_redirect_misaligned;
    assign generic_redirect_misaligned =
        cond_branch_req ? (cond_branch_taken && jal_target_misaligned) : link_misaligned_o;

    // 固定宽度增强 BPU 专用条件分支方向修正信号
    logic direct_cond_taken_miss;
    logic direct_cond_rollback_miss;
    logic direct_cond_direction_miss;

    assign direct_cond_taken_miss    = cond_branch_req && cond_branch_taken && !pred_taken_i;
    assign direct_cond_rollback_miss = cond_branch_req && !cond_branch_taken && pred_taken_i;

    assign cond_taken_redirect_o =
        ENABLE_BPU_ENHANCED && !ENABLE_C &&
        direct_cond_taken_miss && !jal_target_misaligned && !int_assert_i;
    assign cond_rollback_redirect_o =
        ENABLE_BPU_ENHANCED && !ENABLE_C &&
        direct_cond_rollback_miss && !int_assert_i;
    assign direct_cond_direction_miss = cond_taken_redirect_o || cond_rollback_redirect_o;

    assign ifu_generic_redirect_o =
        ifu_generic_redirect_raw && !generic_redirect_misaligned && !int_assert_i;

`ifndef SYNTHESIS
`ifndef DISABLE_SV_ASSERTION
`ifndef VERILATOR
    // 仿真断言：确保条件重定向互斥且不与通用重定向重叠
    always @(*) begin
        #0;
        if (rst_n === 1'b1) begin
            assert (!(cond_taken_redirect_o && cond_rollback_redirect_o))
                else $error("conditional redirects overlap");
            if (cond_taken_redirect_o) begin
                assert (!pred_taken_i)
                    else $error("conditional taken redirect without not-taken prediction");
            end
            if (cond_rollback_redirect_o) begin
                assert (cond_branch_req)
                    else $error("conditional rollback without branch request");
                assert (pred_taken_i)
                    else $error("conditional rollback without taken prediction");
            end
            if (direct_cond_direction_miss) begin
                assert (!ifu_generic_redirect_o)
                    else $error("conditional direction miss raised generic redirect");
            end
        end
    end
`endif
`endif
`endif

    // 目标地址未对齐时仍立即冲刷错误路径指令，但抑制 IFU 更新 PC（交由 CLINT 接管异常）
    // 将 cond_branch_taken 推至最终单级 2:1 选择器，缩短比较结果到 flush_flag_o/jump_flag_o 的级数
    logic flush_flag_t0;
    logic flush_flag_t1;
    logic jump_flag_out_t0;
    logic jump_flag_out_t1;

    assign flush_flag_t0    = jump_flag_t0 & ~int_assert_i;
    assign flush_flag_t1    = jump_flag_t1 & ~int_assert_i;
    assign jump_flag_out_t0 = flush_flag_t0 & ~link_misaligned_o;
    assign jump_flag_out_t1 =
        flush_flag_t1 & ~link_misaligned_o & ~(req_bjp_i & jal_target_misaligned);

    assign flush_flag_o = cond_branch_taken ? flush_flag_t1 : flush_flag_t0;
    assign jump_flag_o  = cond_branch_taken ? jump_flag_out_t1 : jump_flag_out_t0;

endmodule
