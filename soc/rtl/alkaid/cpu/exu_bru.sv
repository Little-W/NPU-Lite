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

// BRU 根据分支比较结果和预测字段生成跳转地址修正、取指异常和 BPU 训练信息

module exu_bru #(
    parameter bit ENABLE_C = 1'b0,
    parameter bit ENABLE_BPU_LEGACY = 1'b1,
    parameter bit ENABLE_BPU_ENHANCED = 1'b0,
    parameter int BPU_GHR_BITS = 2,
    // PIPELINE_STAGES 选择流水级数，并保留原有位置参数顺序
    parameter int PIPELINE_STAGES = 5
) (
    input wire rst_n,
    input wire req_bjp_i,
    input wire bjp_op_jal_i,     // JAL指令标志
    input wire bjp_op_beq_i,
    input wire bjp_op_bne_i,
    input wire bjp_op_blt_i,
    input wire bjp_op_bltu_i,
    input wire bjp_op_bge_i,
    input wire bjp_op_bgeu_i,
    input wire bjp_op_jalr_i,    // JALR指令标志
    input wire pred_taken_i,
    input wire is_pred_branch_i, // 前级是否进行了分支预测
    input wire is_pred_jalr_i,
    input wire [`INST_ADDR_WIDTH-1:0] pred_target_i,
    input wire [BPU_GHR_BITS-1:0] pred_ghr_i,

    input wire [`INST_ADDR_WIDTH-1:0] bjp_adder_result_i,
    input wire [`INST_DATA_WIDTH-1:0] inst_i,
    input wire                        inst_len_2_i,
    input wire [ `REG_DATA_WIDTH-1:0] dec_imm_i,
    input wire [`INST_ADDR_WIDTH-1:0] bp_update_pc_i,
    input wire [ `REG_DATA_WIDTH-1:0] reg1_rdata_i,
    input wire                        bjp_pass_op1_i,
    input wire [ `REG_DATA_WIDTH-1:0] bjp_bypass_data_op1_i,
    input wire                        cond_branch_taken_i,
    input wire                        sys_op_fence_i,  // FENCE指令
    // 中断信号
    input wire                        int_assert_i,

    // 跳转输出
    output wire                        jump_flag_o,
    // 目标地址未对齐时，BRU 不能更新处理器 PC，但必须立即取消后续发射的错误路径指令
    // 因此 flush_flag_o 与 IFU 的 PC 修正请求分开生成
    // 这样普通分支的 PC 修正路径不必等待地址对齐检查，各刷新使用点仍使用同一取消条件
    output wire                        flush_flag_o,
    output wire [`INST_ADDR_WIDTH-1:0] jump_addr_o,
    output wire [`INST_ADDR_WIDTH-1:0] jump_sequential_addr_o,
    output wire                        ifu_generic_redirect_o,
    output wire                        cond_taken_redirect_o,
    output wire                        cond_rollback_redirect_o,
    output wire                        bp_update_valid_o,
    output wire [`INST_ADDR_WIDTH-1:0] bp_update_pc_o,
    output wire                        bp_update_taken_o,
    output wire                        bp_update_static_taken_o,
    output wire                        bp_update_backward_o,
    output wire                        bp_enh_update_valid_o,
    output wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_pc_o,
    output wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_target_o,
    output wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_next_o,
    output wire [`BP_KIND_WIDTH-1:0]   bp_enh_update_kind_o,
    output wire                        bp_enh_update_taken_o,
    output wire [BPU_GHR_BITS-1:0]     bp_enh_update_ghr_o,
    output wire                        jalr_update_valid_o,
    output wire [`INST_ADDR_WIDTH-1:0] jalr_update_pc_o,
    output wire [`INST_ADDR_WIDTH-1:0] jalr_update_target_o,
    // 非对齐跳转信号
    output wire                        misaligned_fetch_o,
    output wire                        link_misaligned_o
);
    // 内部信号
    wire                        jump_flag;
    wire [`INST_ADDR_WIDTH-1:0] jalr_target_addr;
    wire                        branch_cond;
    wire                        ifu_generic_redirect_raw;
    wire fixed_legacy_no_c =
        ENABLE_BPU_LEGACY && !ENABLE_BPU_ENHANCED && !ENABLE_C;

    wire [ `REG_DATA_WIDTH-1:0] bru_op1 =
        bjp_pass_op1_i ? bjp_bypass_data_op1_i : reg1_rdata_i;

    // pred_rollback 表示条件分支预测跳转，但实际不跳转
    // 操作数旁路在本地选择器和比较器旁确定条件分支的实际方向
    // 分支操作位仅用于区分类别和生成静态预测信息
    wire cond_branch_taken = cond_branch_taken_i;
    assign branch_cond = cond_branch_taken | (req_bjp_i & bjp_op_jalr_i);
    wire pred_rollback = is_pred_branch_i & req_bjp_i & ~cond_branch_taken;
    wire pred_jalr_miss = is_pred_jalr_i & req_bjp_i & bjp_op_jalr_i &
                          (jalr_target_addr != pred_target_i);
    wire cond_branch_req = req_bjp_i & (
        bjp_op_beq_i | bjp_op_bne_i | bjp_op_blt_i |
        bjp_op_bltu_i | bjp_op_bge_i | bjp_op_bgeu_i
    );
    wire legacy_noncond_redirect =
        pred_jalr_miss | sys_op_fence_i |
        (req_bjp_i && bjp_op_jalr_i &&
         !is_pred_branch_i && !is_pred_jalr_i);
    wire pred_branch_target_miss;
    generate
        if (ENABLE_C) begin : gen_c_branch_target_check
            assign pred_branch_target_miss =
                is_pred_branch_i && cond_branch_req && cond_branch_taken &&
                (bjp_adder_result_i != pred_target_i);
        end else begin : gen_no_c_branch_target_check
            assign pred_branch_target_miss = 1'b0;
        end
    endgenerate

    wire [`INST_ADDR_WIDTH-1:0] jalr_target_sum =
        bru_op1[`INST_ADDR_WIDTH-1:0] + dec_imm_i[`INST_ADDR_WIDTH-1:0];
    wire [`INST_ADDR_WIDTH-1:0] inst_step;
    wire [`INST_ADDR_WIDTH-1:0] bjp_next_next_pc;

    generate
        if (ENABLE_C) begin : gen_c_pc_step
            assign inst_step = inst_len_2_i ? `INST_ADDR_WIDTH'd2 : `INST_ADDR_WIDTH'd4;
        end else begin : gen_no_c_pc_step
            assign inst_step = `INST_ADDR_WIDTH'd4;
        end
    endgenerate

    wire [`INST_ADDR_WIDTH-1:0] bjp_next_pc =
        bp_update_pc_i + inst_step;

    // BRU 在确定条件分支方向前并行形成顺序下一条地址和分支目标后的下一条地址
    // 方向选择只在两条已计算的地址总线间选择，不把额外的 PC 加 4 运算接入 BPU 恢复寄存器
    wire [`INST_ADDR_WIDTH-1:0] branch_target_next_pc =
        bjp_adder_result_i + `INST_ADDR_WIDTH'd4;
    wire [`INST_ADDR_WIDTH-1:0] jalr_target_next_pc =
        jalr_target_addr + `INST_ADDR_WIDTH'd4;

    generate
        if (ENABLE_C) begin : gen_c_rollback_next_pc
            assign bjp_next_next_pc = bjp_next_pc + `INST_ADDR_WIDTH'd4;
        end else begin : gen_no_c_rollback_next_pc
            assign bjp_next_next_pc = bp_update_pc_i + `INST_ADDR_WIDTH'd8;
        end
    endgenerate

    // JALR目标地址需要清除最低位
    assign jalr_target_addr = (jalr_target_sum & ~`INST_ADDR_WIDTH'h1);
    generate
        if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_bpu_controls
            wire redirect_actual_taken =
                req_bjp_i &&
                (bjp_op_jal_i || bjp_op_jalr_i ||
                 (cond_branch_req && cond_branch_taken));
            // 固定宽度配置的通用跳转地址修正请求只处理非条件分支的方向变化
            // 条件分支方向错误使用下方两个专用单比特事件，与条件比较结果分开处理
            wire noncond_actual_taken =
                req_bjp_i && (bjp_op_jal_i || bjp_op_jalr_i);
            wire noncond_direction_miss =
                !cond_branch_req &&
                ((pred_taken_i && !noncond_actual_taken) ||
                 (!pred_taken_i && noncond_actual_taken));
            wire [`INST_ADDR_WIDTH-1:0] redirect_target =
                bjp_op_jalr_i ? jalr_target_addr : bjp_adder_result_i;
            wire redirect_not_taken = pred_taken_i && !redirect_actual_taken;
            wire redirect_new_taken = !pred_taken_i && redirect_actual_taken;
            // 条件分支的实际目标恒为 bjp_adder_result_i；将它与 JAL/JALR
            // 的目标检查拆开，避免 JALR 加法结果选择器进入条件恢复路径。
            // 两类请求由 cond_branch_req 互斥，因此合并后保持原事件语义。
            wire cond_redirect_target_miss =
                cond_branch_req && pred_taken_i && cond_branch_taken &&
                (pred_target_i != bjp_adder_result_i);
            wire noncond_redirect_target_miss =
                !cond_branch_req && pred_taken_i && noncond_actual_taken &&
                (pred_target_i != redirect_target);
            wire redirect_target_miss =
                cond_redirect_target_miss || noncond_redirect_target_miss;

            wire jump_actual_no_cond = noncond_actual_taken;
            wire jump_actual_cond =
                noncond_actual_taken || cond_branch_taken;
            wire jump_target_diff = pred_target_i != redirect_target;
            wire jump_direction_miss_no_cond =
                (pred_taken_i && !jump_actual_no_cond) |
                (!pred_taken_i && jump_actual_no_cond);
            wire jump_direction_miss_cond =
                (pred_taken_i && !jump_actual_cond) |
                (!pred_taken_i && jump_actual_cond);
            wire jump_target_miss_no_cond =
                pred_taken_i && jump_actual_no_cond && jump_target_diff;
            wire jump_target_miss_cond =
                pred_taken_i && jump_actual_cond && jump_target_diff;
            wire jump_flag_base =
                redirect_not_taken | redirect_new_taken |
                redirect_target_miss | sys_op_fence_i;
            reg jump_flag_selected;
            always_comb begin
                case (cond_branch_req)
                    1'b0: jump_flag_selected =
                        jump_direction_miss_no_cond |
                        jump_target_miss_no_cond | sys_op_fence_i;
                    1'b1: jump_flag_selected =
                        jump_direction_miss_cond |
                        jump_target_miss_cond | sys_op_fence_i;
                    default: jump_flag_selected = jump_flag_base;
                endcase
            end

            wire update_actual_taken =
                req_bjp_i &&
                (bjp_op_jal_i || bjp_op_jalr_i ||
                 (cond_branch_req && cond_branch_taken));
            wire [`INST_ADDR_WIDTH-1:0] update_actual_target =
                bjp_op_jalr_i ? jalr_target_addr : bjp_adder_result_i;

            assign jump_flag = jump_flag_selected;
            // 固定宽度配置将条件分支方向错误输出为两个单比特事件
            // 这两类事件不会置位 IFU 的通用跳转地址修正请求
            // 目标地址预测错误、JAL、JALR 和 fence 仍使用 BRU 的通用跳转地址修正请求
            if (!ENABLE_C) begin : gen_no_c_enhanced_generic_redirect
                assign ifu_generic_redirect_raw =
                    sys_op_fence_i || redirect_target_miss ||
                    noncond_direction_miss;
            end else begin : gen_c_enhanced_generic_redirect
                assign ifu_generic_redirect_raw = jump_flag;
            end
            assign jump_addr_o =
                (redirect_not_taken || sys_op_fence_i) ? bjp_next_pc :
                redirect_target;
            assign jump_sequential_addr_o =
                (redirect_not_taken || sys_op_fence_i) ? bjp_next_next_pc :
                bjp_op_jalr_i ? jalr_target_next_pc :
                branch_target_next_pc;
            wire [`REG_ADDR_WIDTH-1:0] bpu_inst_rd = inst_i[11:7];
            wire [`REG_ADDR_WIDTH-1:0] bpu_inst_rs1 = inst_i[19:15];
            wire bpu_link_rd =
                (bpu_inst_rd == 5'd1) || (bpu_inst_rd == 5'd5);
            wire bpu_ret_rs1 =
                (bpu_inst_rs1 == 5'd1) || (bpu_inst_rs1 == 5'd5);
            wire bpu_jalr_ret =
                bjp_op_jalr_i && (bpu_inst_rd == 5'd0) && bpu_ret_rs1 &&
                (dec_imm_i[`INST_ADDR_WIDTH-1:0] ==
                 {`INST_ADDR_WIDTH{1'b0}});
            wire [`BP_KIND_WIDTH-1:0] bpu_update_kind =
                !req_bjp_i ? `BPKIND_INVALID :
                cond_branch_req ? `BPKIND_BRANCH :
                bjp_op_jal_i ?
                    (bpu_link_rd ? `BPKIND_CALL : `BPKIND_JAL) :
                bjp_op_jalr_i ?
                    (bpu_jalr_ret ? `BPKIND_RET :
                     (bpu_link_rd ? `BPKIND_ICALL : `BPKIND_INDIRECT)) :
                `BPKIND_INVALID;

            assign bp_enh_update_valid_o =
                (req_bjp_i || pred_taken_i) && ~int_assert_i;
            assign bp_enh_update_pc_o = bp_update_pc_i;
            assign bp_enh_update_target_o = update_actual_target;
            assign bp_enh_update_next_o = bjp_next_pc;
            assign bp_enh_update_kind_o = bpu_update_kind;
            assign bp_enh_update_taken_o = update_actual_taken;
            assign bp_enh_update_ghr_o = pred_ghr_i;
        end else if (ENABLE_BPU_LEGACY) begin : gen_legacy_bpu_controls
            if (!ENABLE_C) begin : gen_no_c_jump_flag
                // 固定宽度旧预测器不单独检查条件分支目标地址是否命中
                // 已解析的比较结果直接决定 PC 修正，最终判断无需再串接共享的 branch_cond 或门
                wire independent_redirect =
                    pred_jalr_miss | sys_op_fence_i;

                assign jump_flag =
                    independent_redirect |
                    (cond_branch_taken &&
                     ~is_pred_branch_i && ~is_pred_jalr_i) |
                    (req_bjp_i && bjp_op_jalr_i &&
                     ~is_pred_branch_i && ~is_pred_jalr_i) |
                    (is_pred_branch_i && req_bjp_i &&
                     ~cond_branch_taken);
            end else begin : gen_c_jump_flag
                assign jump_flag =
                    (branch_cond & ~is_pred_branch_i & ~is_pred_jalr_i) |
                    pred_branch_target_miss | pred_jalr_miss |
                    sys_op_fence_i | pred_rollback;
            end
            assign jump_addr_o =
                pred_jalr_miss ? jalr_target_addr :
                pred_branch_target_miss ? bjp_adder_result_i :
                (sys_op_fence_i || pred_rollback) ? bjp_next_pc :
                (bjp_op_jalr_i ? jalr_target_addr : bjp_adder_result_i);
            assign jump_sequential_addr_o =
                jump_addr_o + `INST_ADDR_WIDTH'd4;

            assign ifu_generic_redirect_raw =
                fixed_legacy_no_c ? legacy_noncond_redirect : jump_flag;

            assign bp_enh_update_valid_o = 1'b0;
            assign bp_enh_update_pc_o = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_target_o = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_next_o = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_kind_o = `BPKIND_INVALID;
            assign bp_enh_update_taken_o = 1'b0;
            assign bp_enh_update_ghr_o = {BPU_GHR_BITS{1'b0}};
        end else begin : gen_no_bpu_controls
            // 未启用预测器时，BRU 在此处修正全部控制转移的取指地址，其中包括 JAL
            // IFU 使用该结果启动下一次取指
            wire actual_taken =
                req_bjp_i &&
                (bjp_op_jal_i || bjp_op_jalr_i || cond_branch_taken);

            assign jump_flag = actual_taken || sys_op_fence_i;
            assign jump_addr_o =
                sys_op_fence_i ? bjp_next_pc :
                bjp_op_jalr_i ? jalr_target_addr : bjp_adder_result_i;
            assign jump_sequential_addr_o =
                jump_addr_o + `INST_ADDR_WIDTH'd4;

            assign ifu_generic_redirect_raw = jump_flag;

            assign bp_enh_update_valid_o = 1'b0;
            assign bp_enh_update_pc_o = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_target_o = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_next_o = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_kind_o = `BPKIND_INVALID;
            assign bp_enh_update_taken_o = 1'b0;
            assign bp_enh_update_ghr_o = {BPU_GHR_BITS{1'b0}};
        end
    endgenerate
    wire cond_branch = cond_branch_req;
    assign bp_update_valid_o = cond_branch & ~int_assert_i;
    assign bp_update_pc_o    = bp_update_pc_i;
    assign bp_update_taken_o = branch_cond;
    wire bp_update_backward = dec_imm_i[`INST_ADDR_WIDTH-1];
    wire bp_update_forward_likely =
        !bp_update_backward && (bjp_op_bne_i || bjp_op_bgeu_i);
    assign bp_update_static_taken_o =
        bp_update_backward || bp_update_forward_likely;
    assign bp_update_backward_o = bp_update_backward;

    assign jalr_update_valid_o = req_bjp_i & bjp_op_jalr_i & ~int_assert_i;
    assign jalr_update_pc_o = bp_update_pc_i;
    assign jalr_update_target_o = jalr_target_addr;

    // 目标地址未对齐属于异常，条件分支实际跳转时也必须检查该异常
    wire branch_target_active = cond_branch_taken;
    wire jal_target_misaligned;
    wire jalr_target_misaligned;

    generate
        if (ENABLE_C) begin : gen_c_target_alignment
            assign jal_target_misaligned = bjp_adder_result_i[0];
            assign jalr_target_misaligned = jalr_target_addr[0];
        end else begin : gen_no_c_target_alignment
            assign jal_target_misaligned = bjp_adder_result_i[1];
            assign jalr_target_misaligned = jalr_target_addr[1];
        end
    endgenerate
    assign link_misaligned_o =
        req_bjp_i &&
        ((bjp_op_jal_i && jal_target_misaligned) ||
         (bjp_op_jalr_i && jalr_target_misaligned));
    assign misaligned_fetch_o =
        link_misaligned_o ||
        (req_bjp_i && branch_target_active && jal_target_misaligned);

    // 通用跳转地址修正只检查本次实际采用的目标地址是否对齐
    // 条件分支预测跳转但实际不跳转时，修正地址是顺序 PC
    // 因此未采用的分支目标即使未对齐，也不能抑制该修正请求
    wire generic_redirect_misaligned =
        cond_branch_req ?
        (cond_branch_taken && jal_target_misaligned) :
        link_misaligned_o;

    // 固定宽度配置根据已保存的方向预测结果判断条件分支是否需要修正
    // BTB 类别位只说明表项的控制流类别，别名表项即使误报为 JAL 或 JALR 也不能决定条件分支方向
    // dispatch 已根据 pred_taken_i 保存该分支未被预测的一条下一地址
    wire direct_cond_taken_miss =
        cond_branch_req && cond_branch_taken && !pred_taken_i;
    wire direct_cond_rollback_miss =
        cond_branch_req && !cond_branch_taken && pred_taken_i;

    // 条件分支预测不跳转而实际跳转时，IFU 采用分支目标地址
    // 条件分支预测跳转而实际不跳转时，IFU 采用该分支的顺序地址
    // JAL、JALR 和预测目标地址错误仍通过通用跳转地址修正处理
    assign cond_taken_redirect_o =
        ENABLE_BPU_ENHANCED && !ENABLE_C &&
        direct_cond_taken_miss &&
        !jal_target_misaligned && !int_assert_i;
    assign cond_rollback_redirect_o =
        ENABLE_BPU_ENHANCED && !ENABLE_C &&
        direct_cond_rollback_miss &&
        !int_assert_i;
    // jump_flag_o 仍表示需要清除错误路径的指令和总线请求
    // 两个条件分支专用请求只决定 IFU 应选择哪一条下一地址
    // 条件分支方向错误从通用请求中排除后，IFU 每拍只会收到一种 PC 修正请求
    // 预测跳转且实际跳转、但 BTB 目标地址错误的情况不属于方向预测错误
    // 该情况仍使用通用请求，以便 IFU 采用执行单元计算出的实际目标地址
    // JAL、JALR、fence 和未启用增强 BPU 的配置继续使用通用请求
    wire direct_cond_direction_miss =
        cond_taken_redirect_o || cond_rollback_redirect_o;
    // 通用 PC 修正请求需要单独检查中断和取指地址对齐条件
    // jump_flag_o 不进入该地址选择逻辑，避免高扇出刷新控制串入 PC 修正路径
    assign ifu_generic_redirect_o =
        ifu_generic_redirect_raw &&
        !generic_redirect_misaligned && !int_assert_i;

`ifndef SYNTHESIS
`ifndef DISABLE_SV_ASSERTION
`ifndef VERILATOR
    // 连续赋值需要经过一个仿真 delta 周期稳定，断言在稳定后检查以避免中间值误报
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

    // 目标地址未对齐时，IFU 不更新 PC，CLINT 记录同步异常
    // BRU 仍会立即取消发射级中已进入错误路径的指令
    // 因此这些指令不会等到下一拍异常有效才停止执行
    assign flush_flag_o = jump_flag & ~int_assert_i;
    assign jump_flag_o = flush_flag_o & ~misaligned_fetch_o;

endmodule
