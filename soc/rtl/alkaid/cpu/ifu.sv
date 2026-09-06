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
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FITCM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
 */

`include "defines.svh"

// 取指单元管理程序计数器、AXI 读请求、返回指令和 IF/ID stall
// 执行级跳转地址修正与异常的优先级高于预测结果，确保 IFU 按实际程序次序取指
// RVC 指令流整理器只在启用 C 扩展时生成，固定宽度取指不会使用这部分硬件
module ifu #(
    parameter int PIPELINE_STAGES        = 5,
    parameter bit ENABLE_RV64           = 1'b0,
    parameter bit ENABLE_C              = 1'b0,
    parameter int BPU_BHT_ENTRIES       = 32,
    parameter bit ENABLE_BPU_LOOP_PRED  = 1'b1,
    parameter int BPU_LOOP_ENTRIES      = 8,
    parameter int BPU_LOOP_TAG_WIDTH    = 10,
    parameter int BPU_LOOP_COUNT_WIDTH  = 5,
    parameter bit ENABLE_BPU_CORR_PRED  = 1'b1,
    parameter int BPU_CORR_HISTORY_ENTRIES = 32,
    parameter int BPU_CORR_HISTORY_BITS = 2,
    parameter int BPU_CORR_PHT_ENTRIES  = 128,
    parameter int BPU_JALR_ENTRIES      = 8,
    parameter int BPU_RAS_DEPTH         = 2,
    parameter bit ENABLE_BPU_LEGACY     = 1'b1,
    parameter bit ENABLE_BPU_ENHANCED   = 1'b0,
    parameter bit ENABLE_BPU_TAGE       = 1'b0,
    parameter int BPU_BTB_SETS          = 128,
    parameter int BPU_GSHARE_ENTRIES    = 128,
    parameter int BPU_GHR_BITS          = 2,
    parameter int BPU_ENH_RAS_DEPTH     = 2,
    parameter int BPU_TAGE_TABLES       = 4,
    parameter int BPU_TAGE_ENTRIES      = 128,
    parameter int BPU_TAGE_TAG_WIDTH    = 7,
    parameter int BPU_TAGE_HIST0        = 4,
    parameter int BPU_TAGE_HIST1        = 8,
    parameter int BPU_TAGE_HIST2        = 12,
    parameter int BPU_TAGE_HIST3        = 16
) (

    input wire clk,
    input wire rst_n,

    // 来自控制模块
    input wire                        jump_flag_i,  // 跳转标志
    input wire [`INST_ADDR_WIDTH-1:0] jump_addr_i,  // 跳转地址
    input wire                        resolved_jump_flag_i,
    input wire                        bru_pc_redirect_i,
    input wire [`INST_ADDR_WIDTH-1:0] resolved_jump_addr_i,
    input wire                        cond_taken_redirect_i,
    input wire                        cond_rollback_redirect_i,
    input wire                        interrupt_jump_flag_i,
    input wire [`INST_ADDR_WIDTH-1:0] interrupt_jump_addr_i,
    // 该端口仅为接口兼容保留
    // 固定宽度增强 BPU 在 PC 完成跳转地址修正后，从已寄存 IFU PC 计算 PC+4
    input wire [`INST_ADDR_WIDTH-1:0] jump_sequential_addr_i,
    // 增强 BPU 的条件分支恢复地址和 GHR 由 dispatch 寄存器提供
    input wire                        cond_recovery_valid_i,
    input wire [`INST_ADDR_WIDTH-1:0] cond_recovery_pc_i,
    input wire [BPU_GHR_BITS-1:0]     cond_recovery_ghr_i,
    input wire [   `CU_BUS_WIDTH-1:0] stall_flag_i, // 流水线 stall 标志
    input wire                        bp_update_valid_i,
    input wire [`INST_ADDR_WIDTH-1:0] bp_update_pc_i,
    input wire                        bp_update_taken_i,
    input wire                        bp_update_static_taken_i,
    input wire                        bp_update_backward_i,
    input wire                        bp_enh_update_valid_i,
    input wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_pc_i,
    input wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_target_i,
    input wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_next_i,
    input wire [`BP_KIND_WIDTH-1:0]   bp_enh_update_kind_i,
    input wire                        bp_enh_update_taken_i,
    input wire [BPU_GHR_BITS-1:0]     bp_enh_update_ghr_i,
    input wire                        jalr_update_valid_i,
    input wire [`INST_ADDR_WIDTH-1:0] jalr_update_pc_i,
    input wire [`INST_ADDR_WIDTH-1:0] jalr_update_target_i,

    // 输出到ID阶段的信息
    output wire [`INST_DATA_WIDTH-1:0] inst_o,             // 指令内容
    output wire [`INST_ADDR_WIDTH-1:0] inst_addr_o,        // 指令地址
    output wire                        inst_len_2_o,
    output wire                        read_resp_error_o,  // AXI读响应错误信号
    output wire                        pred_taken_o,
    output wire [BPU_GHR_BITS-1:0]     pred_ghr_o,
    output wire                        is_pred_branch_o,   // 输出当前指令是否为预测的条件分支
    output wire                        is_pred_jalr_o,
    output wire [`INST_ADDR_WIDTH-1:0] pred_target_o,
    output wire                        inst_valid_o,       // 输出取指返回是否包含可处理的指令

    // AXI4-Full interface
    // AXI read address channel
    output wire [`BUS_ID_WIDTH-1:0] M_AXI_ARID,
    output wire [`INST_ADDR_WIDTH-1:0] M_AXI_ARADDR,
    output wire [7:0] M_AXI_ARLEN,
    output wire [2:0] M_AXI_ARSIZE,
    output wire [1:0] M_AXI_ARBURST,
    output wire M_AXI_ARLOCK,
    output wire [3:0] M_AXI_ARCACHE,
    output wire [                 2:0] M_AXI_ARPROT,
    output wire [3:0] M_AXI_ARQOS,
    output wire                        M_AXI_ARVALID,
    input  wire                        M_AXI_ARREADY,
    // AXI read data channel
    input  wire [`BUS_ID_WIDTH-1:0] M_AXI_RID,
    input  wire [`BUS_DATA_WIDTH-1:0] M_AXI_RDATA,
    input  wire [                 1:0] M_AXI_RRESP,
    input  wire                        M_AXI_RLAST,
    input  wire                        M_AXI_RVALID,
    output wire                        M_AXI_RREADY
);
    // 内部信号定义
    wire [`INST_ADDR_WIDTH-1:0] pc;  // 内部PC信号
    wire [`INST_ADDR_WIDTH-1:0] pc_next;
    wire [`INST_DATA_WIDTH-1:0] inst_data;  // 从AXI读取的指令数据
    wire [`INST_ADDR_WIDTH-1:0] inst_addr;  // 从AXI读取的指令地址
    wire [`INST_ADDR_WIDTH-1:0] inst_direct_target;
    wire inst_jalr_hit_meta;
    wire jalr_req_hit;
    wire inst_valid;  // 指令有效信号
    wire [`INST_DATA_WIDTH-1:0] pred_inst_data;
    wire [`INST_ADDR_WIDTH-1:0] pred_inst_addr;
    wire                        pred_inst_len_2;
    wire                        pred_inst_valid;
    wire                        c_stream_fetch_stall;

    // 分支预测相关信号
    wire branch_taken;  // 分支预测结果：是否跳转
    wire [`INST_ADDR_WIDTH-1:0] branch_addr;  // 预测的分支目标地址
    wire legacy_direct_predict;
    wire legacy_jalr_predict;
    localparam bit USE_FIXED_LEGACY_PREDICTION_TOKENS =
        ENABLE_BPU_LEGACY && !ENABLE_BPU_ENHANCED && !ENABLE_C;
    // 固定宽度旧预测器将直接跳转和 JALR 的类别标记随响应传递到 IFetch
    // IFetch 不根据 branch_taken 和 IMEM 指令编码重新生成这些标记
    wire ifetch_direct_predict =
        USE_FIXED_LEGACY_PREDICTION_TOKENS ?
            legacy_direct_predict : 1'b0;
    wire ifetch_generic_predict =
        USE_FIXED_LEGACY_PREDICTION_TOKENS ?
            legacy_jalr_predict :
            branch_taken;
    wire is_pred_branch;  // 当前指令是否为预测分支指令
    wire is_pred_branch_r;  // 预测分支信号寄存后
    wire is_pred_jalr;
    wire is_pred_jalr_r;
    wire pred_taken;
    wire pred_taken_r;
    wire [BPU_GHR_BITS-1:0] pred_ghr;
    wire [BPU_GHR_BITS-1:0] pred_ghr_r;
    wire [`INST_ADDR_WIDTH-1:0] pred_target;
    wire [`INST_ADDR_WIDTH-1:0] pred_target_r;
    wire fetch_pred_taken;
    wire fetch_is_pred_branch;
    wire fetch_is_pred_jalr;
    wire [`INST_ADDR_WIDTH-1:0] fetch_pred_target;
    wire [BPU_GHR_BITS-1:0] fetch_pred_ghr;
    wire pipe_pred_taken;
    wire pipe_is_pred_branch;
    wire pipe_is_pred_jalr;
    wire [`INST_ADDR_WIDTH-1:0] pipe_pred_target;
    wire [BPU_GHR_BITS-1:0] pipe_pred_ghr;
    wire axi_jump_flag;
    wire [`INST_ADDR_WIDTH-1:0] enhanced_predict_pc;
    wire enhanced_pc_valid;
    wire fetch_meta_addr_push;
    wire fetch_meta_addr_push_ptr;
    wire fetch_meta_addr_rd_ptr;
    wire fetch_meta_inst_push;
    wire fetch_meta_inst_wr_ptr;
    wire fetch_meta_inst_rd_ptr;
    wire fetch_meta_inst_fifo_empty;

    // 合并跳转信号和地址
    wire jump_flag = jump_flag_i | branch_taken;  // 跳转标志
    wire [`INST_ADDR_WIDTH-1:0] jump_addr = jump_flag_i ? jump_addr_i : branch_addr;  // 跳转地址

    wire pc_misaligned;  // PC非对齐信号

    wire axi_pc_stall;
    wire stall_if = stall_flag_i[`CU_STALL_IF];  // IF 阶段 stall 信号
    wire flush_flag = stall_flag_i[`CU_FLUSH];  // 冲刷信号
    wire stall_fetch = stall_if | pc_misaligned | c_stream_fetch_stall;
    wire stall_predict = stall_if | pc_misaligned;
    wire stall_pc = stall_fetch || axi_pc_stall;  // PC stall 信号
    wire normal_lookup_advance = !stall_pc && M_AXI_ARREADY;
    wire normal_recovery_fire = interrupt_jump_flag_i || bru_pc_redirect_i;
    // IFU 更新 PC 为预测错误修正地址或中断入口时，在同一时钟沿寄存该标记
    // 下一周期，BPU 使用该标记暂停预测并恢复查询状态
    // 条件分支方向预测错误使用专用恢复信息，不产生该标记
    wire bpu_suspend_after_jump_token;
    // 固定宽度增强 BPU 的普通查询只在正常取指握手成功时前进
    // 该握手不参与 query_pc_q 的数据选择或写使能，BPU 在内部于下一拍处理查询状态
    wire bpu_lookup_advance = normal_lookup_advance;
    wire cond_recovery_select;
    assign enhanced_pc_valid = ENABLE_C ?
        (pred_inst_valid && !jump_flag_i && !flush_flag) :
        (!stall_pc && !jump_flag_i);
    // 压缩指令模式使用已确认的指令地址，固定宽度模式使用 IFU 当前 PC
    assign enhanced_predict_pc = ENABLE_C ? pred_inst_addr : pc;
    // 条件分支方向预测错误时，IFU 选择发射级保存的实际下一条 PC 和对应 GHR
    wire direct_cond_recovery_fire =
        cond_taken_redirect_i || cond_rollback_redirect_i;
    wire enhanced_direct_cond_recovery = ENABLE_BPU_ENHANCED && !ENABLE_C;

    assign cond_recovery_select =
        enhanced_direct_cond_recovery && direct_cond_recovery_fire &&
        !interrupt_jump_flag_i;
    // 条件分支方向预测错误时，IFU 使用 dispatch 已保存的地址和 GHR 直接恢复 query_pc_q
    // 该处理不进入 suspend 流程
    // 其他需要 BRU 地址或中断入口的 PC 修正先写入 IFU PC 寄存器，下一周期再用已寄存标记通知 BPU
    // jump_flag_i 仍用于清除流水线和 AXI 旧请求
    // 它不单独构成 BPU suspend 请求，因为该信号不表示 IFU PC 已切换到 BPU 可使用的新地址

`ifndef SYNTHESIS
`ifndef DISABLE_SV_ASSERTION
`ifndef VERILATOR
    // 发射级保存的条件分支恢复地址必须与执行级计算出的地址一致
    // 此断言用于发现预测字段与实际分支地址不一致的情况
    always @(*) begin
        #0;
        if ((rst_n === 1'b1) && enhanced_direct_cond_recovery &&
            direct_cond_recovery_fire && !interrupt_jump_flag_i) begin
            assert (cond_recovery_valid_i)
                else $error("direct conditional recovery without alternate payload");
            assert (cond_recovery_pc_i == resolved_jump_addr_i)
                else $error("direct conditional alternate address mismatch");
        end
    end

`endif
`endif
`endif

    generate
        if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_bpu
            enhanced_bpu #(
                .ENABLE_C           (ENABLE_C),
                .BPU_BTB_SETS       (BPU_BTB_SETS),
                .BPU_GSHARE_ENTRIES (BPU_GSHARE_ENTRIES),
                .BPU_GHR_BITS       (BPU_GHR_BITS),
                .ENABLE_BPU_LOOP_PRED(ENABLE_BPU_LOOP_PRED),
                .BPU_LOOP_ENTRIES    (BPU_LOOP_ENTRIES),
                .BPU_LOOP_TAG_WIDTH  (BPU_LOOP_TAG_WIDTH),
                .BPU_LOOP_COUNT_WIDTH(BPU_LOOP_COUNT_WIDTH),
                .BPU_ENH_RAS_DEPTH  (BPU_ENH_RAS_DEPTH),
                .ENABLE_BPU_TAGE    (ENABLE_BPU_TAGE),
                .BPU_TAGE_TABLES    (BPU_TAGE_TABLES),
                .BPU_TAGE_ENTRIES   (BPU_TAGE_ENTRIES),
                .BPU_TAGE_TAG_WIDTH (BPU_TAGE_TAG_WIDTH),
                .BPU_TAGE_HIST0     (BPU_TAGE_HIST0),
                .BPU_TAGE_HIST1     (BPU_TAGE_HIST1),
                .BPU_TAGE_HIST2     (BPU_TAGE_HIST2),
                .BPU_TAGE_HIST3     (BPU_TAGE_HIST3)
            ) u_enhanced_bpu (
                .clk              (clk),
                .rst_n            (rst_n),
                .pc_i             (enhanced_predict_pc),
                .pc_valid_i       (enhanced_pc_valid),
                .lookup_advance_i (bpu_lookup_advance),
                .suspend_after_jump_token_i(
                    bpu_suspend_after_jump_token),
                .cond_recovery_pc_i(cond_recovery_pc_i),
                .cond_recovery_ghr_i(cond_recovery_ghr_i),
                .cond_recovery_select_i(cond_recovery_select),
                .branch_taken_o   (branch_taken),
                .branch_addr_o    (branch_addr),
                .pred_taken_o     (pred_taken),
                .is_pred_branch_o (is_pred_branch),
                .is_pred_jalr_o   (is_pred_jalr),
                .pred_target_o    (pred_target),
                .pred_ghr_o       (pred_ghr),
                .fetch_meta_addr_push_i(fetch_meta_addr_push),
                .fetch_meta_addr_push_ptr_i(fetch_meta_addr_push_ptr),
                .fetch_meta_addr_rd_ptr_i(fetch_meta_addr_rd_ptr),
                .fetch_meta_inst_push_i(fetch_meta_inst_push),
                .fetch_meta_inst_wr_ptr_i(fetch_meta_inst_wr_ptr),
                .fetch_meta_inst_rd_ptr_i(fetch_meta_inst_rd_ptr),
                .fetch_meta_inst_empty_i(fetch_meta_inst_fifo_empty),
                .fetch_pred_taken_o(fetch_pred_taken),
                .fetch_is_pred_branch_o(fetch_is_pred_branch),
                .fetch_is_pred_jalr_o(fetch_is_pred_jalr),
                .fetch_pred_target_o(fetch_pred_target),
                .fetch_pred_ghr_o(fetch_pred_ghr),
                .update_valid_i   (bp_enh_update_valid_i),
                .update_pc_i      (bp_enh_update_pc_i),
                .update_target_i  (bp_enh_update_target_i),
                .update_next_i    (bp_enh_update_next_i),
                .update_kind_i    (bp_enh_update_kind_i),
                .real_taken_i     (bp_enh_update_taken_i),
                .update_backward_i(bp_update_backward_i),
                .update_ghr_i     (bp_enh_update_ghr_i)
            );
            assign jalr_req_hit = 1'b0;
            assign legacy_direct_predict = 1'b0;
            assign legacy_jalr_predict = 1'b0;
        end else if (ENABLE_BPU_LEGACY) begin : gen_legacy_bpu
            sbpu #(
                .ENABLE_RV64              (ENABLE_RV64),
                .ENABLE_C                 (ENABLE_C),
                .BPU_BHT_ENTRIES          (BPU_BHT_ENTRIES),
                .ENABLE_BPU_LOOP_PRED     (ENABLE_BPU_LOOP_PRED),
                .BPU_LOOP_ENTRIES         (BPU_LOOP_ENTRIES),
                .BPU_LOOP_TAG_WIDTH       (BPU_LOOP_TAG_WIDTH),
                .BPU_LOOP_COUNT_WIDTH     (BPU_LOOP_COUNT_WIDTH),
                .ENABLE_BPU_CORR_PRED     (ENABLE_BPU_CORR_PRED),
                .BPU_CORR_HISTORY_ENTRIES (BPU_CORR_HISTORY_ENTRIES),
                .BPU_CORR_HISTORY_BITS    (BPU_CORR_HISTORY_BITS),
                .BPU_CORR_PHT_ENTRIES     (BPU_CORR_PHT_ENTRIES),
                .BPU_JALR_ENTRIES         (BPU_JALR_ENTRIES),
                .BPU_RAS_DEPTH            (BPU_RAS_DEPTH)
            ) u_sbpu (
                .clk             (clk),
                .rst_n           (rst_n),
                .inst_i          (pred_inst_data),
                .inst_valid_i    (pred_inst_valid),
                .inst_len_2_i    (pred_inst_len_2),
                .pc_i            (pred_inst_addr),
                .request_pc_i(M_AXI_ARADDR),
                .direct_target_i (inst_direct_target),
                .jalr_hit_meta_i (inst_jalr_hit_meta),
                .fetch_meta_addr_push_i(fetch_meta_addr_push),
                .fetch_meta_addr_push_ptr_i(fetch_meta_addr_push_ptr),
                .fetch_meta_addr_rd_ptr_i(fetch_meta_addr_rd_ptr),
                .fetch_meta_inst_push_i(fetch_meta_inst_push),
                .fetch_meta_inst_wr_ptr_i(fetch_meta_inst_wr_ptr),
                .fetch_meta_inst_rd_ptr_i(fetch_meta_inst_rd_ptr),
                .fetch_meta_inst_empty_i(fetch_meta_inst_fifo_empty),
                .any_stall_i     (stall_predict),
                .bp_update_valid_i(bp_update_valid_i),
                .bp_update_pc_i   (bp_update_pc_i),
                .bp_update_taken_i(bp_update_taken_i),
                .bp_update_static_taken_i(bp_update_static_taken_i),
                .bp_update_backward_i(bp_update_backward_i),
                .jalr_update_valid_i(jalr_update_valid_i),
                .jalr_update_pc_i   (jalr_update_pc_i),
                .jalr_update_target_i(jalr_update_target_i),
                .branch_taken_o  (branch_taken),
                .branch_addr_o   (branch_addr),
                .direct_predict_o(legacy_direct_predict),
                .jalr_predict_o  (legacy_jalr_predict),
                .is_pred_branch_o(is_pred_branch),
                .is_pred_jalr_o  (is_pred_jalr),
                .pred_target_o   (pred_target),
                .jalr_request_hit_o(jalr_req_hit)
            );
            assign pred_taken = branch_taken;
            assign pred_ghr = {BPU_GHR_BITS{1'b0}};
            assign fetch_pred_taken = 1'b0;
            assign fetch_is_pred_branch = 1'b0;
            assign fetch_is_pred_jalr = 1'b0;
            assign fetch_pred_target = {`INST_ADDR_WIDTH{1'b0}};
            assign fetch_pred_ghr = {BPU_GHR_BITS{1'b0}};
        end else begin : gen_no_bpu
            // 未启用预测器时，EXU 为每个分支和跳转确定方向、目标地址和类别
            // 本分支将预测输出置零，不生成预测表或预测恢复控制
            assign branch_taken = 1'b0;
            assign branch_addr = {`INST_ADDR_WIDTH{1'b0}};
            assign is_pred_branch = 1'b0;
            assign is_pred_jalr = 1'b0;
            assign pred_taken = 1'b0;
            assign pred_ghr = {BPU_GHR_BITS{1'b0}};
            assign pred_target = {`INST_ADDR_WIDTH{1'b0}};
            assign fetch_pred_taken = 1'b0;
            assign fetch_is_pred_branch = 1'b0;
            assign fetch_is_pred_jalr = 1'b0;
            assign fetch_pred_target = {`INST_ADDR_WIDTH{1'b0}};
            assign fetch_pred_ghr = {BPU_GHR_BITS{1'b0}};
            assign jalr_req_hit = 1'b0;
            assign legacy_direct_predict = 1'b0;
            assign legacy_jalr_predict = 1'b0;
        end
    endgenerate

    generate
        if (ENABLE_BPU_ENHANCED && ENABLE_C) begin : gen_enhanced_c_fetch_meta_select
            assign pipe_pred_taken = pred_taken;
            assign pipe_is_pred_branch = is_pred_branch;
            assign pipe_is_pred_jalr = is_pred_jalr;
            assign pipe_pred_target = pred_target;
            assign pipe_pred_ghr = pred_ghr;

            // C 扩展模式在 c_stream 后进行预测，顺序预取请求可能已进入 AXI FIFO
            // 预测跳转时必须像普通刷新一样清除这些请求
            assign axi_jump_flag = jump_flag;
        end else if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_fetch_meta_select
            assign pipe_pred_taken = fetch_pred_taken;
            assign pipe_is_pred_branch = fetch_is_pred_branch;
            assign pipe_is_pred_jalr = fetch_is_pred_jalr;
            assign pipe_pred_target = fetch_pred_target;
            assign pipe_pred_ghr = fetch_pred_ghr;

            // 中断入口也会丢弃尚未返回的取指请求，避免旧路径的预测字段在中断入口之后到达
            assign axi_jump_flag = jump_flag_i | interrupt_jump_flag_i;
        end else begin : gen_legacy_fetch_meta_select
            assign pipe_pred_taken = pred_taken;
            assign pipe_is_pred_branch = is_pred_branch;
            assign pipe_is_pred_jalr = is_pred_jalr;
            assign pipe_pred_target = pred_target;
            assign pipe_pred_ghr = pred_ghr;

            assign axi_jump_flag = jump_flag;
        end
    endgenerate

    // IFetch 只管理 PC，不在本模块中加入额外 IFU 流水寄存器
    ifu_ifetch #(
        .ENABLE_C(ENABLE_C),
        // 固定宽度的五级流水使用 PC bank 保存预测/恢复地址；最后到达的
        // 分支方向只选择一个已登记的地址 bank，不再进入主 PC 寄存器的
        // 宽数据 mux。增强与传统预测器都只通过相同的预测接口驱动该结构。
        .ENABLE_DIRECT_PC_BANK(
            (PIPELINE_STAGES == 5) && !ENABLE_C &&
            (ENABLE_BPU_LEGACY || ENABLE_BPU_ENHANCED)
        )
    ) u_ifu_ifetch (
        .clk            (clk),
        .rst_n          (rst_n),
        .resolved_jump_flag_i(resolved_jump_flag_i),
        .bru_pc_redirect_i(bru_pc_redirect_i),
        .resolved_jump_addr_i(resolved_jump_addr_i),
        .cond_taken_redirect_i(cond_taken_redirect_i),
        .cond_rollback_redirect_i(cond_rollback_redirect_i),
        .direct_cond_pc_i(cond_recovery_pc_i),
        .interrupt_jump_flag_i(interrupt_jump_flag_i),
        .interrupt_jump_addr_i(interrupt_jump_addr_i),
        .direct_predict_flag_i(ifetch_direct_predict),
        .direct_predict_addr_i(inst_direct_target),
        .predict_jump_flag_i(ifetch_generic_predict),
        .predict_jump_addr_i(branch_addr),
        .stall_pc_i     (stall_pc),
        .axi_arready_i  (M_AXI_ARREADY),  // 连接AXI读地址通道准备好信号
        .pc_o           (pc),             // PC输出
        .pc_next_o      (pc_next),
        .normal_recovery_fire_i(normal_recovery_fire),
        .pc_sequential_o(),
        .normal_recovery_valid_o(bpu_suspend_after_jump_token),
        .pc_misaligned_o(pc_misaligned)   // 连接PC非对齐信号
    );

    // 实例化ifu_pipe模块
    ifu_pipe #(
        .PIPELINE_STAGES(PIPELINE_STAGES),
        .ENABLE_RV64(ENABLE_RV64),
        .ENABLE_C   (ENABLE_C),
        .ENABLE_BPU_ENHANCED(ENABLE_BPU_ENHANCED),
        .BPU_GHR_BITS(BPU_GHR_BITS)
    ) u_ifu_pipe (
        .clk             (clk),
        .rst_n           (rst_n),
        .inst_i          (pred_inst_data),    // 使用解压后的指令流
        .inst_addr_i     (pred_inst_addr),
        .inst_len_2_i    (pred_inst_len_2),
        .pred_taken_i    (pipe_pred_taken),
        .is_pred_branch_i(pipe_is_pred_branch),    // 连接预测分支信号
        .is_pred_jalr_i  (pipe_is_pred_jalr),
        .pred_target_i   (pipe_pred_target),
        .pred_ghr_i      (pipe_pred_ghr),
        .flush_flag_i    (flush_flag),
        .inst_valid_i    (pred_inst_valid),    // stream输出的有效信号
        .stall_i         (stall_if),          // 连接 IF 阶段 stall 信号
        .inst_o          (inst_o),            // 指令输出
        .inst_addr_o     (inst_addr_o),       // 指令地址输出
        .inst_len_2_o    (inst_len_2_o),
        .pred_taken_o    (pred_taken_r),
        .is_pred_branch_o(is_pred_branch_r),  // 连接预测分支信号输出
        .is_pred_jalr_o  (is_pred_jalr_r),
        .pred_target_o   (pred_target_r),
        .pred_ghr_o      (pred_ghr_r),
        .inst_valid_o    (inst_valid_o)       // 连接指令有效信号输出
    );

    generate
        if (ENABLE_C) begin : gen_c_stream
            ifu_c_stream u_ifu_c_stream (
                .clk            (clk),
                .rst_n          (rst_n),
                .flush_i        (jump_flag | flush_flag),
                .stall_i        (stall_if),
                .fetch_inst_i   (inst_data),
                .fetch_addr_i   (inst_addr),
                .fetch_valid_i  (inst_valid),
                .fetch_stall_o  (c_stream_fetch_stall),
                .inst_o         (pred_inst_data),
                .inst_addr_o    (pred_inst_addr),
                .inst_len_2_o   (pred_inst_len_2),
                .inst_valid_o   (pred_inst_valid)
            );
        end else begin : gen_no_c_stream
            assign pred_inst_data = inst_data;
            assign pred_inst_addr = inst_addr;
            assign pred_inst_len_2 = 1'b0;
            assign pred_inst_valid = inst_valid;
            assign c_stream_fetch_stall = 1'b0;
        end
    endgenerate

    // 将内部信号连接到输出端口
    assign is_pred_branch_o = is_pred_branch_r;
    assign is_pred_jalr_o = is_pred_jalr_r;
    assign pred_target_o = pred_target_r;
    assign pred_taken_o = pred_taken_r;
    assign pred_ghr_o = pred_ghr_r;

    // 实例化AXI主机模块
    ifu_axi_master #(
        .ID_WIDTH(`BUS_ID_WIDTH),
        .C_M_AXI_DATA_WIDTH(`BUS_DATA_WIDTH),
        .C_M_AXI_ADDR_WIDTH(`BUS_ADDR_WIDTH)
    ) u_ifu_axi_master (
        .clk              (clk),
        .rst_n            (rst_n),
        .stall_axi_i      (stall_fetch),
        .jump_flag_i      (axi_jump_flag),
        .pc_i             (pc),
        .read_resp_error_o(read_resp_error_o),
        .inst_data_o      (inst_data),          // 连接指令数据输出
        .inst_addr_o      (inst_addr),          // 连接指令地址输出
        .direct_target_o  (inst_direct_target),
        .jalr_request_hit_i(jalr_req_hit),
        .jalr_hit_meta_o  (inst_jalr_hit_meta),
        .inst_valid_o     (inst_valid),         // 连接指令有效信号输出
        .pc_stall_o       (axi_pc_stall),       // 连接 PC stall 信号输出
        .meta_addr_push_o(fetch_meta_addr_push),
        .meta_addr_push_ptr_o(fetch_meta_addr_push_ptr),
        .meta_addr_rd_ptr_o(fetch_meta_addr_rd_ptr),
        .meta_inst_push_o(fetch_meta_inst_push),
        .meta_inst_wr_ptr_o(fetch_meta_inst_wr_ptr),
        .meta_inst_rd_ptr_o(fetch_meta_inst_rd_ptr),
        .meta_inst_fifo_empty_o(fetch_meta_inst_fifo_empty),

        // AXI4-Full read address channel
        .M_AXI_ARID   (M_AXI_ARID),
        .M_AXI_ARADDR (M_AXI_ARADDR),
        .M_AXI_ARLEN  (M_AXI_ARLEN),
        .M_AXI_ARSIZE (M_AXI_ARSIZE),
        .M_AXI_ARBURST(M_AXI_ARBURST),
        .M_AXI_ARLOCK (M_AXI_ARLOCK),
        .M_AXI_ARCACHE(M_AXI_ARCACHE),
        .M_AXI_ARPROT (M_AXI_ARPROT),
        .M_AXI_ARQOS  (M_AXI_ARQOS),
        .M_AXI_ARVALID(M_AXI_ARVALID),
        .M_AXI_ARREADY(M_AXI_ARREADY),

        // AXI4-Full read data channel
        .M_AXI_RID   (M_AXI_RID),
        .M_AXI_RDATA (M_AXI_RDATA),
        .M_AXI_RRESP (M_AXI_RRESP),
        .M_AXI_RLAST (M_AXI_RLAST),
        .M_AXI_RVALID(M_AXI_RVALID),
        .M_AXI_RREADY(M_AXI_RREADY)
    );

endmodule
