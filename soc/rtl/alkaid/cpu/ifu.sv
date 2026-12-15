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

// 取指单元（IFU）顶层模块
// 功能：整合程序计数器（ifu_ifetch）、AXI4 取指主机（ifu_axi_master）、可选 RVC 压缩流整理器
//       （ifu_c_stream）、可选分支预测器（sbpu / enhanced_bpu）及 IF/ID 打拍级（ifu_pipe）。
//       执行级跳转修正与中断入口优先级高于分支预测，各扩展特性通过 generate 严格隔离。
module ifu #(
    parameter int PIPELINE_STAGES          = 5,    // 流水线级数（3/4/5）
    parameter bit ENABLE_RV64              = 1'b0, // 使能 RV64
    parameter bit ENABLE_C                 = 1'b0, // 使能 RVC 压缩指令扩展
    parameter int BPU_BHT_ENTRIES          = 32,   // 传统 BPU BHT 表项数
    parameter bit ENABLE_BPU_LOOP_PRED     = 1'b1, // 使能循环预测器
    parameter int BPU_LOOP_ENTRIES         = 8,    // 循环预测表项数
    parameter int BPU_LOOP_TAG_WIDTH       = 10,   // 循环预测标签位宽
    parameter int BPU_LOOP_COUNT_WIDTH     = 5,    // 循环计数器位宽
    parameter bit ENABLE_BPU_CORR_PRED     = 1'b1, // 使能相关预测器
    parameter int BPU_CORR_HISTORY_ENTRIES = 32,   // 相关历史表项数
    parameter int BPU_CORR_HISTORY_BITS    = 2,    // 相关历史位宽
    parameter int BPU_CORR_PHT_ENTRIES     = 128,  // 相关 PHT 表项数
    parameter int BPU_JALR_ENTRIES         = 8,    // JALR 目标缓存项数
    parameter int BPU_RAS_DEPTH            = 2,    // 传统 BPU 返回地址栈深度
    parameter bit ENABLE_BPU_LEGACY        = 1'b1, // 使能传统分支预测器（sbpu）
    parameter bit ENABLE_BPU_ENHANCED      = 1'b0, // 使能增强分支预测器（enhanced_bpu）
    parameter bit ENABLE_BPU_TAGE          = 1'b0, // 使能 TAGE 分支预测器
    parameter int BPU_BTB_SETS             = 128,  // 增强 BPU BTB 组数
    parameter int BPU_GSHARE_ENTRIES       = 128,  // 增强 BPU 双模态 BHT 表项数
    parameter int BPU_ENH_RAS_DEPTH        = 2,    // 增强 BPU 返回地址栈深度
    parameter int BPU_TAGE_TABLES          = 4,    // TAGE 表数量
    parameter int BPU_TAGE_ENTRIES         = 128,  // TAGE 单表项数
    parameter int BPU_TAGE_TAG_WIDTH       = 7,    // TAGE 标签位宽
    parameter int BPU_TAGE_HIST0           = 4,    // TAGE 表 0 历史长度
    parameter int BPU_TAGE_HIST1           = 8,    // TAGE 表 1 历史长度
    parameter int BPU_TAGE_HIST2           = 12,   // TAGE 表 2 历史长度
    parameter int BPU_TAGE_HIST3           = 16    // TAGE 表 3 历史长度
) (
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire [`INST_ADDR_WIDTH-1:0] reset_pc_i,               // 复位启动 PC

    // 来自控制单元与执行级的跳转、恢复及更新接口
    input  wire                        jump_flag_i,              // 流水线跳转冲刷标志
    input  wire [`INST_ADDR_WIDTH-1:0] jump_addr_i,              // 流水线跳转目标地址
    input  wire                        resolved_jump_flag_i,     // 执行级确认的通用跳转标志
    input  wire                        bru_pc_redirect_i,        // BRU 通用 PC 重定向标志
    input  wire [`INST_ADDR_WIDTH-1:0] resolved_jump_addr_i,     // BRU 通用跳转目标地址
    input  wire                        cond_taken_redirect_i,    // 条件分支实际跳转的专用恢复标志
    input  wire                        cond_rollback_redirect_i, // 条件分支实际不跳的专用恢复标志
    input  wire                        interrupt_jump_flag_i,    // 中断/异常跳转标志
    input  wire [`INST_ADDR_WIDTH-1:0] interrupt_jump_addr_i,    // 中断/异常入口地址
    input  wire [`INST_ADDR_WIDTH-1:0] jump_sequential_addr_i,   // 接口兼容保留端口
    input  wire                        cond_recovery_valid_i,    // 增强 BPU 条件分支恢复有效
    input  wire [`INST_ADDR_WIDTH-1:0] cond_recovery_pc_i,       // 增强 BPU 条件分支恢复 PC
    input  wire [`CU_BUS_WIDTH-1:0]    stall_flag_i,             // 流水线停顿与冲刷控制总线
    input  wire                        bp_update_valid_i,        // 传统 BPU 更新有效
    input  wire [`INST_ADDR_WIDTH-1:0] bp_update_pc_i,           // 传统 BPU 更新 PC
    input  wire                        bp_update_taken_i,        // 传统 BPU 实际跳转方向
    input  wire                        bp_update_static_taken_i, // 传统 BPU 静态预测方向
    input  wire                        bp_update_backward_i,     // 后向分支标志
    input  wire                        bp_enh_update_valid_i,    // 增强 BPU 更新有效
    input  wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_pc_i,       // 增强 BPU 更新 PC
    input  wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_target_i,   // 增强 BPU 更新目标地址
    input  wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_next_i,     // 增强 BPU 更新顺序地址
    input  wire [`BP_KIND_WIDTH-1:0]   bp_enh_update_kind_i,     // 增强 BPU 更新分支类别
    input  wire                        bp_enh_update_taken_i,    // 增强 BPU 更新实际方向
    input  wire                        jalr_update_valid_i,      // JALR 目标缓存更新有效
    input  wire [`INST_ADDR_WIDTH-1:0] jalr_update_pc_i,         // JALR 更新 PC
    input  wire [`INST_ADDR_WIDTH-1:0] jalr_update_target_i,     // JALR 更新目标地址

    // 输出到 ID 阶段的取指与预测结果
    output wire [`INST_DATA_WIDTH-1:0] inst_o,                   // 输出指令内容
    output wire [`INST_ADDR_WIDTH-1:0] inst_addr_o,              // 输出指令地址
    output wire                        inst_len_2_o,             // 输出压缩指令标志
    output wire                        read_resp_error_o,        // AXI 读响应错误标志
    output wire                        pred_taken_o,             // 预测跳转标志
    output wire                        is_pred_branch_o,         // 预测条件分支标志
    output wire                        is_pred_jalr_o,           // 预测 JALR 标志
    output wire [`INST_ADDR_WIDTH-1:0] pred_target_o,            // 预测目标地址
    output wire                        inst_valid_o,             // 输出指令有效标志

    // AXI4-Full 读地址通道
    output wire [`BUS_ID_WIDTH-1:0]    M_AXI_ARID,
    output wire [`INST_ADDR_WIDTH-1:0] M_AXI_ARADDR,
    output wire [7:0]                  M_AXI_ARLEN,
    output wire [2:0]                  M_AXI_ARSIZE,
    output wire [1:0]                  M_AXI_ARBURST,
    output wire                        M_AXI_ARLOCK,
    output wire [3:0]                  M_AXI_ARCACHE,
    output wire [2:0]                  M_AXI_ARPROT,
    output wire [3:0]                  M_AXI_ARQOS,
    output wire                        M_AXI_ARVALID,
    input  wire                        M_AXI_ARREADY,

    // AXI4-Full 读数据通道
    input  wire [`BUS_ID_WIDTH-1:0]    M_AXI_RID,
    input  wire [`BUS_DATA_WIDTH-1:0]  M_AXI_RDATA,
    input  wire [1:0]                  M_AXI_RRESP,
    input  wire                        M_AXI_RLAST,
    input  wire                        M_AXI_RVALID,
    output wire                        M_AXI_RREADY,

    // ITCM 直连只读接口（单周期零气泡取指）
    output wire                        itcm_req_o,               // ITCM 读请求有效
    output wire [`ITCM_ADDR_WIDTH-1:0] itcm_addr_o,              // ITCM 局部字节地址
    input  wire                        itcm_gnt_i,               // ITCM 读请求授权
    input  wire [`BUS_DATA_WIDTH-1:0]  itcm_rdata_i,             // ITCM 读返回数据
    input  wire                        itcm_rvalid_i             // ITCM 读返回有效
);

    // 内部配置派生参数，用于子模块精准 generate 隔离
    localparam bit ENABLE_ANY_BPU = ENABLE_BPU_LEGACY || ENABLE_BPU_ENHANCED;
    localparam bit USE_FIXED_LEGACY_PREDICTION_TOKENS =
        ENABLE_BPU_LEGACY && !ENABLE_BPU_ENHANCED && !ENABLE_C;
    localparam bit ENHANCED_DIRECT_COND_RECOVERY =
        ENABLE_BPU_ENHANCED && !ENABLE_C;

    // PC 与取指数据内部连线
    logic [`INST_ADDR_WIDTH-1:0] pc;
    logic [`INST_ADDR_WIDTH-1:0] pc_next;
    logic [`INST_ADDR_WIDTH-1:0] pc_sequential;
    logic [`INST_DATA_WIDTH-1:0] inst_data;
    logic [`INST_ADDR_WIDTH-1:0] inst_addr;
    logic [`INST_ADDR_WIDTH-1:0] inst_direct_target;
    logic                        inst_jalr_hit_meta;
    logic                        jalr_req_hit;
    logic                        inst_valid;
    logic [`INST_DATA_WIDTH-1:0] pred_inst_data;
    logic [`INST_ADDR_WIDTH-1:0] pred_inst_addr;
    logic                        pred_inst_len_2;
    logic                        pred_inst_valid;
    logic                        c_stream_fetch_stall;

    // 分支预测内部连线
    logic                        branch_taken;
    logic [`INST_ADDR_WIDTH-1:0] branch_addr;
    logic                        legacy_direct_predict;
    logic                        legacy_jalr_predict;
    logic                        ifetch_direct_predict;
    logic                        ifetch_generic_predict;
    logic                        is_pred_branch;
    logic                        is_pred_branch_r;
    logic                        is_pred_jalr;
    logic                        is_pred_jalr_r;
    logic                        pred_taken;
    logic                        pred_taken_r;

    logic [`INST_ADDR_WIDTH-1:0] pred_target;
    logic [`INST_ADDR_WIDTH-1:0] pred_target_r;
    logic                        fetch_pred_taken;
    logic                        fetch_is_pred_branch;
    logic                        fetch_is_pred_jalr;
    logic [`INST_ADDR_WIDTH-1:0] fetch_pred_target;
    logic                        pipe_pred_taken;
    logic                        pipe_is_pred_branch;
    logic                        pipe_is_pred_jalr;
    logic [`INST_ADDR_WIDTH-1:0] pipe_pred_target;
    logic                        axi_jump_flag;
    logic [`INST_ADDR_WIDTH-1:0] enhanced_predict_pc;
    logic                        enhanced_pc_valid;

    // u_ifu_axi_master 与 u_ifu_tcm_router 之间的内部 AXI4-Full 读通道连线
    logic [`BUS_ID_WIDTH-1:0]    ifu_arid;
    logic [`INST_ADDR_WIDTH-1:0] ifu_araddr;
    logic [7:0]                  ifu_arlen;
    logic [2:0]                  ifu_arsize;
    logic [1:0]                  ifu_arburst;
    logic                        ifu_arlock;
    logic [3:0]                  ifu_arcache;
    logic [2:0]                  ifu_arprot;
    logic [3:0]                  ifu_arqos;
    logic                        ifu_arvalid;
    logic                        ifu_arready;
    logic [`BUS_ID_WIDTH-1:0]    ifu_rid;
    logic [`BUS_DATA_WIDTH-1:0]  ifu_rdata;
    logic [1:0]                  ifu_rresp;
    logic                        ifu_rlast;
    logic                        ifu_rvalid;
    logic                        ifu_rready;

    // AXI 主机同步给预测器的 FIFO 元数据指针
    logic                        fetch_meta_addr_push;
    logic                        fetch_meta_addr_push_ptr;
    logic                        fetch_meta_addr_rd_ptr;
    logic                        fetch_meta_inst_push;
    logic                        fetch_meta_inst_wr_ptr;
    logic                        fetch_meta_inst_rd_ptr;
    logic                        fetch_meta_inst_fifo_empty;

    // 停顿、冲刷与恢复控制连线
    logic                        jump_flag;
    logic [`INST_ADDR_WIDTH-1:0] jump_addr;
    logic                        pc_misaligned;
    logic                        axi_pc_stall;
    logic                        stall_if;
    logic                        flush_flag;
    logic                        stall_fetch;
    logic                        stall_predict;
    logic                        stall_pc;
    logic                        normal_lookup_advance;
    logic                        normal_recovery_fire;
    logic                        bpu_suspend_after_jump_token;
    logic                        bpu_lookup_advance;
    logic                        cond_recovery_select;
    logic                        direct_cond_recovery_fire;

    // 定宽遗留预测器通过独立直接预测通道驱动 IFetch，其余模式走通用预测通道
    assign ifetch_direct_predict =
        USE_FIXED_LEGACY_PREDICTION_TOKENS ? legacy_direct_predict : 1'b0;
    assign ifetch_generic_predict =
        USE_FIXED_LEGACY_PREDICTION_TOKENS ? legacy_jalr_predict : branch_taken;

    assign jump_flag             = jump_flag_i | branch_taken;
    assign jump_addr             = jump_flag_i ? jump_addr_i : branch_addr;
    assign stall_if              = stall_flag_i[`CU_STALL_IF];
    assign flush_flag            = stall_flag_i[`CU_FLUSH];
    assign stall_fetch           = stall_if | pc_misaligned | c_stream_fetch_stall;
    assign stall_predict         = stall_if | pc_misaligned;
    assign stall_pc              = stall_fetch || axi_pc_stall;
    assign normal_lookup_advance = !stall_pc && ifu_arready;
    assign normal_recovery_fire  = interrupt_jump_flag_i || bru_pc_redirect_i;
    assign bpu_lookup_advance    = normal_lookup_advance;

    // !ENABLE_C 模式下 enhanced_pc_valid 仅门控预测输出，而 u_ifu_ifetch 中
    // interrupt/cond_recovery/resolved_jump 均严格高于 predict_jump_flag_i；
    // 去掉冗余的 !jump_flag_i 可将 bru_flush_flag 从 pc_bank_sel_r 的关键路径中移除两级 LUT
    assign enhanced_pc_valid = ENABLE_C ?
        (pred_inst_valid && !jump_flag_i && !flush_flag) :
        (!stall_pc);
    assign enhanced_predict_pc = ENABLE_C ? pred_inst_addr : pc;

    assign direct_cond_recovery_fire =
        cond_taken_redirect_i || cond_rollback_redirect_i;
    // 中断发生时 normal_recovery_fire 必置位，下一拍 suspend_after_jump_token_i 会屏蔽预测输出并覆写 BPU 状态；
    // 省去 !interrupt_jump_flag_i 门控以切断中断路径至 query_pc_q/CE 的关键组合链
    assign cond_recovery_select =
        ENHANCED_DIRECT_COND_RECOVERY && direct_cond_recovery_fire;

`ifndef SYNTHESIS
`ifndef DISABLE_SV_ASSERTION
`ifndef VERILATOR
    always @(*) begin
        #0;
        if ((rst_n === 1'b1) && ENHANCED_DIRECT_COND_RECOVERY &&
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

    // 分支预测器例化：按参数三选一（增强 BPU / 传统 SBPU / 无预测器）
    generate
        if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_bpu
            enhanced_bpu #(
                .ENABLE_C             (ENABLE_C),
                .BPU_BTB_SETS         (BPU_BTB_SETS),
                .BPU_GSHARE_ENTRIES   (BPU_GSHARE_ENTRIES),
                .ENABLE_BPU_LOOP_PRED (ENABLE_BPU_LOOP_PRED),
                .BPU_LOOP_ENTRIES     (BPU_LOOP_ENTRIES),
                .BPU_LOOP_TAG_WIDTH   (BPU_LOOP_TAG_WIDTH),
                .BPU_LOOP_COUNT_WIDTH (BPU_LOOP_COUNT_WIDTH),
                .BPU_ENH_RAS_DEPTH    (BPU_ENH_RAS_DEPTH),
                .ENABLE_BPU_TAGE      (ENABLE_BPU_TAGE),
                .BPU_TAGE_TABLES      (BPU_TAGE_TABLES),
                .BPU_TAGE_ENTRIES     (BPU_TAGE_ENTRIES),
                .BPU_TAGE_TAG_WIDTH   (BPU_TAGE_TAG_WIDTH),
                .BPU_TAGE_HIST0       (BPU_TAGE_HIST0),
                .BPU_TAGE_HIST1       (BPU_TAGE_HIST1),
                .BPU_TAGE_HIST2       (BPU_TAGE_HIST2),
                .BPU_TAGE_HIST3       (BPU_TAGE_HIST3)
            ) u_enhanced_bpu (
                .clk                        (clk),
                .rst_n                      (rst_n),
                .reset_pc_i                 (reset_pc_i),
                .pc_i                       (enhanced_predict_pc),
                .pc_valid_i                 (enhanced_pc_valid),
                .lookup_advance_i           (bpu_lookup_advance),
                .suspend_after_jump_token_i (bpu_suspend_after_jump_token),
                .cond_recovery_pc_i         (cond_recovery_pc_i),
                .cond_recovery_taken_i      (cond_taken_redirect_i),
                .cond_recovery_select_i     (cond_recovery_select),
                .branch_taken_o             (branch_taken),
                .branch_addr_o              (branch_addr),
                .pred_taken_o               (pred_taken),
                .is_pred_branch_o           (is_pred_branch),
                .is_pred_jalr_o             (is_pred_jalr),
                .pred_target_o              (pred_target),
                .fetch_meta_addr_push_i     (fetch_meta_addr_push),
                .fetch_meta_addr_push_ptr_i (fetch_meta_addr_push_ptr),
                .fetch_meta_addr_rd_ptr_i   (fetch_meta_addr_rd_ptr),
                .fetch_meta_inst_push_i     (fetch_meta_inst_push),
                .fetch_meta_inst_wr_ptr_i   (fetch_meta_inst_wr_ptr),
                .fetch_meta_inst_rd_ptr_i   (fetch_meta_inst_rd_ptr),
                .fetch_meta_inst_empty_i    (fetch_meta_inst_fifo_empty),
                .fetch_pred_taken_o         (fetch_pred_taken),
                .fetch_is_pred_branch_o     (fetch_is_pred_branch),
                .fetch_is_pred_jalr_o       (fetch_is_pred_jalr),
                .fetch_pred_target_o        (fetch_pred_target),
                .update_valid_i             (bp_enh_update_valid_i),
                .update_pc_i                (bp_enh_update_pc_i),
                .update_target_i            (bp_enh_update_target_i),
                .update_next_i              (bp_enh_update_next_i),
                .update_kind_i              (bp_enh_update_kind_i),
                .real_taken_i               (bp_enh_update_taken_i),
                .update_backward_i          (bp_update_backward_i)
            );
            assign jalr_req_hit          = 1'b0;
            assign legacy_direct_predict = 1'b0;
            assign legacy_jalr_predict   = 1'b0;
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
                .clk                        (clk),
                .rst_n                      (rst_n),
                .inst_i                     (pred_inst_data),
                .inst_valid_i               (pred_inst_valid),
                .inst_len_2_i               (pred_inst_len_2),
                .pc_i                       (pred_inst_addr),
                .request_pc_i               (ifu_araddr),
                .direct_target_i            (inst_direct_target),
                .jalr_hit_meta_i            (inst_jalr_hit_meta),
                .fetch_meta_addr_push_i     (fetch_meta_addr_push),
                .fetch_meta_addr_push_ptr_i (fetch_meta_addr_push_ptr),
                .fetch_meta_addr_rd_ptr_i   (fetch_meta_addr_rd_ptr),
                .fetch_meta_inst_push_i     (fetch_meta_inst_push),
                .fetch_meta_inst_wr_ptr_i   (fetch_meta_inst_wr_ptr),
                .fetch_meta_inst_rd_ptr_i   (fetch_meta_inst_rd_ptr),
                .fetch_meta_inst_empty_i    (fetch_meta_inst_fifo_empty),
                .any_stall_i                (stall_predict),
                .bp_update_valid_i          (bp_update_valid_i),
                .bp_update_pc_i             (bp_update_pc_i),
                .bp_update_taken_i          (bp_update_taken_i),
                .bp_update_static_taken_i   (bp_update_static_taken_i),
                .bp_update_backward_i       (bp_update_backward_i),
                .jalr_update_valid_i        (jalr_update_valid_i),
                .jalr_update_pc_i           (jalr_update_pc_i),
                .jalr_update_target_i       (jalr_update_target_i),
                .branch_taken_o             (branch_taken),
                .branch_addr_o              (branch_addr),
                .direct_predict_o           (legacy_direct_predict),
                .jalr_predict_o             (legacy_jalr_predict),
                .is_pred_branch_o           (is_pred_branch),
                .is_pred_jalr_o             (is_pred_jalr),
                .pred_target_o              (pred_target),
                .jalr_request_hit_o         (jalr_req_hit)
            );
            assign pred_taken           = branch_taken;
            assign fetch_pred_taken     = 1'b0;
            assign fetch_is_pred_branch = 1'b0;
            assign fetch_is_pred_jalr   = 1'b0;
            assign fetch_pred_target    = {`INST_ADDR_WIDTH{1'b0}};
        end else begin : gen_no_bpu
            // 未启用预测器时所有预测输出置零，零额外面积开销
            assign branch_taken          = 1'b0;
            assign branch_addr           = {`INST_ADDR_WIDTH{1'b0}};
            assign is_pred_branch        = 1'b0;
            assign is_pred_jalr          = 1'b0;
            assign pred_taken            = 1'b0;
            assign pred_target           = {`INST_ADDR_WIDTH{1'b0}};
            assign fetch_pred_taken      = 1'b0;
            assign fetch_is_pred_branch  = 1'b0;
            assign fetch_is_pred_jalr    = 1'b0;
            assign fetch_pred_target     = {`INST_ADDR_WIDTH{1'b0}};
            assign jalr_req_hit          = 1'b0;
            assign legacy_direct_predict = 1'b0;
            assign legacy_jalr_predict   = 1'b0;
        end
    endgenerate

    // 选择送入 IF/ID 级的预测元数据与送入 AXI 主机的跳转冲刷标志
    generate
        if (ENABLE_BPU_ENHANCED && ENABLE_C) begin : gen_enhanced_c_fetch_meta_select
            assign pipe_pred_taken     = pred_taken;
            assign pipe_is_pred_branch = is_pred_branch;
            assign pipe_is_pred_jalr   = is_pred_jalr;
            assign pipe_pred_target    = pred_target;
            assign axi_jump_flag       = jump_flag;
        end else if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_fetch_meta_select
            assign pipe_pred_taken     = fetch_pred_taken;
            assign pipe_is_pred_branch = fetch_is_pred_branch;
            assign pipe_is_pred_jalr   = fetch_is_pred_jalr;
            assign pipe_pred_target    = fetch_pred_target;
            assign axi_jump_flag       = jump_flag_i | interrupt_jump_flag_i;
        end else begin : gen_legacy_fetch_meta_select
            assign pipe_pred_taken     = pred_taken;
            assign pipe_is_pred_branch = is_pred_branch;
            assign pipe_is_pred_jalr   = is_pred_jalr;
            assign pipe_pred_target    = pred_target;
            assign axi_jump_flag       = jump_flag;
        end
    endgenerate

    // 程序计数器模块例化
    ifu_ifetch #(
        .ENABLE_C              (ENABLE_C),
        .ENABLE_DIRECT_PC_BANK ((PIPELINE_STAGES == 5) && !ENABLE_C && ENABLE_ANY_BPU),
        .ENABLE_BPU            (ENABLE_ANY_BPU),
        .ENABLE_DIRECT_PREDICT (USE_FIXED_LEGACY_PREDICTION_TOKENS),
        .ENABLE_COND_RECOVERY  (ENHANCED_DIRECT_COND_RECOVERY)
    ) u_ifu_ifetch (
        .clk                      (clk),
        .rst_n                    (rst_n),
        .reset_pc_i               (reset_pc_i),
        .resolved_jump_flag_i     (resolved_jump_flag_i),
        .bru_pc_redirect_i        (bru_pc_redirect_i),
        .resolved_jump_addr_i     (resolved_jump_addr_i),
        .cond_taken_redirect_i    (cond_taken_redirect_i),
        .cond_rollback_redirect_i (cond_rollback_redirect_i),
        .direct_cond_pc_i         (cond_recovery_pc_i),
        .interrupt_jump_flag_i    (interrupt_jump_flag_i),
        .interrupt_jump_addr_i    (interrupt_jump_addr_i),
        .direct_predict_flag_i    (ifetch_direct_predict),
        .direct_predict_addr_i    (inst_direct_target),
        .predict_jump_flag_i      (ifetch_generic_predict),
        .predict_jump_addr_i      (branch_addr),
        .stall_pc_i               (stall_pc),
        .axi_arready_i            (ifu_arready),
        .pc_o                     (pc),
        .pc_next_o                (pc_next),
        .normal_recovery_fire_i   (normal_recovery_fire),
        .pc_sequential_o          (pc_sequential),
        .normal_recovery_valid_o  (bpu_suspend_after_jump_token),
        .pc_misaligned_o          (pc_misaligned)
    );

    // IF/ID 打拍级例化
    ifu_pipe #(
        .PIPELINE_STAGES     (PIPELINE_STAGES),
        .ENABLE_RV64         (ENABLE_RV64),
        .ENABLE_C            (ENABLE_C),
        .ENABLE_BPU_ENHANCED (ENABLE_BPU_ENHANCED),
        .ENABLE_BPU          (ENABLE_ANY_BPU)
    ) u_ifu_pipe (
        .clk              (clk),
        .rst_n            (rst_n),
        .inst_i           (pred_inst_data),
        .inst_addr_i      (pred_inst_addr),
        .inst_len_2_i     (pred_inst_len_2),
        .pred_taken_i     (pipe_pred_taken),
        .is_pred_branch_i (pipe_is_pred_branch),
        .is_pred_jalr_i   (pipe_is_pred_jalr),
        .pred_target_i    (pipe_pred_target),
        .flush_flag_i     (flush_flag),
        .inst_valid_i     (pred_inst_valid),
        .stall_i          (stall_if),
        .inst_o           (inst_o),
        .inst_addr_o      (inst_addr_o),
        .inst_len_2_o     (inst_len_2_o),
        .pred_taken_o     (pred_taken_r),
        .is_pred_branch_o (is_pred_branch_r),
        .is_pred_jalr_o   (is_pred_jalr_r),
        .pred_target_o    (pred_target_r),
        .inst_valid_o     (inst_valid_o)
    );

    // 可选 RVC 压缩指令流整理器
    generate
        if (ENABLE_C) begin : gen_c_stream
            ifu_c_stream u_ifu_c_stream (
                .clk           (clk),
                .rst_n         (rst_n),
                .flush_i       (jump_flag | flush_flag),
                .stall_i       (stall_if),
                .fetch_inst_i  (inst_data),
                .fetch_addr_i  (inst_addr),
                .fetch_valid_i (inst_valid),
                .fetch_stall_o (c_stream_fetch_stall),
                .inst_o        (pred_inst_data),
                .inst_addr_o   (pred_inst_addr),
                .inst_len_2_o  (pred_inst_len_2),
                .inst_valid_o  (pred_inst_valid)
            );
        end else begin : gen_no_c_stream
            assign pred_inst_data       = inst_data;
            assign pred_inst_addr       = inst_addr;
            assign pred_inst_len_2      = 1'b0;
            assign pred_inst_valid      = inst_valid;
            assign c_stream_fetch_stall = 1'b0;
        end
    endgenerate

    // 预测输出端口连接
    assign is_pred_branch_o = is_pred_branch_r;
    assign is_pred_jalr_o   = is_pred_jalr_r;
    assign pred_target_o    = pred_target_r;
    assign pred_taken_o     = pred_taken_r;

    // AXI4 取指主机模块例化
    ifu_axi_master #(
        .ID_WIDTH             (`BUS_ID_WIDTH),
        .C_M_AXI_DATA_WIDTH   (`BUS_DATA_WIDTH),
        .C_M_AXI_ADDR_WIDTH   (`BUS_ADDR_WIDTH),
        .ENABLE_C             (ENABLE_C),
        .ENABLE_DIRECT_TARGET (USE_FIXED_LEGACY_PREDICTION_TOKENS),
        .ENABLE_JALR_META     (USE_FIXED_LEGACY_PREDICTION_TOKENS)
    ) u_ifu_axi_master (
        .clk                    (clk),
        .rst_n                  (rst_n),
        .stall_axi_i            (stall_fetch),
        .jump_flag_i            (axi_jump_flag),
        .pc_i                   (pc),
        .read_resp_error_o      (read_resp_error_o),
        .inst_data_o            (inst_data),
        .inst_addr_o            (inst_addr),
        .direct_target_o        (inst_direct_target),
        .jalr_request_hit_i     (jalr_req_hit),
        .jalr_hit_meta_o        (inst_jalr_hit_meta),
        .inst_valid_o           (inst_valid),
        .pc_stall_o             (axi_pc_stall),
        .meta_addr_push_o       (fetch_meta_addr_push),
        .meta_addr_push_ptr_o   (fetch_meta_addr_push_ptr),
        .meta_addr_rd_ptr_o     (fetch_meta_addr_rd_ptr),
        .meta_inst_push_o       (fetch_meta_inst_push),
        .meta_inst_wr_ptr_o     (fetch_meta_inst_wr_ptr),
        .meta_inst_rd_ptr_o     (fetch_meta_inst_rd_ptr),
        .meta_inst_fifo_empty_o (fetch_meta_inst_fifo_empty),

        // AXI4-Full 读地址通道（接入本地 ITCM/AXI 路由器）
        .M_AXI_ARID    (ifu_arid),
        .M_AXI_ARADDR  (ifu_araddr),
        .M_AXI_ARLEN   (ifu_arlen),
        .M_AXI_ARSIZE  (ifu_arsize),
        .M_AXI_ARBURST (ifu_arburst),
        .M_AXI_ARLOCK  (ifu_arlock),
        .M_AXI_ARCACHE (ifu_arcache),
        .M_AXI_ARPROT  (ifu_arprot),
        .M_AXI_ARQOS   (ifu_arqos),
        .M_AXI_ARVALID (ifu_arvalid),
        .M_AXI_ARREADY (ifu_arready),

        // AXI4-Full 读数据通道（接入本地 ITCM/AXI 路由器）
        .M_AXI_RID     (ifu_rid),
        .M_AXI_RDATA   (ifu_rdata),
        .M_AXI_RRESP   (ifu_rresp),
        .M_AXI_RLAST   (ifu_rlast),
        .M_AXI_RVALID  (ifu_rvalid),
        .M_AXI_RREADY  (ifu_rready)
    );

    // ITCM/AXI 取指路由模块例化：命中 ITCM 走单周期直连，否则透传至外部 AXI
    ifu_tcm_router #(
        .ID_WIDTH   (`BUS_ID_WIDTH),
        .ADDR_WIDTH (`INST_ADDR_WIDTH),
        .DATA_WIDTH (`BUS_DATA_WIDTH)
    ) u_ifu_tcm_router (
        .clk           (clk),
        .rst_n         (rst_n),

        // 上游 AXI 从端（连接 u_ifu_axi_master）
        .S_AXI_ARID    (ifu_arid),
        .S_AXI_ARADDR  (ifu_araddr),
        .S_AXI_ARLEN   (ifu_arlen),
        .S_AXI_ARSIZE  (ifu_arsize),
        .S_AXI_ARBURST (ifu_arburst),
        .S_AXI_ARLOCK  (ifu_arlock),
        .S_AXI_ARCACHE (ifu_arcache),
        .S_AXI_ARPROT  (ifu_arprot),
        .S_AXI_ARQOS   (ifu_arqos),
        .S_AXI_ARVALID (ifu_arvalid),
        .S_AXI_ARREADY (ifu_arready),
        .S_AXI_RID     (ifu_rid),
        .S_AXI_RDATA   (ifu_rdata),
        .S_AXI_RRESP   (ifu_rresp),
        .S_AXI_RLAST   (ifu_rlast),
        .S_AXI_RVALID  (ifu_rvalid),
        .S_AXI_RREADY  (ifu_rready),

        // 下游 AXI 主端（连接外部系统总线）
        .M_AXI_ARID    (M_AXI_ARID),
        .M_AXI_ARADDR  (M_AXI_ARADDR),
        .M_AXI_ARLEN   (M_AXI_ARLEN),
        .M_AXI_ARSIZE  (M_AXI_ARSIZE),
        .M_AXI_ARBURST (M_AXI_ARBURST),
        .M_AXI_ARLOCK  (M_AXI_ARLOCK),
        .M_AXI_ARCACHE (M_AXI_ARCACHE),
        .M_AXI_ARPROT  (M_AXI_ARPROT),
        .M_AXI_ARQOS   (M_AXI_ARQOS),
        .M_AXI_ARVALID (M_AXI_ARVALID),
        .M_AXI_ARREADY (M_AXI_ARREADY),
        .M_AXI_RID     (M_AXI_RID),
        .M_AXI_RDATA   (M_AXI_RDATA),
        .M_AXI_RRESP   (M_AXI_RRESP),
        .M_AXI_RLAST   (M_AXI_RLAST),
        .M_AXI_RVALID  (M_AXI_RVALID),
        .M_AXI_RREADY  (M_AXI_RREADY),

        // ITCM 直连只读接口
        .itcm_req_o    (itcm_req_o),
        .itcm_addr_o   (itcm_addr_o),
        .itcm_gnt_i    (itcm_gnt_i),
        .itcm_rdata_i  (itcm_rdata_i),
        .itcm_rvalid_i (itcm_rvalid_i)
    );

endmodule
