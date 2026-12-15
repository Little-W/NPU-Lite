/*
 The MIT License (MIT)

 Copyright (c) 2025 Yusen Wang @yusen.w@qq.com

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

/* 增强 BPU 使用 BTB、全局历史、gshare、RAS 和可选 TAGE 表预测控制流
 * BPU 将预测查询与训练写入分开，使取指查询不等待训练更新
 * 未启用的预测表不会生成硬件，索引计算与标签比较在同一周期并行完成
 */
module enhanced_bpu #(
    parameter bit ENABLE_C              = 1'b0,
    parameter int BPU_BTB_SETS          = 128,
    parameter int BPU_GSHARE_ENTRIES    = 256,
    parameter bit ENABLE_BPU_LOOP_PRED  = 1'b1,
    parameter int BPU_LOOP_ENTRIES      = 8,
    parameter int BPU_LOOP_TAG_WIDTH    = 10,
    parameter int BPU_LOOP_COUNT_WIDTH  = 5,
    parameter int BPU_ENH_RAS_DEPTH     = 2,
    parameter bit ENABLE_BPU_TAGE       = 1'b0,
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
    input wire [`INST_ADDR_WIDTH-1:0] reset_pc_i, // 复位启动 PC

    // pc_i 是 IFU 已寄存的取指 PC，压缩指令模式直接用它查询预测表
    input wire [`INST_ADDR_WIDTH-1:0] pc_i,
    input wire                        pc_valid_i,
    // AXI 读地址握手成功时，lookup_advance_i 允许固定宽度模式的查询状态前进
    input wire                        lookup_advance_i,
    // IFU 在上一时钟沿将取指 PC 改为预测错误修正地址或中断入口时，置位该标记
    // 该标记覆盖 BRU 对预测目标、JAL、JALR 和 fence 的跳转地址修正，也覆盖中断入口切换
    // 条件分支仅发生方向预测错误时使用专用恢复输入，不使用该标记
    // 固定宽度模式收到该标记后暂停一个查询周期，并将已寄存 IFU PC 的 PC+4 写入查询状态
    // 当前 BRU 的地址和控制不参与 query_pc_q 更新，也不参与预测表读地址选择
    input wire                        suspend_after_jump_token_i,
    // 条件分支方向预测错误时，发射级寄存器提供该分支实际应取的下一条地址
    // 该地址不经过 BRU 的跳转地址总线，因此 BPU 可以立即更新 query_pc_q
    input wire [`INST_ADDR_WIDTH-1:0] cond_recovery_pc_i,
    // 条件分支方向预测错误时，IFU 提供该分支的实际跳转方向（1 表示实际跳转）
    input wire                        cond_recovery_taken_i,
    // 条件分支方向预测错误时，IFU 置位该信号
    // BPU 在同一时钟沿采样 cond_recovery_pc_i 和 cond_recovery_taken_i
    // 下一周期 BPU 从条件分支实际下一条地址开始查询
    input wire                        cond_recovery_select_i,
    output wire                        branch_taken_o,
    output wire [`INST_ADDR_WIDTH-1:0] branch_addr_o,
    output wire                        pred_taken_o,
    output wire                        is_pred_branch_o,
    output wire                        is_pred_jalr_o,
    output wire [`INST_ADDR_WIDTH-1:0] pred_target_o,

    // 固定宽度模式在 AXI 读地址握手时保存该地址的预测方向、控制流类别和目标地址
    // AXI 地址 FIFO 与指令 FIFO 只传递双槽编号和握手状态
    // 指令返回时，BPU 用槽编号取回对应预测字段，避免在 IFU FIFO 中重复存储完整预测信息
    input wire                         fetch_meta_addr_push_i,
    input wire                         fetch_meta_addr_push_ptr_i,
    input wire                         fetch_meta_addr_rd_ptr_i,
    input wire                         fetch_meta_inst_push_i,
    input wire                         fetch_meta_inst_wr_ptr_i,
    input wire                         fetch_meta_inst_rd_ptr_i,
    input wire                         fetch_meta_inst_empty_i,
    output wire                        fetch_pred_taken_o,
    output wire                        fetch_is_pred_branch_o,
    output wire                        fetch_is_pred_jalr_o,
    output wire [`INST_ADDR_WIDTH-1:0] fetch_pred_target_o,

    input wire                        update_valid_i,
    input wire [`INST_ADDR_WIDTH-1:0] update_pc_i,
    input wire [`INST_ADDR_WIDTH-1:0] update_target_i,
    input wire [`INST_ADDR_WIDTH-1:0] update_next_i,
    input wire [`BP_KIND_WIDTH-1:0]   update_kind_i,
    input wire                        real_taken_i,
    input wire                        update_backward_i
);
    localparam int BTB_SETS_REQ = (BPU_BTB_SETS < 2) ? 2 : BPU_BTB_SETS;
    localparam int BTB_INDEX_WIDTH = $clog2(BTB_SETS_REQ);
    localparam int BTB_SETS = (1 << BTB_INDEX_WIDTH);
    // 非压缩模式且 BTB 为 128 项时，BTB 使用固定的折叠索引规则
    localparam bit BTB_INDEX_FOLD_ACTIVE =
        !ENABLE_C && (BTB_INDEX_WIDTH == 7);
    // 使用单 Bank 128 项 BTB，避免双 Bank 复制 23-bit 标签比较器与输出多路复用开销
    localparam bit BTB_SPLIT_64X2 = 1'b0;
    localparam [BTB_INDEX_WIDTH-1:0] BTB_LAST_INDEX =
        BTB_INDEX_WIDTH'(BTB_SETS - 1);
    localparam int PC_ALIGN_BITS = ENABLE_C ? 1 : 2;
    localparam int BTB_TAG_WIDTH = `INST_ADDR_WIDTH - BTB_INDEX_WIDTH - PC_ALIGN_BITS;
    localparam int BHT_REQ = (BPU_GSHARE_ENTRIES < 2) ? 2 : BPU_GSHARE_ENTRIES;
    localparam int BHT_INDEX_WIDTH = $clog2(BHT_REQ);
    localparam int BHT_ENTRIES = (1 << BHT_INDEX_WIDTH);
    localparam [BHT_INDEX_WIDTH-1:0] BHT_LAST_INDEX =
        BHT_INDEX_WIDTH'(BHT_ENTRIES - 1);
    localparam bit ENABLE_LOOP_PRED = ENABLE_BPU_LOOP_PRED;
    localparam int LOOP_REQUESTED_ENTRIES =
        (BPU_LOOP_ENTRIES < 2) ? 2 : BPU_LOOP_ENTRIES;
    localparam int LOOP_INDEX_WIDTH = $clog2(LOOP_REQUESTED_ENTRIES);
    localparam int LOOP_ENTRIES = (1 << LOOP_INDEX_WIDTH);
    localparam int LOOP_TAG_WIDTH =
        (BPU_LOOP_TAG_WIDTH < 1) ? 1 : BPU_LOOP_TAG_WIDTH;
    localparam int LOOP_COUNT_WIDTH =
        (BPU_LOOP_COUNT_WIDTH < 1) ? 1 : BPU_LOOP_COUNT_WIDTH;
    localparam int LOOP_TAG_LSB = PC_ALIGN_BITS + LOOP_INDEX_WIDTH;
    localparam int TAGE_REQ = (BPU_TAGE_ENTRIES < 2) ? 2 : BPU_TAGE_ENTRIES;
    localparam int TAGE_INDEX_WIDTH = $clog2(TAGE_REQ);
    localparam int TAGE_ENTRIES = (1 << TAGE_INDEX_WIDTH);
    localparam int TAGE_TAG_WIDTH = (BPU_TAGE_TAG_WIDTH < 1) ? 1 : BPU_TAGE_TAG_WIDTH;
    localparam int RAS_DEPTH = (BPU_ENH_RAS_DEPTH < 1) ? 1 : BPU_ENH_RAS_DEPTH;
    localparam int RAS_INDEX_WIDTH = (RAS_DEPTH <= 1) ? 1 : $clog2(RAS_DEPTH);
    localparam int RAS_PTR_WIDTH = RAS_INDEX_WIDTH + 1;
    localparam [RAS_PTR_WIDTH-1:0] RAS_DEPTH_VALUE = RAS_PTR_WIDTH'(RAS_DEPTH);
    localparam [RAS_INDEX_WIDTH-1:0] RAS_LAST_INDEX =
        RAS_INDEX_WIDTH'(RAS_DEPTH - 1);
    localparam bit RAS_ENABLED = (BPU_ENH_RAS_DEPTH > 0);
    localparam int BTB_TARGET_LSB = 0;
    localparam int BTB_KIND_LSB = BTB_TARGET_LSB + `INST_ADDR_WIDTH;
    localparam int BTB_TAG_LSB = BTB_KIND_LSB + `BP_KIND_WIDTH;
    localparam int BTB_BACKWARD_LSB = BTB_TAG_LSB + BTB_TAG_WIDTH;
    localparam int BTB_VALID_LSB = BTB_BACKWARD_LSB + 1;
    localparam int BTB_ENTRY_WIDTH = BTB_VALID_LSB + 1;

    localparam logic [1:0] STRONG_NOT_TAKEN = 2'b00;
    localparam logic [1:0] WEAK_NOT_TAKEN   = 2'b01;
    localparam logic [1:0] WEAK_TAKEN       = 2'b10;
    localparam logic [1:0] STRONG_TAKEN     = 2'b11;

    // BTB 使用当前查询地址异步读取，训练操作在时钟沿写入同一存储阵列
    // 每个 BTB 表项只保存当前查询所需的一份标签、类别和目标地址
    logic btb_init_done;
    logic [BTB_INDEX_WIDTH-1:0] btb_init_idx;

    // BHT 的两个异步读端分别服务当前预测和训练前的旧计数器读取
    logic bht_init_done;
    logic [BHT_INDEX_WIDTH-1:0] bht_init_idx;
    logic loop_valid [0:LOOP_ENTRIES-1];
    logic [LOOP_TAG_WIDTH-1:0] loop_tag [0:LOOP_ENTRIES-1];
    logic [LOOP_COUNT_WIDTH-1:0] loop_trip [0:LOOP_ENTRIES-1];
    logic [LOOP_COUNT_WIDTH-1:0] loop_iter [0:LOOP_ENTRIES-1];
    logic [1:0] loop_conf [0:LOOP_ENTRIES-1];

    // RAS 保存调用指令的返回地址，后续时序块负责更新并限制栈指针范围
    logic [`INST_ADDR_WIDTH-1:0] ras_stack [0:RAS_DEPTH-1];
    logic [RAS_PTR_WIDTH-1:0] ras_sp;

    // predictor_pc 始终表示本周期查询预测表的地址
    // 压缩指令模式和固定宽度模式分别在下方生成该地址，未选择的状态不会生成硬件
    logic [`INST_ADDR_WIDTH-1:0] predictor_pc;

    // BTB 对当前查询地址并行读取标签和目标地址，并完成命中比较
    // 折叠使能和索引宽度均为静态参数，未使用折叠时综合会化简为直接取位
    logic [BTB_INDEX_WIDTH-1:0] btb_idx;
    assign btb_idx =
        predictor_pc[BTB_INDEX_WIDTH+PC_ALIGN_BITS-1:PC_ALIGN_BITS] ^
        (BTB_INDEX_FOLD_ACTIVE ?
            BTB_INDEX_WIDTH'({5'b0, predictor_pc[9], predictor_pc[10]}) :
            {BTB_INDEX_WIDTH{1'b0}});
    logic [BTB_TAG_WIDTH-1:0] btb_pc_tag;
    assign btb_pc_tag =
        predictor_pc[`INST_ADDR_WIDTH-1:BTB_INDEX_WIDTH+PC_ALIGN_BITS];
    logic [BTB_ENTRY_WIDTH-1:0] btb_hit_entry;
    logic predict_is_cond_branch;
    logic predict_is_uncond_taken;
    logic predict_is_ret;
    logic predict_is_jalr;
    logic btb_kind_is_ret;
    logic [`INST_ADDR_WIDTH-1:0] btb_hit_target;
    assign btb_hit_target =
        btb_hit_entry[BTB_TARGET_LSB +: `INST_ADDR_WIDTH];
    logic btb_hit_backward;
    assign btb_hit_backward = btb_hit_entry[BTB_BACKWARD_LSB];

    // 增强模式已裁剪外部 GHR，基础 BHT 直接使用 PC 索引双模态表
    logic [BHT_INDEX_WIDTH-1:0] bht_idx;
    assign bht_idx = predictor_pc[BHT_INDEX_WIDTH+PC_ALIGN_BITS-1:PC_ALIGN_BITS];
    logic [1:0] bht_ctr_raw;
    logic [1:0] bht_ctr;
    assign bht_ctr = bht_init_done ? bht_ctr_raw : WEAK_NOT_TAKEN;
    logic bht_pred_taken;
    assign bht_pred_taken = bht_ctr[1];
    logic bht_weak;
    assign bht_weak = (bht_ctr == WEAK_NOT_TAKEN) || (bht_ctr == WEAK_TAKEN);
    // 训练时将分支方向写入 BTB，预测时直接读取该位
    // 这避免在每次预测中比较完整目标地址与 PC 来判断前向或后向分支
    logic btfn_pred_taken;
    assign btfn_pred_taken = btb_hit_backward;
    logic [LOOP_INDEX_WIDTH-1:0] loop_pred_index;
    assign loop_pred_index =
        predictor_pc[PC_ALIGN_BITS+:LOOP_INDEX_WIDTH];
    logic [LOOP_TAG_WIDTH-1:0] loop_pred_tag;
    assign loop_pred_tag =
        predictor_pc[LOOP_TAG_LSB+:LOOP_TAG_WIDTH];
    // 只有 BTB 将当前控制流类别识别为条件分支时，方向预测才生效
    // BTB 类别在表项中保存，方向选择无需重复经过类别判断逻辑
    logic loop_pred_hit;
    assign loop_pred_hit =
        ENABLE_LOOP_PRED && btb_hit_backward &&
        loop_valid[loop_pred_index] &&
        (loop_tag[loop_pred_index] == loop_pred_tag);
    logic loop_pred_ready;
    assign loop_pred_ready =
        loop_pred_hit &&
        loop_conf[loop_pred_index][1] &&
        (loop_trip[loop_pred_index] != {LOOP_COUNT_WIDTH{1'b0}});
    logic loop_pred_last_iter;
    assign loop_pred_last_iter =
        (loop_iter[loop_pred_index] ==
         (loop_trip[loop_pred_index] - {{(LOOP_COUNT_WIDTH-1){1'b0}}, 1'b1}));
    logic loop_pred_taken;
    assign loop_pred_taken = !loop_pred_last_iter;

    // BHT 的第二读端专用于训练时读取旧计数器，预测地址只占用第一读端
    logic [BHT_INDEX_WIDTH-1:0] update_bht_idx;
    assign update_bht_idx = update_pc_i[BHT_INDEX_WIDTH+PC_ALIGN_BITS-1:PC_ALIGN_BITS];
    logic [1:0] bht_update_ctr_raw;
    // TAGE 只读取当前查询地址；它的第二读端同样用于训练
    logic tage_pred_taken;

    // TAGE 全部表项、读取和训练逻辑只在启用参数为真时生成，基础预测器不承担其资源
    generate
        if (ENABLE_BPU_TAGE) begin : gen_tage
            localparam int TAGE_CTR_LSB = 0;
            localparam int TAGE_USEFUL_LSB = TAGE_CTR_LSB + 2;
            localparam int TAGE_TAG_LSB = TAGE_USEFUL_LSB + 2;
            localparam int TAGE_VALID_LSB = TAGE_TAG_LSB + TAGE_TAG_WIDTH;
            localparam int TAGE_ENTRY_WIDTH = TAGE_VALID_LSB + 1;
            localparam int TAGE_TABLE_COUNT =
                (BPU_TAGE_TABLES < 2) ? 2 :
                ((BPU_TAGE_TABLES > 4) ? 4 : BPU_TAGE_TABLES);
            // 统一使用内部已跳转路径历史（Taken-Branch PHR），完全替代外部跨级 GHR
            localparam int TAGE_MAX_HIST =
                (BPU_TAGE_HIST3 > BPU_TAGE_HIST2) ?
                    ((BPU_TAGE_HIST3 > 16) ? 16 : BPU_TAGE_HIST3) : 16;
            localparam int TAGE_GHR_WIDTH = (TAGE_MAX_HIST < 1) ? 1 : TAGE_MAX_HIST;
            logic [TAGE_GHR_WIDTH-1:0] tage_pred_ghr;
            logic [TAGE_GHR_WIDTH-1:0] tage_upd_ghr;
            logic [TAGE_GHR_WIDTH-1:0] tage_arch_phr_q;
            logic pred_phr_bit;
            logic upd_phr_bit;
            logic update_is_taken_cf;
            assign pred_phr_bit = predictor_pc[PC_ALIGN_BITS] ^ predictor_pc[PC_ALIGN_BITS + 2];
            assign upd_phr_bit  = update_pc_i[PC_ALIGN_BITS] ^ update_pc_i[PC_ALIGN_BITS + 2];
            assign update_is_taken_cf =
                update_valid_i && (update_kind_i != `BPKIND_INVALID) && real_taken_i;
            // 提前声明 TAGE 高/低表命中与方向信号，便于直接并入 tage_spec_phr_q 末级使能 LUT
            logic pred_lo_taken;
            logic pred_hi_hit;
            logic pred_hi_taken;
            if (!ENABLE_C) begin : gen_tage_spec_phr
                logic [TAGE_GHR_WIDTH-1:0] tage_spec_phr_q;
                logic                      phr_spec_en;
                logic                      phr_ce_fixed;
                logic                      phr_ce_base_en;
                logic                      tage_spec_phr_ce;
                logic [TAGE_GHR_WIDTH-1:0] tage_spec_phr_d;

                // 扁平化 PHR 更新使能：提前合并非 TAGE 控制与无条件/循环跳转，末级单 LUT5 合并 TAGE 方向
                assign phr_spec_en = lookup_advance_i && !prediction_suspended;
                assign phr_ce_fixed =
                    cond_recovery_select_i || suspend_after_jump_token_i ||
                    (phr_spec_en &&
                     (predict_is_uncond_taken ||
                      (predict_is_cond_branch && loop_pred_ready && loop_pred_taken)));
                assign phr_ce_base_en =
                    phr_spec_en && predict_is_cond_branch && !loop_pred_ready;
                assign tage_spec_phr_ce =
                    phr_ce_fixed ||
                    (phr_ce_base_en && (pred_hi_hit ? pred_hi_taken : pred_lo_taken));
                assign tage_spec_phr_d =
                    cond_recovery_select_i ?
                        (cond_recovery_taken_i ?
                            {tage_arch_phr_q[TAGE_GHR_WIDTH-2:0], upd_phr_bit} :
                            tage_arch_phr_q) :
                    suspend_after_jump_token_i ?
                        tage_arch_phr_q :
                        {tage_spec_phr_q[TAGE_GHR_WIDTH-2:0], pred_phr_bit};

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        tage_arch_phr_q <= {TAGE_GHR_WIDTH{1'b0}};
                        tage_spec_phr_q <= {TAGE_GHR_WIDTH{1'b0}};
                    end else begin
                        if (update_is_taken_cf) begin
                            tage_arch_phr_q <= {tage_arch_phr_q[TAGE_GHR_WIDTH-2:0], upd_phr_bit};
                        end
                        if (tage_spec_phr_ce) begin
                            tage_spec_phr_q <= tage_spec_phr_d;
                        end
                    end
                end
                assign tage_pred_ghr = tage_spec_phr_q;
                assign tage_upd_ghr  = tage_arch_phr_q;
            end else begin : gen_tage_c_arch_phr
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        tage_arch_phr_q <= {TAGE_GHR_WIDTH{1'b0}};
                    end else if (update_is_taken_cf) begin
                        tage_arch_phr_q <= {tage_arch_phr_q[TAGE_GHR_WIDTH-2:0], upd_phr_bit};
                    end
                end
                assign tage_pred_ghr = update_is_taken_cf ?
                    {tage_arch_phr_q[TAGE_GHR_WIDTH-2:0], upd_phr_bit} : tage_arch_phr_q;
                assign tage_upd_ghr  = tage_arch_phr_q;
            end

            // 当所有启用的历史长度都覆盖完整 TAGE PHR 时，各 TAGE 表的训练索引和标签相同
            localparam bit TAGE_UPDATE_METADATA_SHARED =
                (BPU_TAGE_HIST0 >= TAGE_GHR_WIDTH) &&
                (BPU_TAGE_HIST1 >= TAGE_GHR_WIDTH) &&
                (BPU_TAGE_HIST2 >= TAGE_GHR_WIDTH) &&
                (BPU_TAGE_HIST3 >= TAGE_GHR_WIDTH);
            localparam [TAGE_INDEX_WIDTH-1:0] TAGE_LAST_INDEX =
                TAGE_INDEX_WIDTH'(TAGE_ENTRIES - 1);
            // 128 项 7-bit 标签模式拆分为双 64 项 Bank 并行做 2 级 6-LUT 比较，消除 RAM 后置 Bank 复用与串行标签链
            localparam bit TAGE_SPLIT_64X2 = (TAGE_ENTRIES == 128) && (TAGE_TAG_WIDTH == 7);
            logic tage_init_done;
            logic [TAGE_INDEX_WIDTH-1:0] tage_init_idx;

            logic [TAGE_INDEX_WIDTH-1:0] pc_tage_idx;
            assign pc_tage_idx =
                predictor_pc[TAGE_INDEX_WIDTH+PC_ALIGN_BITS-1:PC_ALIGN_BITS];
            logic [TAGE_TAG_WIDTH-1:0] pc_tage_tag;
            assign pc_tage_tag =
                predictor_pc[TAGE_INDEX_WIDTH+TAGE_TAG_WIDTH+PC_ALIGN_BITS-1:
                     TAGE_INDEX_WIDTH+PC_ALIGN_BITS];
            logic [TAGE_INDEX_WIDTH-1:0] tage_idx [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_TAG_WIDTH-1:0] tage_tag [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_ENTRY_WIDTH-1:0] tage_pred_entry [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_ENTRY_WIDTH-1:0] tage_pred_entry_b0 [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_ENTRY_WIDTH-1:0] tage_pred_entry_b1 [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_TABLE_COUNT-1:0] tage_pred_bank_sel;
            logic [TAGE_TAG_WIDTH-1:0] tage_pred_tag [0:TAGE_TABLE_COUNT-1];
            logic [1:0] tage_pred_ctr [0:TAGE_TABLE_COUNT-1];
            logic [1:0] tage_pred_useful [0:TAGE_TABLE_COUNT-1];
            logic tage_pred_valid [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_TABLE_COUNT-1:0] pred_hit_vec;
            logic [TAGE_TABLE_COUNT-1:0] pred_ctr_taken_vec;
            logic [TAGE_TABLE_COUNT-1:0] pred_ctr_weak_vec;
            logic [TAGE_TABLE_COUNT-1:0] pred_useful_zero_vec;
            logic [TAGE_INDEX_WIDTH-1:0]
                tage_pred_idx_fold [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_TAG_WIDTH-1:0]
                tage_pred_tag_fold [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_INDEX_WIDTH-1:0]
                tage_upd_idx_fold [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_TAG_WIDTH-1:0]
                tage_upd_tag_fold [0:TAGE_TABLE_COUNT-1];

            genvar pred_t;
            // 每张 TAGE 表只读取当前查询地址，第二个读端保留给训练逻辑
            for (pred_t = 0; pred_t < TAGE_TABLE_COUNT; pred_t = pred_t + 1) begin : gen_tage_pred_read
                localparam int TABLE_HIST_LEN =
                    (pred_t == 0) ? BPU_TAGE_HIST0 :
                    (pred_t == 1) ? BPU_TAGE_HIST1 :
                    (pred_t == 2) ? BPU_TAGE_HIST2 : BPU_TAGE_HIST3;
                // 每张表的有效历史长度是静态常量
                // 短历史只生成连线，较长历史才生成固定异或树
                if (TABLE_HIST_LEN <= 0) begin : gen_zero_tage_index_fold
                    assign tage_pred_idx_fold[pred_t] =
                        {TAGE_INDEX_WIDTH{1'b0}};
                    assign tage_upd_idx_fold[pred_t] =
                        {TAGE_INDEX_WIDTH{1'b0}};
                end else if ((TABLE_HIST_LEN >= TAGE_GHR_WIDTH) &&
                             (TAGE_GHR_WIDTH == TAGE_INDEX_WIDTH)) begin : gen_direct_tage_index_fold
                    assign tage_pred_idx_fold[pred_t] = tage_pred_ghr;
                    assign tage_upd_idx_fold[pred_t] = tage_upd_ghr;
                end else if ((TABLE_HIST_LEN >= TAGE_GHR_WIDTH) &&
                             (TAGE_GHR_WIDTH < TAGE_INDEX_WIDTH)) begin : gen_extend_tage_index_fold
                    assign tage_pred_idx_fold[pred_t] =
                        {{(TAGE_INDEX_WIDTH-TAGE_GHR_WIDTH){1'b0}}, tage_pred_ghr};
                    assign tage_upd_idx_fold[pred_t] =
                        {{(TAGE_INDEX_WIDTH-TAGE_GHR_WIDTH){1'b0}}, tage_upd_ghr};
                end else begin : gen_xor_tage_index_fold
                    for (genvar fold_bit = 0;
                         fold_bit < TAGE_INDEX_WIDTH;
                         fold_bit = fold_bit + 1) begin : gen_tage_index_fold_bit
                        logic [TAGE_GHR_WIDTH-1:0] predictor_terms;
                        logic [TAGE_GHR_WIDTH-1:0] update_terms;

                        for (genvar hist_bit = 0;
                             hist_bit < TAGE_GHR_WIDTH;
                             hist_bit = hist_bit + 1) begin : gen_tage_index_hist_bit
                            if ((hist_bit < TABLE_HIST_LEN) &&
                                ((hist_bit % TAGE_INDEX_WIDTH) == fold_bit)) begin
                                assign predictor_terms[hist_bit] =
                                    tage_pred_ghr[hist_bit];
                                assign update_terms[hist_bit] = tage_upd_ghr[hist_bit];
                            end else begin
                                assign predictor_terms[hist_bit] = 1'b0;
                                assign update_terms[hist_bit] = 1'b0;
                            end
                        end

                        assign tage_pred_idx_fold[pred_t][fold_bit] =
                            ^predictor_terms;
                        assign tage_upd_idx_fold[pred_t][fold_bit] =
                            ^update_terms;
                    end
                end

                // 复用索引折叠并循环移位 1 位作为标签折叠，零额外异或门且消除索引-标签相关冲突
                if (TAGE_TAG_WIDTH == TAGE_INDEX_WIDTH) begin : gen_rot_tage_tag_fold
                    assign tage_pred_tag_fold[pred_t] =
                        {tage_pred_idx_fold[pred_t][TAGE_TAG_WIDTH-2:0],
                         tage_pred_idx_fold[pred_t][TAGE_TAG_WIDTH-1]};
                    assign tage_upd_tag_fold[pred_t] =
                        {tage_upd_idx_fold[pred_t][TAGE_TAG_WIDTH-2:0],
                         tage_upd_idx_fold[pred_t][TAGE_TAG_WIDTH-1]};
                end else begin : gen_trunc_tage_tag_fold
                    assign tage_pred_tag_fold[pred_t] =
                        tage_pred_idx_fold[pred_t][TAGE_TAG_WIDTH-1:0];
                    assign tage_upd_tag_fold[pred_t] =
                        tage_upd_idx_fold[pred_t][TAGE_TAG_WIDTH-1:0];
                end
                assign tage_idx[pred_t] =
                    pc_tage_idx ^ tage_pred_idx_fold[pred_t];
                assign tage_tag[pred_t] =
                    pc_tage_tag ^ tage_pred_tag_fold[pred_t];
                assign tage_pred_tag[pred_t] =
                    tage_pred_entry[pred_t][TAGE_TAG_LSB +: TAGE_TAG_WIDTH];
                assign tage_pred_ctr[pred_t] =
                    tage_pred_entry[pred_t][TAGE_CTR_LSB +: 2];
                assign tage_pred_useful[pred_t] =
                    tage_pred_entry[pred_t][TAGE_USEFUL_LSB +: 2];
                assign tage_pred_valid[pred_t] =
                    tage_pred_entry[pred_t][TAGE_VALID_LSB];
                // 128 项 7-bit 标签模式对双 64 项 Bank 并行做 6-LUT 标签比较，省去 RAM 后置 Bank 多路复用级数
                if (TAGE_SPLIT_64X2) begin : gen_tage_tag_cmp7_split64
                    logic [TAGE_TAG_WIDTH-1:0] b0_tag;
                    logic [1:0]                b0_ctr;
                    logic [1:0]                b0_useful;
                    logic                      b0_valid;
                    logic [TAGE_TAG_WIDTH-1:0] b1_tag;
                    logic [1:0]                b1_ctr;
                    logic [1:0]                b1_useful;
                    logic                      b1_valid;
                    logic                      bank_sel;
                    logic                      b0_eq_lo;
                    logic                      b0_eq_mid;
                    logic                      b0_eq_hi;
                    logic                      b1_eq_lo;
                    logic                      b1_eq_mid;
                    logic                      b1_eq_hi;

                    assign b0_tag    = tage_pred_entry_b0[pred_t][TAGE_TAG_LSB +: TAGE_TAG_WIDTH];
                    assign b0_ctr    = tage_pred_entry_b0[pred_t][TAGE_CTR_LSB +: 2];
                    assign b0_useful = tage_pred_entry_b0[pred_t][TAGE_USEFUL_LSB +: 2];
                    assign b0_valid  = tage_pred_entry_b0[pred_t][TAGE_VALID_LSB];
                    assign b1_tag    = tage_pred_entry_b1[pred_t][TAGE_TAG_LSB +: TAGE_TAG_WIDTH];
                    assign b1_ctr    = tage_pred_entry_b1[pred_t][TAGE_CTR_LSB +: 2];
                    assign b1_useful = tage_pred_entry_b1[pred_t][TAGE_USEFUL_LSB +: 2];
                    assign b1_valid  = tage_pred_entry_b1[pred_t][TAGE_VALID_LSB];
                    assign bank_sel  = tage_pred_bank_sel[pred_t];

                    assign b0_eq_lo  = (b0_tag[2:0] == tage_tag[pred_t][2:0]);
                    assign b0_eq_mid = (b0_tag[5:3] == tage_tag[pred_t][5:3]);
                    assign b0_eq_hi  = !bank_sel && (b0_tag[6] == tage_tag[pred_t][6]) &&
                                       b0_valid && tage_init_done;
                    assign b1_eq_lo  = (b1_tag[2:0] == tage_tag[pred_t][2:0]);
                    assign b1_eq_mid = (b1_tag[5:3] == tage_tag[pred_t][5:3]);
                    assign b1_eq_hi  = bank_sel && (b1_tag[6] == tage_tag[pred_t][6]) &&
                                       b1_valid && tage_init_done;
                    assign pred_hit_vec[pred_t] =
                        (b0_eq_lo && b0_eq_mid && b0_eq_hi) ||
                        (b1_eq_lo && b1_eq_mid && b1_eq_hi);
                    assign pred_ctr_taken_vec[pred_t] =
                        bank_sel ? b1_ctr[1] : b0_ctr[1];
                    assign pred_ctr_weak_vec[pred_t] =
                        bank_sel ? (b1_ctr[1] ^ b1_ctr[0]) : (b0_ctr[1] ^ b0_ctr[0]);
                    assign pred_useful_zero_vec[pred_t] =
                        bank_sel ? (b1_useful == 2'b00) : (b0_useful == 2'b00);
                end else begin : gen_tage_tag_cmp_standard
                    // 将标签比较按 3-bit 分块映射为平衡 2 级 6-LUT 树，避免串行链式比较
                    if (TAGE_TAG_WIDTH == 7) begin : gen_tage_tag_cmp7
                        logic tag_eq_lo;
                        logic tag_eq_mid;
                        logic tag_eq_hi;
                        assign tag_eq_lo  = (tage_pred_tag[pred_t][2:0] == tage_tag[pred_t][2:0]);
                        assign tag_eq_mid = (tage_pred_tag[pred_t][5:3] == tage_tag[pred_t][5:3]);
                        assign tag_eq_hi  = (tage_pred_tag[pred_t][6] == tage_tag[pred_t][6]) &&
                                            tage_pred_valid[pred_t] && tage_init_done;
                        assign pred_hit_vec[pred_t] = tag_eq_lo && tag_eq_mid && tag_eq_hi;
                    end else begin : gen_tage_tag_cmp_generic
                        assign pred_hit_vec[pred_t] =
                            tage_init_done && tage_pred_valid[pred_t] &&
                            (tage_pred_tag[pred_t] == tage_tag[pred_t]);
                    end
                    assign pred_ctr_taken_vec[pred_t] =
                        tage_pred_ctr[pred_t][1];
                    assign pred_ctr_weak_vec[pred_t] =
                        tage_pred_ctr[pred_t][1] ^ tage_pred_ctr[pred_t][0];
                    assign pred_useful_zero_vec[pred_t] =
                        (tage_pred_useful[pred_t] == 2'b00);
                end
            end

            // SystemVerilog 会将较窄的 TAGE 向量零扩展为四位
            // 因此此处不使用复制次数可能为零的拼接表达式
            logic [3:0] pred_hit_pad;
            assign pred_hit_pad = pred_hit_vec;
            logic [3:0] pred_taken_pad;
            assign pred_taken_pad = pred_ctr_taken_vec;
            logic [3:0] pred_weak_pad;
            assign pred_weak_pad = pred_ctr_weak_vec;
            logic [3:0] pred_useful_zero_pad;
            assign pred_useful_zero_pad = pred_useful_zero_vec;
            // 编号最高的命中 TAGE 表直接提供方向预测，未命中回退至纯双模态 BHT
            assign pred_lo_taken =
                pred_hit_pad[1] ? pred_taken_pad[1] :
                pred_hit_pad[0] ? pred_taken_pad[0] : bht_pred_taken;
            assign pred_hi_hit = pred_hit_pad[3] || pred_hit_pad[2];
            assign pred_hi_taken =
                pred_hit_pad[3] ? pred_taken_pad[3] : pred_taken_pad[2];
            assign tage_pred_taken =
                pred_hi_hit ? pred_hi_taken : pred_lo_taken;

            logic [TAGE_INDEX_WIDTH-1:0] upd_base;
            assign upd_base =
                update_pc_i[TAGE_INDEX_WIDTH+PC_ALIGN_BITS-1:PC_ALIGN_BITS];
            logic [TAGE_TAG_WIDTH-1:0] upd_tag_base;
            assign upd_tag_base =
                update_pc_i[TAGE_INDEX_WIDTH+TAGE_TAG_WIDTH+PC_ALIGN_BITS-1:
                            TAGE_INDEX_WIDTH+PC_ALIGN_BITS];
            logic [TAGE_INDEX_WIDTH-1:0] upd_idx_in [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_TAG_WIDTH-1:0] upd_tag_in [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_INDEX_WIDTH-1:0] upd_idx [0:TAGE_TABLE_COUNT-1];
            // This is the value sampled at the update-metadata boundary.
            // Keeping it explicit lets each table register its own physical
            // LUTRAM address without inserting a further training cycle.
            logic [TAGE_INDEX_WIDTH-1:0]
                upd_idx_capture [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_TAG_WIDTH-1:0] upd_tag [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_ENTRY_WIDTH-1:0] tage_upd_entry [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_TAG_WIDTH-1:0] tage_upd_tag [0:TAGE_TABLE_COUNT-1];
            logic [1:0] tage_upd_ctr [0:TAGE_TABLE_COUNT-1];
            logic [1:0] tage_upd_useful [0:TAGE_TABLE_COUNT-1];
            logic tage_upd_valid [0:TAGE_TABLE_COUNT-1];
            logic upd_hit [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_TABLE_COUNT-1:0] upd_hit_vec;
            logic [TAGE_TABLE_COUNT-1:0] upd_ctr_taken_vec;
            logic [TAGE_TABLE_COUNT-1:0] alloc_eligible_vec;
            logic tage_update_valid_q;
            logic tage_real_taken_q;
            logic tage_base_pred_q;

            logic tage_update_capture;
            assign tage_update_capture =
                tage_init_done && update_valid_i &&
                (update_kind_i == `BPKIND_BRANCH);
            logic tage_base_pred_in;
            assign tage_base_pred_in =
                bht_init_done ? bht_update_ctr_raw[1] : 1'b0;

            genvar upd_t;
            // 训练读取与预测读取分离，避免恢复写入占用取指时刻的异步读端口
            for (upd_t = 0; upd_t < TAGE_TABLE_COUNT; upd_t = upd_t + 1) begin : gen_tage_update_read
                assign upd_idx_in[upd_t] =
                    upd_base ^ tage_upd_idx_fold[upd_t];
                assign upd_tag_in[upd_t] =
                    upd_tag_base ^ tage_upd_tag_fold[upd_t];
                assign tage_upd_tag[upd_t] =
                    tage_upd_entry[upd_t][TAGE_TAG_LSB +: TAGE_TAG_WIDTH];
                assign tage_upd_ctr[upd_t] =
                    tage_upd_entry[upd_t][TAGE_CTR_LSB +: 2];
                assign tage_upd_useful[upd_t] =
                    tage_upd_entry[upd_t][TAGE_USEFUL_LSB +: 2];
                assign tage_upd_valid[upd_t] =
                    tage_upd_entry[upd_t][TAGE_VALID_LSB];
                assign upd_hit[upd_t] =
                    tage_init_done && tage_upd_valid[upd_t] &&
                    (tage_upd_tag[upd_t] == upd_tag[upd_t]);
                assign upd_hit_vec[upd_t] = upd_hit[upd_t];
                assign upd_ctr_taken_vec[upd_t] = tage_upd_ctr[upd_t][1];
                assign alloc_eligible_vec[upd_t] =
                    !upd_hit[upd_t] &&
                    (!tage_upd_valid[upd_t] ||
                     (tage_upd_useful[upd_t] == 2'b00));

            end

            // 每张 TAGE 表各自寄存训练索引和标签，以便每拍接收新的训练事件
            // 前一训练事件会在同一时钟沿写入 LUTRAM
            // 因此连续训练在读改写前能看到前一事件写入的表项
            // 每张表仅寄存标签（索引直接复用下方 tage_ram_update_addr_q 反置换，消除 28 个重复触发器）
            if (TAGE_UPDATE_METADATA_SHARED) begin : gen_shared_tage_update_metadata
                logic [TAGE_TAG_WIDTH-1:0] upd_tag_state_q;
                for (genvar shared_t = 0;
                     shared_t < TAGE_TABLE_COUNT;
                     shared_t = shared_t + 1) begin : gen_shared_tage_update_read
                    assign upd_idx_capture[shared_t] = upd_idx_in[0];
                    assign upd_tag[shared_t] = upd_tag_state_q;
                end
                always_ff @(posedge clk) begin
                    upd_tag_state_q <= upd_tag_in[0];
                end
            end else begin : gen_per_table_tage_update_metadata
                for (genvar update_t = 0;
                     update_t < TAGE_TABLE_COUNT;
                     update_t = update_t + 1) begin : gen_tage_update_metadata
                    logic [TAGE_TAG_WIDTH-1:0] upd_tag_state_q;
                    assign upd_idx_capture[update_t] = upd_idx_in[update_t];
                    assign upd_tag[update_t] = upd_tag_state_q;
                    always_ff @(posedge clk) begin
                        upd_tag_state_q <= upd_tag_in[update_t];
                    end
                end
            end

            // TAGE 初始化状态机逐项清空有效位，避免大规模复位网络进入表数据端口
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    tage_update_valid_q <= 1'b0;
                end else begin
                    tage_update_valid_q <= tage_update_capture;
                end
            end

            // 本块在更新 BHT 前保存未使用 TAGE 时的备用预测结果
            // TAGE 查询延后一拍，使连续训练事件按时钟顺序完成写入
            always_ff @(posedge clk) begin
                tage_real_taken_q <= real_taken_i;
                tage_base_pred_q <= tage_base_pred_in;
            end

            // 训练优先级：provider 选最高命中表，仅在高于 provider 的表中按最低优先分配
            logic [TAGE_TABLE_COUNT-1:0] provider_sel;
            logic [TAGE_TABLE_COUNT-1:0] higher_than_prov;
            logic [TAGE_TABLE_COUNT-1:0] alloc_cand_vec;
            logic [TAGE_TABLE_COUNT-1:0] alloc_sel;
            logic provider_found;
            logic upd_pred;
            logic tage_update;
            logic tage_miss;
            genvar priority_t;
            for (priority_t = 0;
                 priority_t < TAGE_TABLE_COUNT;
                 priority_t = priority_t + 1) begin : gen_tage_update_priority
                if (priority_t == TAGE_TABLE_COUNT-1) begin : gen_highest
                    assign provider_sel[priority_t] = upd_hit_vec[priority_t];
                    assign higher_than_prov[priority_t] = !upd_hit_vec[priority_t];
                end else begin : gen_lower
                    assign provider_sel[priority_t] =
                        upd_hit_vec[priority_t] &&
                        !(|upd_hit_vec[TAGE_TABLE_COUNT-1:priority_t+1]);
                    assign higher_than_prov[priority_t] =
                        !(|upd_hit_vec[TAGE_TABLE_COUNT-1:priority_t]);
                end
            end

            assign alloc_cand_vec = higher_than_prov & alloc_eligible_vec;
            for (priority_t = 0;
                 priority_t < TAGE_TABLE_COUNT;
                 priority_t = priority_t + 1) begin : gen_tage_alloc_priority
                if (priority_t == 0) begin : gen_alloc_lowest
                    assign alloc_sel[priority_t] =
                        tage_miss && alloc_cand_vec[priority_t];
                end else begin : gen_alloc_higher
                    assign alloc_sel[priority_t] =
                        tage_miss && alloc_cand_vec[priority_t] &&
                        !(|alloc_cand_vec[priority_t-1:0]);
                end
            end

            assign provider_found = |provider_sel;
            assign upd_pred = provider_found ?
                (|(provider_sel & upd_ctr_taken_vec)) : tage_base_pred_q;
            assign tage_update =
                tage_init_done && tage_update_valid_q;
            assign tage_miss = tage_update && (upd_pred != tage_real_taken_q);
            logic [TAGE_TABLE_COUNT-1:0] provider_wr_sel;
            logic [TAGE_TABLE_COUNT-1:0] tage_wr;
            logic [TAGE_TABLE_COUNT-1:0] tage_wr_q;
            logic [TAGE_INDEX_WIDTH-1:0]
                tage_wr_idx_q [0:TAGE_TABLE_COUNT-1];

            // 实际写入时 valid 恒为一且 tag 恒为 upd_tag，省去多余的 tag 多路选择器与 alloc 标志寄存器
            logic [TAGE_VALID_LSB-1:0]
                tage_wr_payload_q [0:TAGE_TABLE_COUNT-1];
            logic [TAGE_ENTRY_WIDTH-1:0]
                tage_wr_entry_q [0:TAGE_TABLE_COUNT-1];
            assign provider_wr_sel =
                {TAGE_TABLE_COUNT{tage_update}} & provider_sel;
            assign tage_wr = provider_wr_sel | alloc_sel;

            // 本级寄存完整的 TAGE 写入决定，RAM 写使能和地址只由这些寄存器产生
            // 异步表读取、标签比较和跨表优先级在寄存器之前完成
            // LUTRAM 的写使能不会由同周期预测查询直接驱动
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    tage_wr_q <= {TAGE_TABLE_COUNT{1'b0}};
                end else if (!tage_init_done) begin
                    tage_wr_q <= {TAGE_TABLE_COUNT{1'b0}};
                end else begin
                    tage_wr_q <= tage_wr;
                end
            end

            // 参数保证各表训练索引和标签相同时，写地址级可共用该折叠结果
            // 各表的写入数据和使能仍分别保存
            if (TAGE_UPDATE_METADATA_SHARED) begin : gen_shared_tage_write_index
                logic [TAGE_INDEX_WIDTH-1:0] tage_wr_idx_state_q;
                for (genvar shared_t = 0;
                     shared_t < TAGE_TABLE_COUNT;
                     shared_t = shared_t + 1) begin : gen_shared_tage_write_index_view
                    assign tage_wr_idx_q[shared_t] = tage_wr_idx_state_q;
                end
                always_ff @(posedge clk) begin
                    tage_wr_idx_state_q <= upd_idx[0];
                end
            end else begin : gen_per_table_tage_write_index
                for (genvar index_t = 0;
                     index_t < TAGE_TABLE_COUNT;
                     index_t = index_t + 1) begin : gen_tage_write_index
                    logic [TAGE_INDEX_WIDTH-1:0] tage_wr_idx_state_q;
                    assign tage_wr_idx_q[index_t] = tage_wr_idx_state_q;
                    always_ff @(posedge clk) begin
                        tage_wr_idx_state_q <= upd_idx[index_t];
                    end
                end
            end

            genvar table_t;
            // 每张 TAGE 表使用可综合为分布式 RAM 的双读端存储
            // 两个读端分别读取当前预测表项和训练前的旧表项
            for (table_t = 0; table_t < TAGE_TABLE_COUNT; table_t = table_t + 1) begin : gen_tage_table
                logic [1:0] provider_wr_useful;
                assign provider_wr_useful =
                    !tage_miss ?
                        ((tage_upd_useful[table_t] == 2'b11) ? 2'b11 : (tage_upd_useful[table_t] + 2'b01)) :
                        ((tage_upd_useful[table_t] == 2'b00) ? 2'b00 : (tage_upd_useful[table_t] - 2'b01));
                logic [1:0] provider_wr_ctr;
                assign provider_wr_ctr = tage_real_taken_q ?
                    ((tage_upd_ctr[table_t] == STRONG_TAKEN) ?
                        STRONG_TAKEN : (tage_upd_ctr[table_t] + 2'b01)) :
                    ((tage_upd_ctr[table_t] == STRONG_NOT_TAKEN) ?
                        STRONG_NOT_TAKEN : (tage_upd_ctr[table_t] - 2'b01));
                logic [1:0] tage_wr_useful_d;
                logic [1:0] tage_wr_ctr_d;
                assign tage_wr_useful_d = alloc_sel[table_t] ? 2'b00 : provider_wr_useful;
                assign tage_wr_ctr_d = alloc_sel[table_t] ?
                    (tage_real_taken_q ? WEAK_TAKEN : WEAK_NOT_TAKEN) :
                    provider_wr_ctr;

                // 仅当发生 provider 更新或新项分配时写回，tag 恒为 upd_tag[table_t]
                always_ff @(posedge clk) begin
                    tage_wr_payload_q[table_t] <= {
                        upd_tag[table_t],
                        tage_wr_useful_d,
                        tage_wr_ctr_d
                    };
                end
                assign tage_wr_entry_q[table_t] = {
                    tage_wr_q[table_t],
                    tage_wr_payload_q[table_t]
                };

                // 单表配置只保留当前预测和训练所需的两个异步读端
                // 初始化写入和相同地址的前递在 RAM 外部完成，训练控制不进入 RAM 接口
                logic [TAGE_INDEX_WIDTH-1:0] tage_ram_write_idx;
                assign tage_ram_write_idx =
                    tage_init_done ? tage_wr_idx_q[table_t] : tage_init_idx;
                logic tage_ram_write_enable;
                assign tage_ram_write_enable =
                    !tage_init_done || tage_wr_q[table_t];
                logic [TAGE_ENTRY_WIDTH-1:0] tage_ram_write_entry;
                assign tage_ram_write_entry =
                    tage_init_done ? tage_wr_entry_q[table_t] :
                    {TAGE_ENTRY_WIDTH{1'b0}};
                logic [TAGE_INDEX_WIDTH-1:0] tage_ram_pred_addr;
                logic [TAGE_INDEX_WIDTH-1:0] tage_ram_update_addr;
                logic [TAGE_INDEX_WIDTH-1:0] tage_ram_update_addr_d;
                logic [TAGE_INDEX_WIDTH-1:0] tage_ram_update_addr_q;
                logic [TAGE_INDEX_WIDTH-1:0] tage_ram_write_addr;
                for (genvar ram_addr_bit = 0;
                     ram_addr_bit < TAGE_INDEX_WIDTH;
                     ram_addr_bit = ram_addr_bit + 1) begin : gen_tage_ram_addr_bit
                    if ((TAGE_INDEX_WIDTH >= 7) &&
                             (ram_addr_bit == (table_t[0] ? 0 : 1))) begin
                        assign tage_ram_pred_addr[ram_addr_bit] =
                            tage_idx[table_t][TAGE_INDEX_WIDTH-1];
                        assign tage_ram_update_addr_d[ram_addr_bit] =
                            upd_idx_capture[table_t][TAGE_INDEX_WIDTH-1];
                        assign tage_ram_write_addr[ram_addr_bit] =
                            tage_ram_write_idx[TAGE_INDEX_WIDTH-1];
                    end else if ((TAGE_INDEX_WIDTH >= 7) &&
                                 (ram_addr_bit == (TAGE_INDEX_WIDTH - 1))) begin
                        assign tage_ram_pred_addr[ram_addr_bit] =
                            tage_idx[table_t][table_t[0] ? 0 : 1];
                        assign tage_ram_update_addr_d[ram_addr_bit] =
                            upd_idx_capture[table_t][table_t[0] ? 0 : 1];
                        assign tage_ram_write_addr[ram_addr_bit] =
                            tage_ram_write_idx[table_t[0] ? 0 : 1];
                    end else begin
                        assign tage_ram_pred_addr[ram_addr_bit] =
                            tage_idx[table_t][ram_addr_bit];
                        assign tage_ram_update_addr_d[ram_addr_bit] =
                            upd_idx_capture[table_t][ram_addr_bit];
                        assign tage_ram_write_addr[ram_addr_bit] =
                            tage_ram_write_idx[ram_addr_bit];
                    end
                end
                // The old update-read address was the table permutation of
                // upd_idx after its clocked assignment.  Capture the same
                // permutation from the same pre-edge input here, so the RAM
                // observes the identical value immediately after that edge.
                // This makes each asynchronous read port local to its table
                // instead of routing one shared metadata flop to every RAM.
                always_ff @(posedge clk) begin
                    tage_ram_update_addr_q <= tage_ram_update_addr_d;
                end
                assign tage_ram_update_addr = tage_ram_update_addr_q;
                for (genvar unperm_bit = 0;
                     unperm_bit < TAGE_INDEX_WIDTH;
                     unperm_bit = unperm_bit + 1) begin : gen_tage_upd_idx_unperm
                    if ((TAGE_INDEX_WIDTH >= 7) &&
                        (unperm_bit == (table_t[0] ? 0 : 1))) begin
                        assign upd_idx[table_t][unperm_bit] =
                            tage_ram_update_addr_q[TAGE_INDEX_WIDTH-1];
                    end else if ((TAGE_INDEX_WIDTH >= 7) &&
                                 (unperm_bit == (TAGE_INDEX_WIDTH - 1))) begin
                        assign upd_idx[table_t][unperm_bit] =
                            tage_ram_update_addr_q[table_t[0] ? 0 : 1];
                    end else begin
                        assign upd_idx[table_t][unperm_bit] =
                            tage_ram_update_addr_q[unperm_bit];
                    end
                end

                logic [TAGE_ENTRY_WIDTH-1:0] tage_pred_entry_mem;
                logic [TAGE_ENTRY_WIDTH-1:0] tage_update_entry_mem;
                if (TAGE_SPLIT_64X2) begin : gen_tage_ram_split64
                    // 显式拆分为双 64 项异步读 RAM，消除 128 项分布式 RAM 读出端隐式 Bank 选择器与标签比较串行合并
                    logic [TAGE_ENTRY_WIDTH-1:0] tage_pred_entry_mem_b0;
                    logic [TAGE_ENTRY_WIDTH-1:0] tage_pred_entry_mem_b1;
                    logic [TAGE_ENTRY_WIDTH-1:0] tage_update_entry_mem_b0;
                    logic [TAGE_ENTRY_WIDTH-1:0] tage_update_entry_mem_b1;

                    gnrl_ram_2r1w_async #(
                        .DATA_WIDTH (TAGE_ENTRY_WIDTH),
                        .ADDR_WIDTH (6),
                        .DEPTH      (64)
                    ) u_tage_ram_b0 (
                        .clk            (clk),
                        .write_enable_i (tage_ram_write_enable && !tage_ram_write_addr[6]),
                        .write_addr_i   (tage_ram_write_addr[5:0]),
                        .write_data_i   (tage_ram_write_entry),
                        .read0_addr_i   (tage_ram_pred_addr[5:0]),
                        .read0_data_o   (tage_pred_entry_mem_b0),
                        .read1_addr_i   (tage_ram_update_addr[5:0]),
                        .read1_data_o   (tage_update_entry_mem_b0)
                    );

                    gnrl_ram_2r1w_async #(
                        .DATA_WIDTH (TAGE_ENTRY_WIDTH),
                        .ADDR_WIDTH (6),
                        .DEPTH      (64)
                    ) u_tage_ram_b1 (
                        .clk            (clk),
                        .write_enable_i (tage_ram_write_enable && tage_ram_write_addr[6]),
                        .write_addr_i   (tage_ram_write_addr[5:0]),
                        .write_data_i   (tage_ram_write_entry),
                        .read0_addr_i   (tage_ram_pred_addr[5:0]),
                        .read0_data_o   (tage_pred_entry_mem_b1),
                        .read1_addr_i   (tage_ram_update_addr[5:0]),
                        .read1_data_o   (tage_update_entry_mem_b1)
                    );

                    assign tage_pred_entry_b0[table_t] = tage_pred_entry_mem_b0;
                    assign tage_pred_entry_b1[table_t] = tage_pred_entry_mem_b1;
                    assign tage_pred_bank_sel[table_t] = tage_ram_pred_addr[6];
                    assign tage_pred_entry_mem = tage_ram_pred_addr[6] ?
                        tage_pred_entry_mem_b1 : tage_pred_entry_mem_b0;
                    assign tage_update_entry_mem = tage_ram_update_addr[6] ?
                        tage_update_entry_mem_b1 : tage_update_entry_mem_b0;
                end else begin : gen_tage_ram_single
                    gnrl_ram_2r1w_async #(
                        .DATA_WIDTH (TAGE_ENTRY_WIDTH),
                        .ADDR_WIDTH (TAGE_INDEX_WIDTH),
                        .DEPTH      (TAGE_ENTRIES)
                    ) u_tage_ram (
                        .clk            (clk),
                        .write_enable_i (tage_ram_write_enable),
                        .write_addr_i   (tage_ram_write_addr),
                        .write_data_i   (tage_ram_write_entry),
                        .read0_addr_i   (tage_ram_pred_addr),
                        .read0_data_o   (tage_pred_entry_mem),
                        .read1_addr_i   (tage_ram_update_addr),
                        .read1_data_o   (tage_update_entry_mem)
                    );

                    assign tage_pred_entry_b0[table_t] = tage_pred_entry_mem;
                    assign tage_pred_entry_b1[table_t] = tage_pred_entry_mem;
                    assign tage_pred_bank_sel[table_t] = 1'b0;
                end

                // 预测读端直接使用 TAGE RAM 读出值，省去 7-bit 索引比较与前递选择器以缩短关键路径
                assign tage_pred_entry[table_t] = tage_pred_entry_mem;
                assign tage_upd_entry[table_t] = tage_update_entry_mem;
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    tage_init_done <= 1'b0;
                    tage_init_idx <= {TAGE_INDEX_WIDTH{1'b0}};
                end else if (!tage_init_done) begin
                    if (tage_init_idx == TAGE_LAST_INDEX) begin
                        tage_init_done <= 1'b1;
                    end else begin
                        tage_init_idx <= tage_init_idx + 1'b1;
                    end
                end
            end

        end else begin : gen_no_tage
            assign tage_pred_taken = bht_weak ? btfn_pred_taken : bht_pred_taken;
        end
    endgenerate

    logic base_branch_dir_pred;
    assign base_branch_dir_pred =
        ENABLE_BPU_TAGE ? tage_pred_taken :
        (bht_weak ? btfn_pred_taken : bht_pred_taken);
    logic branch_dir_pred;
    assign branch_dir_pred = loop_pred_ready ? loop_pred_taken : base_branch_dir_pred;
    logic ras_nonempty;
    assign ras_nonempty = RAS_ENABLED && |ras_sp;
    logic [RAS_INDEX_WIDTH-1:0] ras_top_index;
    assign ras_top_index = {RAS_INDEX_WIDTH{1'b0}};
    logic predict_taken;
    logic predict_branch;
    logic predict_jalr;
    logic [`INST_ADDR_WIDTH-1:0] predict_target;
    // 下方生成块分别为压缩指令模式和固定宽度模式提供预测结果
    // 固定宽度模式由 query_pc_q 驱动 BTB、BHT 和可选 TAGE 的异步读端
    // 这些预测表在当前周期产生 query_pc_q 的预测结果
    logic published_pred_taken;
    logic published_pred_branch;
    logic published_pred_jalr;
    logic [`INST_ADDR_WIDTH-1:0] published_pred_target;
    logic fetch_meta_live_taken;
    logic fetch_meta_live_branch;
    logic fetch_meta_live_jalr;
    // 固定宽度模式在预测错误修正地址或中断入口之后，先跳过该地址本身的预测
    // prediction_suspended 由 IFU 延后一拍的 suspend_after_jump_token_i 和本地等待标记组成
    // 该信号不使用当前周期 BRU 或中断的组合控制
    logic prediction_suspended;

    // 直接由并行 BTB 命中与类别判定结果生成基础预测与目标地址，缩短后级组合级数
    assign predict_taken  = predict_is_uncond_taken || (predict_is_cond_branch && branch_dir_pred);
    assign predict_branch = predict_is_cond_branch && branch_dir_pred;
    assign predict_jalr   = predict_is_jalr;
    // 仅在命中 RET 且 RAS 非空时选用返回栈顶，其余情况直接输出 BTB 目标地址
    assign predict_target = (predict_is_ret && ras_nonempty) ?
        ras_stack[ras_top_index] : btb_hit_target;

    // 固定宽度模式下将不依赖 TAGE 的 BTB 类别与有效门控提前合并，使 branch_dir_pred 末级单级合入 branch_taken_o
    logic branch_taken_uncond_fast;
    logic branch_taken_cond_en_fast;
    logic branch_taken_fixed_fast;
    logic branch_taken_base_en_fast;
    assign branch_taken_uncond_fast =
        pc_valid_i && !prediction_suspended && predict_is_uncond_taken;
    assign branch_taken_cond_en_fast =
        pc_valid_i && !prediction_suspended && predict_is_cond_branch;
    assign branch_taken_fixed_fast =
        branch_taken_uncond_fast || (branch_taken_cond_en_fast && loop_pred_ready && loop_pred_taken);
    assign branch_taken_base_en_fast =
        branch_taken_cond_en_fast && !loop_pred_ready;
    assign branch_taken_o = ENABLE_C ?
        (pc_valid_i && !prediction_suspended && published_pred_taken) :
        (branch_taken_fixed_fast || (branch_taken_base_en_fast && base_branch_dir_pred));
    assign branch_addr_o = prediction_suspended ?
        {`INST_ADDR_WIDTH{1'b0}} : published_pred_target;
    assign pred_taken_o =
        pc_valid_i && !prediction_suspended && published_pred_taken;
    assign is_pred_branch_o =
        pc_valid_i && !prediction_suspended && published_pred_branch;
    assign is_pred_jalr_o =
        pc_valid_i && !prediction_suspended && published_pred_jalr;
    // prediction_suspended 为高时，预测错误修正地址或中断入口的 AXI 请求不产生有效预测
    // 此时预测方向、条件分支标记、JALR 标记和目标地址均输出零
    // 地址修正周期中，AXI AR 通道仍可能接收修正前 PC 的请求，AXI 请求清理逻辑会丢弃该批请求
    // 因此该请求仍保存原先的预测类别，当前 BRU 或中断控制不会直接驱动预测字段的 RAM 写数据
    assign fetch_meta_live_taken =
        !prediction_suspended && published_pred_taken;
    assign fetch_meta_live_branch =
        !prediction_suspended && published_pred_branch;
    assign fetch_meta_live_jalr =
        !prediction_suspended && published_pred_jalr;
    assign pred_target_o = prediction_suspended ?
        {`INST_ADDR_WIDTH{1'b0}} : published_pred_target;

    // 每个被 AXI 接受的读地址都保存对应的预测方向、控制流类别和目标地址
    // 地址 FIFO 与指令 FIFO 使用相同槽编号传递这些字段，直到该请求的指令响应到达
    // 地址侧写入和响应侧复制均使用非阻塞赋值，响应在同一时钟沿只能读取写入前的槽内容
    // 该顺序避免返回指令与新请求的预测字段错配
    generate
        if (!ENABLE_C) begin : gen_fetch_meta_fifo
            localparam int FETCH_META_FLAGS_WIDTH = 3;
            localparam int FETCH_META_DATA_WIDTH = `INST_ADDR_WIDTH;
            localparam int FETCH_META_WIDTH =
                FETCH_META_FLAGS_WIDTH + FETCH_META_DATA_WIDTH;
            function automatic logic [FETCH_META_FLAGS_WIDTH-1:0]
            fetch_meta_flags_code(
                input logic [FETCH_META_FLAGS_WIDTH-1:0] flags_i
            );
                begin
                    case (flags_i)
                        3'b000: fetch_meta_flags_code = 3'b000;
                        3'b001: fetch_meta_flags_code = 3'b001;
                        3'b010: fetch_meta_flags_code = 3'b110;
                        3'b011: fetch_meta_flags_code = 3'b111;
                        3'b100: fetch_meta_flags_code = 3'b100;
                        3'b101: fetch_meta_flags_code = 3'b101;
                        3'b110: fetch_meta_flags_code = 3'b010;
                        3'b111: fetch_meta_flags_code = 3'b011;
                        default: fetch_meta_flags_code = flags_i;
                    endcase
                end
            endfunction
            logic [FETCH_META_FLAGS_WIDTH-1:0] live_fetch_meta_flags;
            assign live_fetch_meta_flags = {
                fetch_meta_live_taken,
                fetch_meta_live_branch,
                fetch_meta_live_jalr
            };
            logic [FETCH_META_FLAGS_WIDTH-1:0] stored_live_fetch_meta_flags;
            assign stored_live_fetch_meta_flags =
                fetch_meta_flags_code(live_fetch_meta_flags);
            logic [FETCH_META_DATA_WIDTH-1:0] live_fetch_meta_data;
            assign live_fetch_meta_data =
                prediction_suspended ? {`INST_ADDR_WIDTH{1'b0}} : pred_target_o;
            // 预测方向和控制流类别只有三个比特，使用四个显式双槽寄存器保存
            // 这样 TAGE 查询路径不会进入目标地址的宽数据存储端口
            // 目标地址使用显式双槽标量寄存器保存
            logic [FETCH_META_FLAGS_WIDTH-1:0] fetch_addr_meta_flags0_q;
            logic [FETCH_META_FLAGS_WIDTH-1:0] fetch_addr_meta_flags1_q;
            logic [FETCH_META_FLAGS_WIDTH-1:0] fetch_inst_meta_flags0_q;
            logic [FETCH_META_FLAGS_WIDTH-1:0] fetch_inst_meta_flags1_q;
            logic [FETCH_META_DATA_WIDTH-1:0] fetch_addr_meta_data0_q;
            logic [FETCH_META_DATA_WIDTH-1:0] fetch_addr_meta_data1_q;
            logic [FETCH_META_DATA_WIDTH-1:0] fetch_inst_meta_data0_q;
            logic [FETCH_META_DATA_WIDTH-1:0] fetch_inst_meta_data1_q;

            // 这些拼接 wire 保留原有的层次化观察名，供定向回归检查预测方向、类别和目标地址
            // 这些 wire 不驱动综合逻辑，实际运行数据使用上方显式标量寄存器（避免推断 RAMD32）
            logic [FETCH_META_WIDTH-1:0] fetch_addr_meta [0:1];
            logic [FETCH_META_WIDTH-1:0] fetch_inst_meta [0:1];
            assign fetch_addr_meta[0] = {
                fetch_meta_flags_code(fetch_addr_meta_flags0_q),
                fetch_addr_meta_data0_q};
            assign fetch_addr_meta[1] = {
                fetch_meta_flags_code(fetch_addr_meta_flags1_q),
                fetch_addr_meta_data1_q};
            assign fetch_inst_meta[0] = {
                fetch_meta_flags_code(fetch_inst_meta_flags0_q),
                fetch_inst_meta_data0_q};
            assign fetch_inst_meta[1] = {
                fetch_meta_flags_code(fetch_inst_meta_flags1_q),
                fetch_inst_meta_data1_q};

            // 存储数组以未知读指针访问时应返回 X
            // 当两个槽内容相同时，三元选择会错误返回已知值，因此此处使用 case 保留 X 传播
            logic [FETCH_META_FLAGS_WIDTH-1:0] selected_fetch_addr_stored_flags;
            logic [FETCH_META_FLAGS_WIDTH-1:0] selected_fetch_inst_stored_flags;
            always_comb begin
                case (fetch_meta_addr_rd_ptr_i)
                    1'b0: selected_fetch_addr_stored_flags =
                        fetch_addr_meta_flags0_q;
                    1'b1: selected_fetch_addr_stored_flags =
                        fetch_addr_meta_flags1_q;
                    default: selected_fetch_addr_stored_flags =
                        {FETCH_META_FLAGS_WIDTH{1'bx}};
                endcase

                case (fetch_meta_inst_rd_ptr_i)
                    1'b0: selected_fetch_inst_stored_flags =
                        fetch_inst_meta_flags0_q;
                    1'b1: selected_fetch_inst_stored_flags =
                        fetch_inst_meta_flags1_q;
                    default: selected_fetch_inst_stored_flags =
                        {FETCH_META_FLAGS_WIDTH{1'bx}};
                endcase
            end

            logic [FETCH_META_FLAGS_WIDTH-1:0] selected_fetch_addr_flags;
            assign selected_fetch_addr_flags =
                fetch_meta_flags_code(selected_fetch_addr_stored_flags);
            logic [FETCH_META_FLAGS_WIDTH-1:0] selected_fetch_inst_flags;
            assign selected_fetch_inst_flags =
                fetch_meta_flags_code(selected_fetch_inst_stored_flags);

            logic [FETCH_META_DATA_WIDTH-1:0] selected_fetch_addr_data;
            logic [FETCH_META_DATA_WIDTH-1:0] selected_fetch_inst_data;
            always_comb begin
                case (fetch_meta_addr_rd_ptr_i)
                    1'b0:    selected_fetch_addr_data = fetch_addr_meta_data0_q;
                    1'b1:    selected_fetch_addr_data = fetch_addr_meta_data1_q;
                    default: selected_fetch_addr_data = {FETCH_META_DATA_WIDTH{1'bx}};
                endcase
                case (fetch_meta_inst_rd_ptr_i)
                    1'b0:    selected_fetch_inst_data = fetch_inst_meta_data0_q;
                    1'b1:    selected_fetch_inst_data = fetch_inst_meta_data1_q;
                    default: selected_fetch_inst_data = {FETCH_META_DATA_WIDTH{1'bx}};
                endcase
            end

            logic [FETCH_META_DATA_WIDTH-1:0] selected_fetch_meta_data;
            assign selected_fetch_meta_data =
                fetch_meta_inst_empty_i ?
                    selected_fetch_addr_data :
                    selected_fetch_inst_data;
            logic [FETCH_META_FLAGS_WIDTH-1:0] selected_fetch_meta_flags;
            assign selected_fetch_meta_flags =
                fetch_meta_inst_empty_i ?
                    selected_fetch_addr_flags : selected_fetch_inst_flags;
            logic [FETCH_META_WIDTH-1:0] selected_fetch_meta;
            assign selected_fetch_meta = {
                selected_fetch_meta_flags, selected_fetch_meta_data};

            always_ff @(posedge clk) begin
                if (fetch_meta_addr_push_i) begin
                    // 存储数组以未知写指针写入时不应修改任何槽
                    // 不能使用 if (ptr)，因为它会将 X 或 Z 视为假并错误写入 slot0
                    case (fetch_meta_addr_push_ptr_i)
                        1'b0: begin
                            fetch_addr_meta_data0_q  <= live_fetch_meta_data;
                            fetch_addr_meta_flags0_q <= stored_live_fetch_meta_flags;
                        end
                        1'b1: begin
                            fetch_addr_meta_data1_q  <= live_fetch_meta_data;
                            fetch_addr_meta_flags1_q <= stored_live_fetch_meta_flags;
                        end
                        default: begin
                        end
                    endcase
                end

                if (fetch_meta_inst_push_i) begin
                    case (fetch_meta_inst_wr_ptr_i)
                        1'b0: begin
                            fetch_inst_meta_data0_q  <= selected_fetch_addr_data;
                            fetch_inst_meta_flags0_q <= selected_fetch_addr_stored_flags;
                        end
                        1'b1: begin
                            fetch_inst_meta_data1_q  <= selected_fetch_addr_data;
                            fetch_inst_meta_flags1_q <= selected_fetch_addr_stored_flags;
                        end
                        default: begin
                        end
                    endcase
                end
            end

            assign {
                fetch_pred_taken_o,
                fetch_is_pred_branch_o,
                fetch_is_pred_jalr_o,
                fetch_pred_target_o
            } = selected_fetch_meta;
        end else begin : gen_no_fetch_meta_fifo
            assign fetch_pred_taken_o = 1'b0;
            assign fetch_is_pred_branch_o = 1'b0;
            assign fetch_is_pred_jalr_o = 1'b0;
            assign fetch_pred_target_o = {`INST_ADDR_WIDTH{1'b0}};
        end
    endgenerate

    logic [BTB_INDEX_WIDTH-1:0] update_btb_idx;
    assign update_btb_idx =
        update_pc_i[BTB_INDEX_WIDTH+PC_ALIGN_BITS-1:PC_ALIGN_BITS] ^
        (BTB_INDEX_FOLD_ACTIVE ?
            BTB_INDEX_WIDTH'({5'b0, update_pc_i[9], update_pc_i[10]}) :
            {BTB_INDEX_WIDTH{1'b0}});
    logic [BTB_TAG_WIDTH-1:0] update_btb_tag;
    assign update_btb_tag =
        update_pc_i[`INST_ADDR_WIDTH-1:BTB_INDEX_WIDTH+PC_ALIGN_BITS];
    logic [BTB_ENTRY_WIDTH-1:0] update_btb_entry;
    assign update_btb_entry =
        {(update_kind_i != `BPKIND_INVALID),
         update_backward_i, update_btb_tag, update_kind_i, update_target_i};
    logic update_is_branch;
    assign update_is_branch = update_valid_i && (update_kind_i == `BPKIND_BRANCH);
    logic update_backward;
    assign update_backward = update_backward_i;
    logic [1:0] bht_update_ctr;
    assign bht_update_ctr = real_taken_i ?
        ((bht_update_ctr_raw == STRONG_TAKEN) ?
            bht_update_ctr_raw : bht_update_ctr_raw + 2'b01) :
        ((bht_update_ctr_raw == STRONG_NOT_TAKEN) ?
            bht_update_ctr_raw : bht_update_ctr_raw - 2'b01);

    // 初始化写优先于训练写，与原单端口数组在同一时钟沿的写入优先级保持一致
    logic bht_write_enable;
    assign bht_write_enable = !bht_init_done || update_is_branch;
    logic [BHT_INDEX_WIDTH-1:0] bht_write_idx;
    assign bht_write_idx =
        bht_init_done ? update_bht_idx : bht_init_idx;
    logic [1:0] bht_write_entry;
    assign bht_write_entry =
        bht_init_done ? bht_update_ctr : WEAK_NOT_TAKEN;

    gnrl_ram_2r1w_async #(
        .DATA_WIDTH (2),
        .ADDR_WIDTH (BHT_INDEX_WIDTH),
        .DEPTH      (BHT_ENTRIES)
    ) u_bht (
        .clk            (clk),
        .write_enable_i (bht_write_enable),
        .write_addr_i   (bht_write_idx),
        .write_data_i   (bht_write_entry),
        .read0_addr_i   (bht_idx),
        .read0_data_o   (bht_ctr_raw),
        .read1_addr_i   (update_bht_idx),
        .read1_data_o   (bht_update_ctr_raw)
    );

    logic btb_update_write;
    assign btb_update_write = update_valid_i &&
        ((update_kind_i != `BPKIND_BRANCH) || real_taken_i);
    logic btb_write_enable;
    assign btb_write_enable = !btb_init_done || btb_update_write;
    logic [BTB_INDEX_WIDTH-1:0] btb_write_idx;
    assign btb_write_idx =
        btb_init_done ? update_btb_idx : btb_init_idx;
    logic [BTB_ENTRY_WIDTH-1:0] btb_write_entry;
    assign btb_write_entry =
        btb_init_done ? update_btb_entry : {BTB_ENTRY_WIDTH{1'b0}};

    generate
        if (BTB_SPLIT_64X2) begin : gen_btb_ram_split64
            // 显式拆分为双 64 项异步读 RAM，消除 128 项分布式 RAM 后置 Bank 多路复用与进位链比较器级联
            localparam int BTB_TAG_CHUNKS    = (BTB_TAG_WIDTH + 2) / 3;
            localparam int BTB_TAG_CHUNKS_LO = BTB_TAG_CHUNKS / 2;

            logic                       btb_wr_en_b0;
            logic                       btb_wr_en_b1;
            logic [BTB_ENTRY_WIDTH-1:0] btb_hit_entry_b0;
            logic [BTB_ENTRY_WIDTH-1:0] btb_hit_entry_b1;
            logic                       btb_bank_sel;

            assign btb_wr_en_b0 = btb_write_enable && !btb_write_idx[6];
            assign btb_wr_en_b1 = btb_write_enable &&  btb_write_idx[6];
            assign btb_bank_sel = btb_idx[6];

            gnrl_ram_1r1w_async #(
                .DATA_WIDTH (BTB_ENTRY_WIDTH),
                .ADDR_WIDTH (6),
                .DEPTH      (64)
            ) u_btb_b0 (
                .clk            (clk),
                .write_enable_i (btb_wr_en_b0),
                .write_addr_i   (btb_write_idx[5:0]),
                .write_data_i   (btb_write_entry),
                .read_addr_i    (btb_idx[5:0]),
                .read_data_o    (btb_hit_entry_b0)
            );

            gnrl_ram_1r1w_async #(
                .DATA_WIDTH (BTB_ENTRY_WIDTH),
                .ADDR_WIDTH (6),
                .DEPTH      (64)
            ) u_btb_b1 (
                .clk            (clk),
                .write_enable_i (btb_wr_en_b1),
                .write_addr_i   (btb_write_idx[5:0]),
                .write_data_i   (btb_write_entry),
                .read_addr_i    (btb_idx[5:0]),
                .read_data_o    (btb_hit_entry_b1)
            );

            assign btb_hit_entry = btb_bank_sel ?
                btb_hit_entry_b1 : btb_hit_entry_b0;

            logic [BTB_TAG_WIDTH-1:0]  b0_tag;
            logic [BTB_TAG_WIDTH-1:0]  b1_tag;
            logic                      b0_valid;
            logic                      b1_valid;
            logic [`BP_KIND_WIDTH-1:0] b0_kind;
            logic [`BP_KIND_WIDTH-1:0] b1_kind;

            assign b0_tag   = btb_hit_entry_b0[BTB_TAG_LSB +: BTB_TAG_WIDTH];
            assign b1_tag   = btb_hit_entry_b1[BTB_TAG_LSB +: BTB_TAG_WIDTH];
            assign b0_valid = btb_hit_entry_b0[BTB_VALID_LSB];
            assign b1_valid = btb_hit_entry_b1[BTB_VALID_LSB];
            assign b0_kind  = btb_hit_entry_b0[BTB_KIND_LSB +: `BP_KIND_WIDTH];
            assign b1_kind  = btb_hit_entry_b1[BTB_KIND_LSB +: `BP_KIND_WIDTH];

            // 第 1 级：每 3-bit 打包为单级 6-LUT 标签比较，并同步译码各 Bank 控制流类别
            logic [BTB_TAG_CHUNKS-1:0] b0_tag_eq;
            logic [BTB_TAG_CHUNKS-1:0] b1_tag_eq;
            for (genvar c = 0; c < BTB_TAG_CHUNKS; c = c + 1) begin : gen_btb_tag_chunk
                localparam int CHUNK_LSB = c * 3;
                localparam int CHUNK_W   =
                    ((BTB_TAG_WIDTH - CHUNK_LSB) >= 3) ? 3 : (BTB_TAG_WIDTH - CHUNK_LSB);
                assign b0_tag_eq[c] =
                    (b0_tag[CHUNK_LSB +: CHUNK_W] == btb_pc_tag[CHUNK_LSB +: CHUNK_W]);
                assign b1_tag_eq[c] =
                    (b1_tag[CHUNK_LSB +: CHUNK_W] == btb_pc_tag[CHUNK_LSB +: CHUNK_W]);
            end

            logic b0_is_branch;
            logic b0_is_uncond;
            logic b0_is_ret;
            logic b0_is_jalr;
            logic b1_is_branch;
            logic b1_is_uncond;
            logic b1_is_ret;
            logic b1_is_jalr;

            assign b0_is_branch = (b0_kind == `BPKIND_BRANCH);
            assign b0_is_uncond =
                (b0_kind == `BPKIND_JAL) || (b0_kind == `BPKIND_CALL) ||
                (b0_kind == `BPKIND_RET) || (b0_kind == `BPKIND_INDIRECT) ||
                (b0_kind == `BPKIND_ICALL);
            assign b0_is_ret  = (b0_kind == `BPKIND_RET);
            assign b0_is_jalr =
                (b0_kind == `BPKIND_RET) || (b0_kind == `BPKIND_INDIRECT) ||
                (b0_kind == `BPKIND_ICALL);

            assign b1_is_branch = (b1_kind == `BPKIND_BRANCH);
            assign b1_is_uncond =
                (b1_kind == `BPKIND_JAL) || (b1_kind == `BPKIND_CALL) ||
                (b1_kind == `BPKIND_RET) || (b1_kind == `BPKIND_INDIRECT) ||
                (b1_kind == `BPKIND_ICALL);
            assign b1_is_ret  = (b1_kind == `BPKIND_RET);
            assign b1_is_jalr =
                (b1_kind == `BPKIND_RET) || (b1_kind == `BPKIND_INDIRECT) ||
                (b1_kind == `BPKIND_ICALL);

            // 第 2 级：每个 Bank 内以 6-LUT 平衡归约高低半段标签比较、有效位与类别
            logic b0_hit_lo;
            logic b0_branch_hi;
            logic b0_uncond_hi;
            logic b0_ret_hi;
            logic b0_jalr_hi;
            logic b1_hit_lo;
            logic b1_branch_hi;
            logic b1_uncond_hi;
            logic b1_ret_hi;
            logic b1_jalr_hi;

            assign b0_hit_lo    = (&b0_tag_eq[BTB_TAG_CHUNKS_LO-1:0]) && !btb_bank_sel && b0_valid;
            assign b0_branch_hi = (&b0_tag_eq[BTB_TAG_CHUNKS-1:BTB_TAG_CHUNKS_LO]) && btb_init_done && b0_is_branch;
            assign b0_uncond_hi = (&b0_tag_eq[BTB_TAG_CHUNKS-1:BTB_TAG_CHUNKS_LO]) && btb_init_done && b0_is_uncond;
            assign b0_ret_hi    = (&b0_tag_eq[BTB_TAG_CHUNKS-1:BTB_TAG_CHUNKS_LO]) && btb_init_done && b0_is_ret;
            assign b0_jalr_hi   = (&b0_tag_eq[BTB_TAG_CHUNKS-1:BTB_TAG_CHUNKS_LO]) && btb_init_done && b0_is_jalr;

            assign b1_hit_lo    = (&b1_tag_eq[BTB_TAG_CHUNKS_LO-1:0]) &&  btb_bank_sel && b1_valid;
            assign b1_branch_hi = (&b1_tag_eq[BTB_TAG_CHUNKS-1:BTB_TAG_CHUNKS_LO]) && btb_init_done && b1_is_branch;
            assign b1_uncond_hi = (&b1_tag_eq[BTB_TAG_CHUNKS-1:BTB_TAG_CHUNKS_LO]) && btb_init_done && b1_is_uncond;
            assign b1_ret_hi    = (&b1_tag_eq[BTB_TAG_CHUNKS-1:BTB_TAG_CHUNKS_LO]) && btb_init_done && b1_is_ret;
            assign b1_jalr_hi   = (&b1_tag_eq[BTB_TAG_CHUNKS-1:BTB_TAG_CHUNKS_LO]) && btb_init_done && b1_is_jalr;

            // 第 3 级：单级 LUT4 合并双 Bank 命中与类别输出
            assign predict_is_cond_branch  = (b0_hit_lo && b0_branch_hi) || (b1_hit_lo && b1_branch_hi);
            assign predict_is_uncond_taken = (b0_hit_lo && b0_uncond_hi) || (b1_hit_lo && b1_uncond_hi);
            assign predict_is_ret          = (b0_hit_lo && b0_ret_hi)    || (b1_hit_lo && b1_ret_hi);
            assign predict_is_jalr         = (b0_hit_lo && b0_jalr_hi)   || (b1_hit_lo && b1_jalr_hi);
            assign btb_kind_is_ret         = btb_bank_sel ? b1_is_ret : b0_is_ret;
        end else begin : gen_btb_ram_single
            logic [BTB_TAG_WIDTH-1:0]  btb_hit_tag;
            logic                      btb_hit_valid;
            logic [`BP_KIND_WIDTH-1:0] btb_hit_kind;
            logic                      btb_tag_match;
            logic                      btb_hit;

            gnrl_ram_1r1w_async #(
                .DATA_WIDTH (BTB_ENTRY_WIDTH),
                .ADDR_WIDTH (BTB_INDEX_WIDTH),
                .DEPTH      (BTB_SETS)
            ) u_btb (
                .clk            (clk),
                .write_enable_i (btb_write_enable),
                .write_addr_i   (btb_write_idx),
                .write_data_i   (btb_write_entry),
                .read_addr_i    (btb_idx),
                .read_data_o    (btb_hit_entry)
            );

            assign btb_hit_tag   = btb_hit_entry[BTB_TAG_LSB +: BTB_TAG_WIDTH];
            assign btb_hit_valid = btb_hit_entry[BTB_VALID_LSB];
            assign btb_hit_kind  = btb_hit_entry[BTB_KIND_LSB +: `BP_KIND_WIDTH];
            assign btb_tag_match = (btb_hit_tag == btb_pc_tag);
            assign btb_hit       = btb_init_done && btb_hit_valid && btb_tag_match;

            assign predict_is_cond_branch =
                btb_hit && (btb_hit_kind == `BPKIND_BRANCH);
            assign predict_is_uncond_taken =
                btb_hit &&
                ((btb_hit_kind == `BPKIND_JAL) ||
                 (btb_hit_kind == `BPKIND_CALL) ||
                 (btb_hit_kind == `BPKIND_RET) ||
                 (btb_hit_kind == `BPKIND_INDIRECT) ||
                 (btb_hit_kind == `BPKIND_ICALL));
            assign predict_is_ret =
                btb_hit && (btb_hit_kind == `BPKIND_RET);
            assign predict_is_jalr =
                btb_hit &&
                ((btb_hit_kind == `BPKIND_RET) ||
                 (btb_hit_kind == `BPKIND_INDIRECT) ||
                 (btb_hit_kind == `BPKIND_ICALL));
            assign btb_kind_is_ret = (btb_hit_kind == `BPKIND_RET);
        end
    endgenerate

    logic [LOOP_INDEX_WIDTH-1:0] loop_update_index;
    assign loop_update_index =
        update_pc_i[PC_ALIGN_BITS+:LOOP_INDEX_WIDTH];
    logic [LOOP_TAG_WIDTH-1:0] loop_update_tag;
    assign loop_update_tag =
        update_pc_i[LOOP_TAG_LSB+:LOOP_TAG_WIDTH];
    logic loop_update_hit;
    assign loop_update_hit =
        ENABLE_LOOP_PRED &&
        loop_valid[loop_update_index] &&
        (loop_tag[loop_update_index] == loop_update_tag);
    logic loop_iter_sat;
    assign loop_iter_sat = &loop_iter[loop_update_index];
    logic [LOOP_COUNT_WIDTH-1:0] loop_cur_iter;
    logic [LOOP_COUNT_WIDTH-1:0] loop_cur_trip;
    logic [1:0]                  loop_cur_conf;
    assign loop_cur_iter = loop_iter[loop_update_index];
    assign loop_cur_trip = loop_trip[loop_update_index];
    assign loop_cur_conf = loop_conf[loop_update_index];
    logic [LOOP_COUNT_WIDTH-1:0] loop_iter_plus1;
    assign loop_iter_plus1 =
        loop_iter_sat ? {LOOP_COUNT_WIDTH{1'b1}} :
                        (loop_cur_iter + {{(LOOP_COUNT_WIDTH-1){1'b0}}, 1'b1});
    logic loop_trip_match;
    assign loop_trip_match =
        !loop_iter_sat && (loop_cur_trip == loop_iter_plus1) &&
        (loop_cur_trip != {LOOP_COUNT_WIDTH{1'b0}});
    logic loop_upd_en;
    assign loop_upd_en = ENABLE_LOOP_PRED && update_is_branch && update_backward;
    logic [LOOP_COUNT_WIDTH-1:0] loop_next_trip;
    logic [LOOP_COUNT_WIDTH-1:0] loop_next_iter;
    logic [1:0]                  loop_next_conf;
    assign loop_next_trip =
        !loop_update_hit ? {LOOP_COUNT_WIDTH{1'b0}} :
        real_taken_i     ? loop_cur_trip :
        loop_trip_match  ? loop_cur_trip :
                           loop_iter_plus1;
    assign loop_next_iter =
        !loop_update_hit ? (real_taken_i ? {{(LOOP_COUNT_WIDTH-1){1'b0}}, 1'b1} : {LOOP_COUNT_WIDTH{1'b0}}) :
        real_taken_i     ? loop_iter_plus1 :
                           {LOOP_COUNT_WIDTH{1'b0}};
    assign loop_next_conf =
        !loop_update_hit ? 2'b00 :
        real_taken_i     ? loop_cur_conf :
        loop_trip_match  ? ((loop_cur_conf == 2'b11) ? 2'b11 : (loop_cur_conf + 2'b01)) :
                           2'b00;

    // 循环预测有效位异步复位；共享单份次态计算并按索引使能写入，降低面积与 LUT 级数
    integer loop_i;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (loop_i = 0; loop_i < LOOP_ENTRIES; loop_i = loop_i + 1) begin
                loop_valid[loop_i] <= 1'b0;
            end
        end else if (loop_upd_en) begin
            loop_valid[loop_update_index] <= 1'b1;
        end
    end

    // 循环预测训练状态机只更新已恢复的后向分支，饱和计数不触发置信度递增
    always_ff @(posedge clk) begin
        if (loop_upd_en) begin
            loop_tag[loop_update_index]  <= loop_update_tag;
            loop_trip[loop_update_index] <= loop_next_trip;
            loop_iter[loop_update_index] <= loop_next_iter;
            loop_conf[loop_update_index] <= loop_next_conf;
        end
    end

    // 压缩指令模式直接使用 IFU PC，固定宽度模式保存下一次查询地址
    // 两套状态由静态参数隔离，未选择的一套不会生成硬件
    generate
        if (ENABLE_C) begin : gen_c_predictor_state
            assign predictor_pc = pc_i;
            assign published_pred_taken = predict_taken;
            assign published_pred_branch = predict_branch;
            assign published_pred_jalr = predict_jalr;
            assign published_pred_target = predict_target;
            assign prediction_suspended = 1'b0;
        end else begin : gen_no_c_predictor_state
            // 固定宽度模式在 query_pc_q 中保存下一次查询地址
            // 下一周期，唯一的 BTB、BHT 和 TAGE 异步读端由该寄存器驱动
            logic [`INST_ADDR_WIDTH-1:0] query_pc_q;
            // IFU 的恢复标记只持续一拍，AXI 读地址通道 stall 时无法覆盖完整恢复过程
            // 预测错误修正地址或中断入口尚未完成 AXI 地址握手时，该寄存器延长预测关闭状态
            // 该寄存器不使用当前 BRU 的组合控制
            logic                        suspend_after_jump_hold_q;
            logic                        suspend_after_jump_active;
            logic                        normal_query_advance;

            assign predictor_pc = query_pc_q;
            assign published_pred_taken = predict_taken;
            assign published_pred_branch = predict_branch;
            assign published_pred_jalr = predict_jalr;
            assign published_pred_target = predict_target;

            // 正常查询时，预测跳转采用最终预测目标地址，顺序执行采用当前 query_pc_q 加 4
            // 此选择器不使用 pc_valid_i，因为 BRU 跳转地址修正会将 pc_valid_i 清零
            // 若使用 pc_valid_i，BRU 控制会进入 query_pc_q 的更新路径
            // 本预测结果只更新 query_pc_q，不驱动 IFU 架构 PC、AXI 清理或保存到请求 FIFO 的预测字段
            // published_pred_target 已包含 RAS 为 RET 选择的返回地址，不能改为原始 BTB 目标地址
            // 统一字递增器：映射为单条连续进位链（FPGA 为 CARRY4，ASIC 为并行前缀递增器），避免高位退化为串行 LUT4 纹波
            function automatic logic [`INST_ADDR_WIDTH-1:0] fast_inc_pc4(
                input logic [`INST_ADDR_WIDTH-1:0] pc_val
            );
                localparam int WORD_W = `INST_ADDR_WIDTH - 2;
                logic [WORD_W-1:0] word_inc;
                word_inc = pc_val[`INST_ADDR_WIDTH-1:2] + {{(WORD_W-1){1'b0}}, 1'b1};
                fast_inc_pc4 = {word_inc, pc_val[1:0]};
            endfunction



            // 预测关闭状态由 IFU 已寄存的一拍恢复标记和本地 stall 状态组成
            // AXI 地址通道没有 stall 时，关闭状态只持续一拍
            // 预测错误修正地址或中断入口尚未完成 AXI 地址握手时，本地状态会延长关闭时间
            // 两个控制均不选择当前 BRU 地址，也不参与 BTB、BHT 或 TAGE 的读地址选择
            assign suspend_after_jump_active = suspend_after_jump_token_i ||
                                                suspend_after_jump_hold_q;
            assign prediction_suspended = suspend_after_jump_active;
            assign normal_query_advance = lookup_advance_i &&
                                          !suspend_after_jump_active;

            // 扁平化 query_pc_q 次态选择：将不依赖 BTB 命中的顺序/恢复候选与跳转目标并行预计算，
            // 使 BTB 命中与 TAGE/BHT 方向预测在末级 5-input LUT 直接选择 query_pc_q 次态
            logic                        query_pc_normal_en;
            logic [`INST_ADDR_WIDTH-1:0] query_pc_fallthrough_next;
            logic                        query_pc_use_ras_target;
            logic [`INST_ADDR_WIDTH-1:0] query_pc_btb_target;
            logic                        query_pc_take_uncond;
            logic                        query_pc_take_cond_en;
            logic [`INST_ADDR_WIDTH-1:0] query_pc_next_fast;

            logic query_pc_ce;
            assign query_pc_ce =
                cond_recovery_select_i || suspend_after_jump_active || lookup_advance_i;
            assign query_pc_normal_en =
                !cond_recovery_select_i && normal_query_advance;
            logic [`INST_ADDR_WIDTH-1:0] shared_inc_pc_in;
            logic [`INST_ADDR_WIDTH-1:0] shared_inc_pc_plus4;
            assign shared_inc_pc_in = suspend_after_jump_active ? pc_i : query_pc_q;
            assign shared_inc_pc_plus4 = fast_inc_pc4(shared_inc_pc_in);
            // 保持语义已由 query_pc_ce 显式门控，此处退化为 2:1 选择以缩短 D/CE 关键路径
            assign query_pc_fallthrough_next =
                cond_recovery_select_i ? cond_recovery_pc_i : shared_inc_pc_plus4;
            // 仅在 BTB 命中且跳转生效时使用该目标，因此 RAS 选择无需等待 btb_tag_match
            assign query_pc_use_ras_target = btb_kind_is_ret && ras_nonempty;
            assign query_pc_btb_target = query_pc_use_ras_target ?
                ras_stack[ras_top_index] : btb_hit_target;
            assign query_pc_take_uncond =
                query_pc_normal_en && predict_is_uncond_taken;
            assign query_pc_take_cond_en =
                query_pc_normal_en && predict_is_cond_branch;
            logic query_pc_take_fixed;
            logic query_pc_take_base_en;
            assign query_pc_take_fixed =
                query_pc_take_uncond || (query_pc_take_cond_en && loop_pred_ready && loop_pred_taken);
            assign query_pc_take_base_en =
                query_pc_take_cond_en && !loop_pred_ready;
            assign query_pc_next_fast =
                (query_pc_take_fixed || (query_pc_take_base_en && base_branch_dir_pred)) ?
                    query_pc_btb_target : query_pc_fallthrough_next;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    query_pc_q <= reset_pc_i;
                    suspend_after_jump_hold_q <= 1'b0;
                end else begin
                    // 条件分支方向预测错误使用独立的提前恢复信息
                    // 中断优先时，上层不会同时请求该恢复，因此该恢复可清除此前因 AXI stall 延长的关闭状态
                    if (cond_recovery_select_i) begin
                        suspend_after_jump_hold_q <= 1'b0;
                    end else if (suspend_after_jump_token_i) begin
                        // 恢复标记首次有效而 lookup_advance_i 为低时，继续关闭预测
                        // 关闭状态持续到 AXI AR 通道接受已寄存 IFU PC 的请求
                        suspend_after_jump_hold_q <= !lookup_advance_i;
                    end else if (suspend_after_jump_hold_q &&
                                 lookup_advance_i) begin
                        suspend_after_jump_hold_q <= 1'b0;
                    end

                    if (query_pc_ce) begin
                        query_pc_q <= query_pc_next_fast;
                    end
                end
            end
        end
    endgenerate

    // BHT 与 RAS 时序块维护初始化和返回栈状态
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bht_init_done <= 1'b0;
            bht_init_idx <= {BHT_INDEX_WIDTH{1'b0}};
            ras_sp <= {RAS_PTR_WIDTH{1'b0}};
        end else begin
            if (!bht_init_done) begin
                if (bht_init_idx == BHT_LAST_INDEX) begin
                    bht_init_done <= 1'b1;
                end
                bht_init_idx <= bht_init_idx + 1'b1;
            end

            if (RAS_ENABLED && update_valid_i &&
                ((update_kind_i == `BPKIND_CALL) ||
                 (update_kind_i == `BPKIND_ICALL))) begin
                if (ras_sp < RAS_DEPTH_VALUE) begin
                    ras_sp <= ras_sp + {{(RAS_PTR_WIDTH-1){1'b0}}, 1'b1};
                end
            end else if (RAS_ENABLED && update_valid_i && (update_kind_i == `BPKIND_RET)) begin
                if (ras_sp != {RAS_PTR_WIDTH{1'b0}}) begin
                    ras_sp <= ras_sp - {{(RAS_PTR_WIDTH-1){1'b0}}, 1'b1};
                end
            end
        end
    end

    // BTB 初始化状态机只清除有效位，目标与标签数据在无效时无需复位
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            btb_init_done <= 1'b0;
            btb_init_idx <= {BTB_INDEX_WIDTH{1'b0}};
        end else if (!btb_init_done) begin
            if (btb_init_idx == BTB_LAST_INDEX) begin
                btb_init_done <= 1'b1;
            end else begin
                btb_init_idx <= btb_init_idx + 1'b1;
            end
        end
    end

    // 移位式 RAS：栈顶恒位于 ras_stack[0]，消除读端多路复用并避免嵌套超深覆写栈底
    integer ras_i;
    always_ff @(posedge clk) begin
        if (RAS_ENABLED && update_valid_i) begin
            if ((update_kind_i == `BPKIND_CALL) ||
                (update_kind_i == `BPKIND_ICALL)) begin
                ras_stack[0] <= update_next_i;
                for (ras_i = 1; ras_i < RAS_DEPTH; ras_i = ras_i + 1) begin
                    ras_stack[ras_i] <= ras_stack[ras_i - 1];
                end
            end else if ((update_kind_i == `BPKIND_RET) && (ras_sp != {RAS_PTR_WIDTH{1'b0}})) begin
                for (ras_i = 0; ras_i < RAS_DEPTH - 1; ras_i = ras_i + 1) begin
                    ras_stack[ras_i] <= ras_stack[ras_i + 1];
                end
            end
        end
    end
endmodule
