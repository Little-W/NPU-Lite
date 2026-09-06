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
    parameter int BPU_GHR_BITS          = 2,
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
    // 条件分支方向预测错误时，IFU 同时提供实际方向对应的 GHR
    // BPU 使用该 GHR 开始下一次查询，不为另一个地址额外读取预测表
    input wire [BPU_GHR_BITS-1:0]     cond_recovery_ghr_i,
    // 条件分支方向预测错误时，IFU 置位该信号
    // BPU 在同一时钟沿采样 cond_recovery_pc_i 和 cond_recovery_ghr_i
    // 下一周期 BPU 从条件分支实际下一条地址开始查询
    input wire                        cond_recovery_select_i,
    output wire                        branch_taken_o,
    output wire [`INST_ADDR_WIDTH-1:0] branch_addr_o,
    output wire                        pred_taken_o,
    output wire                        is_pred_branch_o,
    output wire                        is_pred_jalr_o,
    output wire [`INST_ADDR_WIDTH-1:0] pred_target_o,
    output wire [BPU_GHR_BITS-1:0]     pred_ghr_o,

    // 固定宽度模式在 AXI 读地址握手时保存该地址的预测方向、控制流类别、目标地址和 GHR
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
    output wire [BPU_GHR_BITS-1:0]     fetch_pred_ghr_o,

    input wire                        update_valid_i,
    input wire [`INST_ADDR_WIDTH-1:0] update_pc_i,
    input wire [`INST_ADDR_WIDTH-1:0] update_target_i,
    input wire [`INST_ADDR_WIDTH-1:0] update_next_i,
    input wire [`BP_KIND_WIDTH-1:0]   update_kind_i,
    input wire                        real_taken_i,
    input wire                        update_backward_i,
    input wire [BPU_GHR_BITS-1:0]     update_ghr_i
);
    localparam int BTB_SETS_REQ = (BPU_BTB_SETS < 2) ? 2 : BPU_BTB_SETS;
    localparam int BTB_INDEX_WIDTH = $clog2(BTB_SETS_REQ);
    localparam int BTB_SETS = (1 << BTB_INDEX_WIDTH);
    // 非压缩模式且 BTB 为 128 项时，BTB 使用固定的折叠索引规则
    localparam bit BTB_INDEX_FOLD_ACTIVE =
        !ENABLE_C && (BTB_INDEX_WIDTH == 7);
    localparam [BTB_INDEX_WIDTH-1:0] BTB_LAST_INDEX =
        BTB_INDEX_WIDTH'(BTB_SETS - 1);
    localparam int PC_ALIGN_BITS = ENABLE_C ? 1 : 2;
    localparam int BTB_TAG_WIDTH = `INST_ADDR_WIDTH - BTB_INDEX_WIDTH - PC_ALIGN_BITS;
    localparam int BHT_REQ = (BPU_GSHARE_ENTRIES < 2) ? 2 : BPU_GSHARE_ENTRIES;
    localparam int BHT_INDEX_WIDTH = $clog2(BHT_REQ);
    localparam int BHT_ENTRIES = (1 << BHT_INDEX_WIDTH);
    localparam [BHT_INDEX_WIDTH-1:0] BHT_LAST_INDEX =
        BHT_INDEX_WIDTH'(BHT_ENTRIES - 1);
    localparam int GHR_WIDTH = (BPU_GHR_BITS < 1) ? 1 : BPU_GHR_BITS;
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
    reg btb_init_done;
    reg [BTB_INDEX_WIDTH-1:0] btb_init_idx;

    // BHT 的两个异步读端分别服务当前预测和训练前的旧计数器读取
    reg bht_init_done;
    reg [BHT_INDEX_WIDTH-1:0] bht_init_idx;
    reg loop_valid [0:LOOP_ENTRIES-1];
    reg [LOOP_TAG_WIDTH-1:0] loop_tag [0:LOOP_ENTRIES-1];
    reg [LOOP_COUNT_WIDTH-1:0] loop_trip [0:LOOP_ENTRIES-1];
    reg [LOOP_COUNT_WIDTH-1:0] loop_iter [0:LOOP_ENTRIES-1];
    reg [1:0] loop_conf [0:LOOP_ENTRIES-1];

    // RAS 保存调用指令的返回地址，后续时序块负责更新并限制栈指针范围
    reg [`INST_ADDR_WIDTH-1:0] ras_stack [0:RAS_DEPTH-1];
    reg [RAS_PTR_WIDTH-1:0] ras_sp;

    // predictor_pc 始终表示本周期查询预测表的地址
    // 压缩指令模式和固定宽度模式分别在下方生成该地址，未选择的状态不会生成硬件
    wire [`INST_ADDR_WIDTH-1:0] predictor_pc;

    // BTB 对当前查询地址并行读取标签和目标地址，并完成命中比较
    // 折叠使能和索引宽度均为静态参数，未使用折叠时综合会化简为直接取位
    wire [BTB_INDEX_WIDTH-1:0] btb_idx =
        predictor_pc[BTB_INDEX_WIDTH+PC_ALIGN_BITS-1:PC_ALIGN_BITS] ^
        (BTB_INDEX_FOLD_ACTIVE ?
            BTB_INDEX_WIDTH'({5'b0, predictor_pc[9], predictor_pc[10]}) :
            {BTB_INDEX_WIDTH{1'b0}});
    wire [BTB_TAG_WIDTH-1:0] btb_pc_tag =
        predictor_pc[`INST_ADDR_WIDTH-1:BTB_INDEX_WIDTH+PC_ALIGN_BITS];
    wire [BTB_ENTRY_WIDTH-1:0] btb_hit_entry;
    wire [BTB_TAG_WIDTH-1:0] btb_hit_tag =
        btb_hit_entry[BTB_TAG_LSB +: BTB_TAG_WIDTH];
    wire btb_hit_valid = btb_hit_entry[BTB_VALID_LSB];
    wire btb_tag_match;
    wire btb_hit = btb_init_done && btb_hit_valid && btb_tag_match;
    wire [`BP_KIND_WIDTH-1:0] btb_hit_kind =
        btb_hit_entry[BTB_KIND_LSB +: `BP_KIND_WIDTH];
    wire [`INST_ADDR_WIDTH-1:0] btb_hit_target =
        btb_hit_entry[BTB_TARGET_LSB +: `INST_ADDR_WIDTH];
    wire btb_hit_backward = btb_hit_entry[BTB_BACKWARD_LSB];

    // 标签比较仅针对当前查询地址进行；每张 BTB 表项只保存一份
    assign btb_tag_match = (btb_hit_tag == btb_pc_tag);

    // 压缩指令模式使用按提交顺序更新的 GHR
    // 固定宽度模式保存每次查询对应的 GHR，两种状态由生成块分开
    wire [GHR_WIDTH-1:0] predictor_ghr;
    wire [BHT_INDEX_WIDTH-1:0] predictor_ghr_bht_fold;
    wire [BHT_INDEX_WIDTH-1:0] update_ghr_bht_fold;
    // GHR 折叠只依赖静态宽度
    // 短 GHR 直接连接或零扩展，长 GHR 才生成固定异或树
    generate
        if (GHR_WIDTH == BHT_INDEX_WIDTH) begin : gen_bht_ghr_fold_direct
            assign predictor_ghr_bht_fold = predictor_ghr;
            assign update_ghr_bht_fold = update_ghr_i;
        end else if (GHR_WIDTH < BHT_INDEX_WIDTH) begin : gen_bht_ghr_fold_extend
            assign predictor_ghr_bht_fold =
                {{(BHT_INDEX_WIDTH-GHR_WIDTH){1'b0}}, predictor_ghr};
            assign update_ghr_bht_fold =
                {{(BHT_INDEX_WIDTH-GHR_WIDTH){1'b0}}, update_ghr_i};
        end else begin : gen_bht_ghr_fold_xor
            for (genvar fold_bit = 0;
                 fold_bit < BHT_INDEX_WIDTH;
                 fold_bit = fold_bit + 1) begin : gen_bht_fold_bit
                wire [GHR_WIDTH-1:0] predictor_terms;
                wire [GHR_WIDTH-1:0] update_terms;

                for (genvar hist_bit = 0;
                     hist_bit < GHR_WIDTH;
                     hist_bit = hist_bit + 1) begin : gen_bht_hist_bit
                    if ((hist_bit % BHT_INDEX_WIDTH) == fold_bit) begin
                        assign predictor_terms[hist_bit] =
                            predictor_ghr[hist_bit];
                        assign update_terms[hist_bit] = update_ghr_i[hist_bit];
                    end else begin
                        assign predictor_terms[hist_bit] = 1'b0;
                        assign update_terms[hist_bit] = 1'b0;
                    end
                end

                assign predictor_ghr_bht_fold[fold_bit] = ^predictor_terms;
                assign update_ghr_bht_fold[fold_bit] = ^update_terms;
            end
        end
    endgenerate

    wire [BHT_INDEX_WIDTH-1:0] bht_idx =
        predictor_pc[BHT_INDEX_WIDTH+PC_ALIGN_BITS-1:PC_ALIGN_BITS] ^
        predictor_ghr_bht_fold;
    wire [1:0] bht_ctr_raw;
    wire [1:0] bht_ctr = bht_init_done ? bht_ctr_raw : WEAK_NOT_TAKEN;
    wire bht_pred_taken = bht_ctr[1];
    wire bht_weak = (bht_ctr == WEAK_NOT_TAKEN) || (bht_ctr == WEAK_TAKEN);
    // 训练时将分支方向写入 BTB，预测时直接读取该位
    // 这避免在每次预测中比较完整目标地址与 PC 来判断前向或后向分支
    wire btfn_pred_taken = btb_hit_backward;
    wire [LOOP_INDEX_WIDTH-1:0] loop_pred_index =
        predictor_pc[PC_ALIGN_BITS+:LOOP_INDEX_WIDTH];
    wire [LOOP_TAG_WIDTH-1:0] loop_pred_tag =
        predictor_pc[LOOP_TAG_LSB+:LOOP_TAG_WIDTH];
    // 只有 BTB 将当前控制流类别识别为条件分支时，方向预测才生效
    // BTB 类别在表项中保存，方向选择无需重复经过类别判断逻辑
    wire loop_pred_hit =
        ENABLE_LOOP_PRED && btb_hit_backward &&
        loop_valid[loop_pred_index] &&
        (loop_tag[loop_pred_index] == loop_pred_tag);
    wire loop_pred_ready =
        loop_pred_hit &&
        loop_conf[loop_pred_index][1] &&
        (loop_trip[loop_pred_index] != {LOOP_COUNT_WIDTH{1'b0}});
    wire loop_pred_last_iter =
        loop_iter[loop_pred_index] ==
        (loop_trip[loop_pred_index] - {{(LOOP_COUNT_WIDTH-1){1'b0}}, 1'b1});
    wire loop_pred_taken = !loop_pred_last_iter;

    // BHT 的第二读端专用于训练时读取旧计数器，预测地址只占用第一读端
    wire [BHT_INDEX_WIDTH-1:0] update_bht_idx =
        update_pc_i[BHT_INDEX_WIDTH+PC_ALIGN_BITS-1:PC_ALIGN_BITS] ^
        update_ghr_bht_fold;
    wire [1:0] bht_update_ctr_raw;
    // TAGE 只读取当前查询地址；它的第二读端同样用于训练
    wire tage_pred_taken;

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
            // 当所有启用的历史长度都覆盖完整 GHR 时，各 TAGE 表的训练索引和标签相同
            // 该配置只需寄存一份训练索引和标签，各表的 RAM 读写时序保持不变
            localparam bit TAGE_UPDATE_METADATA_SHARED =
                (BPU_TAGE_HIST0 >= GHR_WIDTH) &&
                (BPU_TAGE_HIST1 >= GHR_WIDTH) &&
                (BPU_TAGE_HIST2 >= GHR_WIDTH) &&
                (BPU_TAGE_HIST3 >= GHR_WIDTH);
            localparam [TAGE_INDEX_WIDTH-1:0] TAGE_LAST_INDEX =
                TAGE_INDEX_WIDTH'(TAGE_ENTRIES - 1);
            reg tage_init_done;
            reg [TAGE_INDEX_WIDTH-1:0] tage_init_idx;

            wire [TAGE_INDEX_WIDTH-1:0] pc_tage_idx =
                predictor_pc[TAGE_INDEX_WIDTH+PC_ALIGN_BITS-1:PC_ALIGN_BITS];
            wire [TAGE_TAG_WIDTH-1:0] pc_tage_tag =
                predictor_pc[TAGE_INDEX_WIDTH+TAGE_TAG_WIDTH+PC_ALIGN_BITS-1:
                     TAGE_INDEX_WIDTH+PC_ALIGN_BITS];
            wire [TAGE_INDEX_WIDTH-1:0] tage_idx [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_TAG_WIDTH-1:0] tage_tag [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_ENTRY_WIDTH-1:0] tage_pred_entry [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_TAG_WIDTH-1:0] tage_pred_tag [0:TAGE_TABLE_COUNT-1];
            wire [1:0] tage_pred_ctr [0:TAGE_TABLE_COUNT-1];
            wire [1:0] tage_pred_useful [0:TAGE_TABLE_COUNT-1];
            wire tage_pred_valid [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_TABLE_COUNT-1:0] pred_hit_vec;
            wire [TAGE_TABLE_COUNT-1:0] pred_ctr_taken_vec;
            wire [TAGE_TABLE_COUNT-1:0] pred_ctr_weak_vec;
            wire [TAGE_TABLE_COUNT-1:0] pred_useful_zero_vec;
            wire [TAGE_INDEX_WIDTH-1:0]
                tage_pred_idx_fold [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_TAG_WIDTH-1:0]
                tage_pred_tag_fold [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_INDEX_WIDTH-1:0]
                tage_upd_idx_fold [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_TAG_WIDTH-1:0]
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
                end else if ((TABLE_HIST_LEN >= GHR_WIDTH) &&
                             (GHR_WIDTH == TAGE_INDEX_WIDTH)) begin : gen_direct_tage_index_fold
                    assign tage_pred_idx_fold[pred_t] = predictor_ghr;
                    assign tage_upd_idx_fold[pred_t] = update_ghr_i;
                end else if ((TABLE_HIST_LEN >= GHR_WIDTH) &&
                             (GHR_WIDTH < TAGE_INDEX_WIDTH)) begin : gen_extend_tage_index_fold
                    assign tage_pred_idx_fold[pred_t] =
                        {{(TAGE_INDEX_WIDTH-GHR_WIDTH){1'b0}}, predictor_ghr};
                    assign tage_upd_idx_fold[pred_t] =
                        {{(TAGE_INDEX_WIDTH-GHR_WIDTH){1'b0}}, update_ghr_i};
                end else begin : gen_xor_tage_index_fold
                    for (genvar fold_bit = 0;
                         fold_bit < TAGE_INDEX_WIDTH;
                         fold_bit = fold_bit + 1) begin : gen_tage_index_fold_bit
                        wire [GHR_WIDTH-1:0] predictor_terms;
                        wire [GHR_WIDTH-1:0] update_terms;

                        for (genvar hist_bit = 0;
                             hist_bit < GHR_WIDTH;
                             hist_bit = hist_bit + 1) begin : gen_tage_index_hist_bit
                            if ((hist_bit < TABLE_HIST_LEN) &&
                                ((hist_bit % TAGE_INDEX_WIDTH) == fold_bit)) begin
                                assign predictor_terms[hist_bit] =
                                    predictor_ghr[hist_bit];
                                assign update_terms[hist_bit] = update_ghr_i[hist_bit];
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

                if (TABLE_HIST_LEN <= 0) begin : gen_zero_tage_tag_fold
                    assign tage_pred_tag_fold[pred_t] =
                        {TAGE_TAG_WIDTH{1'b0}};
                    assign tage_upd_tag_fold[pred_t] =
                        {TAGE_TAG_WIDTH{1'b0}};
                end else if ((TABLE_HIST_LEN >= GHR_WIDTH) &&
                             (GHR_WIDTH == TAGE_TAG_WIDTH)) begin : gen_direct_tage_tag_fold
                    assign tage_pred_tag_fold[pred_t] = predictor_ghr;
                    assign tage_upd_tag_fold[pred_t] = update_ghr_i;
                end else if ((TABLE_HIST_LEN >= GHR_WIDTH) &&
                             (GHR_WIDTH < TAGE_TAG_WIDTH)) begin : gen_extend_tage_tag_fold
                    assign tage_pred_tag_fold[pred_t] =
                        {{(TAGE_TAG_WIDTH-GHR_WIDTH){1'b0}}, predictor_ghr};
                    assign tage_upd_tag_fold[pred_t] =
                        {{(TAGE_TAG_WIDTH-GHR_WIDTH){1'b0}}, update_ghr_i};
                end else begin : gen_xor_tage_tag_fold
                    for (genvar fold_bit = 0;
                         fold_bit < TAGE_TAG_WIDTH;
                         fold_bit = fold_bit + 1) begin : gen_tage_tag_fold_bit
                        wire [GHR_WIDTH-1:0] predictor_terms;
                        wire [GHR_WIDTH-1:0] update_terms;

                        for (genvar hist_bit = 0;
                             hist_bit < GHR_WIDTH;
                             hist_bit = hist_bit + 1) begin : gen_tage_tag_hist_bit
                            if ((hist_bit < TABLE_HIST_LEN) &&
                                ((hist_bit % TAGE_TAG_WIDTH) == fold_bit)) begin
                                assign predictor_terms[hist_bit] =
                                    predictor_ghr[hist_bit];
                                assign update_terms[hist_bit] = update_ghr_i[hist_bit];
                            end else begin
                                assign predictor_terms[hist_bit] = 1'b0;
                                assign update_terms[hist_bit] = 1'b0;
                            end
                        end

                        assign tage_pred_tag_fold[pred_t][fold_bit] =
                            ^predictor_terms;
                        assign tage_upd_tag_fold[pred_t][fold_bit] =
                            ^update_terms;
                    end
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
                assign pred_hit_vec[pred_t] =
                    tage_init_done && tage_pred_valid[pred_t] &&
                    (tage_pred_tag[pred_t] == tage_tag[pred_t]);
                assign pred_ctr_taken_vec[pred_t] =
                    tage_pred_ctr[pred_t][1];
                assign pred_ctr_weak_vec[pred_t] =
                    (tage_pred_ctr[pred_t] == WEAK_NOT_TAKEN) ||
                    (tage_pred_ctr[pred_t] == WEAK_TAKEN);
                assign pred_useful_zero_vec[pred_t] =
                    (tage_pred_useful[pred_t] == 2'b00);
            end

            // SystemVerilog 会将较窄的 TAGE 向量零扩展为四位
            // 因此此处不使用复制次数可能为零的拼接表达式
            wire [3:0] pred_hit_pad = pred_hit_vec;
            wire [3:0] pred_taken_pad = pred_ctr_taken_vec;
            wire [3:0] pred_weak_pad = pred_ctr_weak_vec;
            wire [3:0] pred_useful_zero_pad = pred_useful_zero_vec;
            wire base_direction =
                bht_weak ? btfn_pred_taken : bht_pred_taken;

            // 编号最高的命中 TAGE 表提供方向预测
            // 若该表项的计数器为弱状态且 useful 为零，则改用编号较低的首个命中表
            wire pred_fallback3 = pred_hit_pad[2] ? pred_taken_pad[2] :
                                  pred_hit_pad[1] ? pred_taken_pad[1] :
                                  pred_hit_pad[0] ? pred_taken_pad[0] :
                                                    bht_pred_taken;
            wire pred_fallback2 = pred_hit_pad[1] ? pred_taken_pad[1] :
                                  pred_hit_pad[0] ? pred_taken_pad[0] :
                                                    bht_pred_taken;
            wire pred_fallback1 = pred_hit_pad[0] ? pred_taken_pad[0] :
                                                    bht_pred_taken;
            assign tage_pred_taken = pred_hit_pad[3] ?
                ((pred_weak_pad[3] && pred_useful_zero_pad[3]) ?
                    pred_fallback3 : pred_taken_pad[3]) :
                pred_hit_pad[2] ?
                ((pred_weak_pad[2] && pred_useful_zero_pad[2]) ?
                    pred_fallback2 : pred_taken_pad[2]) :
                pred_hit_pad[1] ?
                ((pred_weak_pad[1] && pred_useful_zero_pad[1]) ?
                    pred_fallback1 : pred_taken_pad[1]) :
                pred_hit_pad[0] ?
                ((pred_weak_pad[0] && pred_useful_zero_pad[0]) ?
                    bht_pred_taken : pred_taken_pad[0]) :
                base_direction;

            wire [TAGE_INDEX_WIDTH-1:0] upd_base =
                update_pc_i[TAGE_INDEX_WIDTH+PC_ALIGN_BITS-1:PC_ALIGN_BITS];
            wire [TAGE_TAG_WIDTH-1:0] upd_tag_base =
                update_pc_i[TAGE_INDEX_WIDTH+TAGE_TAG_WIDTH+PC_ALIGN_BITS-1:
                            TAGE_INDEX_WIDTH+PC_ALIGN_BITS];
            wire [TAGE_INDEX_WIDTH-1:0] upd_idx_in [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_TAG_WIDTH-1:0] upd_tag_in [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_INDEX_WIDTH-1:0] upd_idx [0:TAGE_TABLE_COUNT-1];
            // This is the value sampled at the update-metadata boundary.
            // Keeping it explicit lets each table register its own physical
            // LUTRAM address without inserting a further training cycle.
            wire [TAGE_INDEX_WIDTH-1:0]
                upd_idx_capture [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_TAG_WIDTH-1:0] upd_tag [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_ENTRY_WIDTH-1:0] tage_upd_entry [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_TAG_WIDTH-1:0] tage_upd_tag [0:TAGE_TABLE_COUNT-1];
            wire [1:0] tage_upd_ctr [0:TAGE_TABLE_COUNT-1];
            wire [1:0] tage_upd_useful [0:TAGE_TABLE_COUNT-1];
            wire tage_upd_valid [0:TAGE_TABLE_COUNT-1];
            wire upd_hit [0:TAGE_TABLE_COUNT-1];
            wire [TAGE_TABLE_COUNT-1:0] upd_hit_vec;
            wire [TAGE_TABLE_COUNT-1:0] upd_ctr_taken_vec;
            wire [TAGE_TABLE_COUNT-1:0] alloc_eligible_vec;
            reg tage_update_valid_q;
            reg tage_real_taken_q;
            reg tage_base_pred_q;

            wire tage_update_capture =
                tage_init_done && update_valid_i &&
                (update_kind_i == `BPKIND_BRANCH);
            wire tage_base_pred_in =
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
            if (TAGE_UPDATE_METADATA_SHARED) begin : gen_shared_tage_update_metadata
                reg [TAGE_INDEX_WIDTH-1:0] upd_idx_state_q;
                reg [TAGE_TAG_WIDTH-1:0] upd_tag_state_q;
                for (genvar shared_t = 0;
                     shared_t < TAGE_TABLE_COUNT;
                     shared_t = shared_t + 1) begin : gen_shared_tage_update_read
                    assign upd_idx[shared_t] = upd_idx_state_q;
                    // The shared form historically sampled table 0 once and
                    // presented that same four-state value to every table.
                    // Preserve that exact logical source for each local RAM
                    // address register below.
                    assign upd_idx_capture[shared_t] = upd_idx_in[0];
                    assign upd_tag[shared_t] = upd_tag_state_q;
                end
                always_ff @(posedge clk) begin
                    upd_idx_state_q <= upd_idx_in[0];
                    upd_tag_state_q <= upd_tag_in[0];
                end
            end else begin : gen_per_table_tage_update_metadata
                for (genvar update_t = 0;
                     update_t < TAGE_TABLE_COUNT;
                     update_t = update_t + 1) begin : gen_tage_update_metadata
                    reg [TAGE_INDEX_WIDTH-1:0] upd_idx_state_q;
                    reg [TAGE_TAG_WIDTH-1:0] upd_tag_state_q;
                    assign upd_idx[update_t] = upd_idx_state_q;
                    assign upd_idx_capture[update_t] =
                        upd_idx_in[update_t];
                    assign upd_tag[update_t] = upd_tag_state_q;
                    always_ff @(posedge clk) begin
                        upd_idx_state_q <= upd_idx_in[update_t];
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

            // 两类训练优先级被展开为固定的独热选择
            // 这样每个 RAM 写使能不必经过跨表的逐位优先级串联
            // 选择规则仍优先使用编号最高的命中表或可替换表
            wire [TAGE_TABLE_COUNT-1:0] provider_sel;
            wire [TAGE_TABLE_COUNT-1:0] alloc_sel;
            wire provider_found;
            wire upd_pred;
            wire tage_update;
            wire tage_miss;
            genvar priority_t;
            for (priority_t = 0;
                 priority_t < TAGE_TABLE_COUNT;
                 priority_t = priority_t + 1) begin : gen_tage_update_priority
                if (priority_t == TAGE_TABLE_COUNT-1) begin : gen_highest
                    assign provider_sel[priority_t] = upd_hit_vec[priority_t];
                    assign alloc_sel[priority_t] =
                        tage_miss && alloc_eligible_vec[priority_t];
                end else begin : gen_lower
                    assign provider_sel[priority_t] =
                        upd_hit_vec[priority_t] &&
                        !(|upd_hit_vec[TAGE_TABLE_COUNT-1:priority_t+1]);
                    assign alloc_sel[priority_t] =
                        tage_miss && alloc_eligible_vec[priority_t] &&
                        !(|alloc_eligible_vec[
                            TAGE_TABLE_COUNT-1:priority_t+1]);
                end
            end

            assign provider_found = |provider_sel;
            assign upd_pred = provider_found ?
                (|(provider_sel & upd_ctr_taken_vec)) : tage_base_pred_q;
            assign tage_update =
                tage_init_done && tage_update_valid_q;
            assign tage_miss = tage_update && (upd_pred != tage_real_taken_q);
            wire [TAGE_TABLE_COUNT-1:0] provider_wr_sel;
            wire [TAGE_TABLE_COUNT-1:0] tage_wr;
            wire [TAGE_ENTRY_WIDTH-1:0] tage_wr_entry [0:TAGE_TABLE_COUNT-1];
            reg [TAGE_TABLE_COUNT-1:0] tage_wr_q;
            wire [TAGE_INDEX_WIDTH-1:0]
                tage_wr_idx_q [0:TAGE_TABLE_COUNT-1];
            wire tage_wr_update_index_match_q [0:TAGE_TABLE_COUNT-1];
            // 实际写入时 valid 恒为一，因此直接复用已对齐的写使能
            // 训练寄存器只保存其余写入字段，不改变写入周期或同地址前递
            reg [TAGE_VALID_LSB-1:0]
                tage_wr_payload_q [0:TAGE_TABLE_COUNT-1];
            reg [TAGE_TABLE_COUNT-1:0] tage_wr_alloc_q;
            wire [TAGE_ENTRY_WIDTH-1:0]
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
                reg [TAGE_INDEX_WIDTH-1:0] tage_wr_idx_state_q;
                reg tage_wr_update_index_match_state_q;
                for (genvar shared_t = 0;
                     shared_t < TAGE_TABLE_COUNT;
                     shared_t = shared_t + 1) begin : gen_shared_tage_write_index_view
                    assign tage_wr_idx_q[shared_t] = tage_wr_idx_state_q;
                    assign tage_wr_update_index_match_q[shared_t] =
                        tage_wr_update_index_match_state_q;
                end
                always_ff @(posedge clk) begin
                    tage_wr_idx_state_q <= upd_idx[0];
                    tage_wr_update_index_match_state_q <=
                        (upd_idx[0] == upd_idx_in[0]);
                end
            end else begin : gen_per_table_tage_write_index
                for (genvar index_t = 0;
                     index_t < TAGE_TABLE_COUNT;
                     index_t = index_t + 1) begin : gen_tage_write_index
                    reg [TAGE_INDEX_WIDTH-1:0] tage_wr_idx_state_q;
                    reg tage_wr_update_index_match_state_q;
                    assign tage_wr_idx_q[index_t] = tage_wr_idx_state_q;
                    assign tage_wr_update_index_match_q[index_t] =
                        tage_wr_update_index_match_state_q;
                    always_ff @(posedge clk) begin
                        tage_wr_idx_state_q <= upd_idx[index_t];
                        tage_wr_update_index_match_state_q <=
                            (upd_idx[index_t] == upd_idx_in[index_t]);
                    end
                end
            end

            genvar table_t;
            // 每张 TAGE 表使用可综合为分布式 RAM 的双读端存储
            // 两个读端分别读取当前预测表项和训练前的旧表项
            for (table_t = 0; table_t < TAGE_TABLE_COUNT; table_t = table_t + 1) begin : gen_tage_table
                wire [1:0] provider_wr_useful =
                    (!tage_miss && (upd_pred == tage_real_taken_q)) ?
                    ((tage_upd_useful[table_t] == 2'b11) ?
                        tage_upd_useful[table_t] :
                        tage_upd_useful[table_t] + 2'b01) :
                    tage_upd_useful[table_t];
                wire [1:0] provider_wr_ctr = tage_real_taken_q ?
                    ((tage_upd_ctr[table_t] == STRONG_TAKEN) ?
                        tage_upd_ctr[table_t] :
                        tage_upd_ctr[table_t] + 2'b01) :
                    ((tage_upd_ctr[table_t] == STRONG_NOT_TAKEN) ?
                        tage_upd_ctr[table_t] :
                        tage_upd_ctr[table_t] - 2'b01);
                wire [TAGE_ENTRY_WIDTH-1:0] provider_wr_entry =
                    {1'b1, tage_upd_tag[table_t], provider_wr_useful,
                     provider_wr_ctr};
                wire [TAGE_ENTRY_WIDTH-1:0] alloc_wr_entry =
                    {1'b1, upd_tag[table_t], 2'b00,
                     tage_real_taken_q ? STRONG_TAKEN : STRONG_NOT_TAKEN};

                assign tage_wr_entry[table_t] =
                    alloc_sel[table_t] ? alloc_wr_entry :
                    provider_wr_sel[table_t] ? provider_wr_entry :
                    tage_upd_entry[table_t];
                wire [1:0] tage_wr_nonalloc_useful =
                    provider_wr_sel[table_t] ? provider_wr_useful :
                    tage_upd_useful[table_t];
                wire [1:0] tage_wr_useful_q =
                    tage_wr_alloc_q[table_t] ? 2'b00 :
                    tage_wr_payload_q[table_t][TAGE_USEFUL_LSB +: 2];

                // 本块每拍捕获待写入字段，只有对应 tage_wr_q 为高时才写入 RAM
                // 非阻塞赋值使 RAM 在时钟沿使用上一拍锁存的字段，并与 tage_wr_q 对齐
                // 分配选择单独跨过该边界，避免其恒零 useful 值被映射到同步复位端
                always_ff @(posedge clk) begin
                    tage_wr_payload_q[table_t] <= {
                        tage_wr_entry[table_t][TAGE_VALID_LSB-1:
                                               TAGE_USEFUL_LSB+2],
                        tage_wr_nonalloc_useful,
                        tage_wr_entry[table_t][TAGE_USEFUL_LSB-1:0]
                    };
                    tage_wr_alloc_q[table_t] <= alloc_sel[table_t];
                end
                assign tage_wr_entry_q[table_t] = {
                    tage_wr_q[table_t],
                    tage_wr_payload_q[table_t][TAGE_VALID_LSB-1:
                                               TAGE_USEFUL_LSB+2],
                    tage_wr_useful_q,
                    tage_wr_payload_q[table_t][TAGE_USEFUL_LSB-1:0]
                };

                // 单表配置只保留当前预测和训练所需的两个异步读端
                // 初始化写入和相同地址的前递在 RAM 外部完成，训练控制不进入 RAM 接口
                wire [TAGE_INDEX_WIDTH-1:0] tage_ram_write_idx =
                    tage_init_done ? tage_wr_idx_q[table_t] : tage_init_idx;
                wire tage_ram_write_enable =
                    !tage_init_done || tage_wr_q[table_t];
                wire [TAGE_ENTRY_WIDTH-1:0] tage_ram_write_entry =
                    tage_init_done ? tage_wr_entry_q[table_t] :
                    {TAGE_ENTRY_WIDTH{1'b0}};
                wire [TAGE_INDEX_WIDTH-1:0] tage_ram_pred_addr;
                wire [TAGE_INDEX_WIDTH-1:0] tage_ram_update_addr;
                wire [TAGE_INDEX_WIDTH-1:0] tage_ram_update_addr_d;
                reg [TAGE_INDEX_WIDTH-1:0] tage_ram_update_addr_q;
                wire [TAGE_INDEX_WIDTH-1:0] tage_ram_write_addr;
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
                wire tage_pred_forward =
                    tage_init_done && tage_wr_q[table_t] &&
                    (tage_wr_idx_q[table_t] == tage_idx[table_t]);
                wire tage_update_forward =
                    tage_init_done && tage_wr_q[table_t] &&
                    tage_wr_update_index_match_q[table_t];
                wire [TAGE_ENTRY_WIDTH-1:0] tage_pred_entry_mem;
                wire [TAGE_ENTRY_WIDTH-1:0] tage_update_entry_mem;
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

                assign tage_pred_entry[table_t] = tage_pred_forward ?
                    tage_wr_entry_q[table_t] : tage_pred_entry_mem;
                assign tage_upd_entry[table_t] = tage_update_forward ?
                    tage_wr_entry_q[table_t] : tage_update_entry_mem;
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

    wire base_branch_dir_pred =
        ENABLE_BPU_TAGE ? tage_pred_taken :
        (bht_weak ? btfn_pred_taken : bht_pred_taken);
    wire branch_dir_pred = loop_pred_ready ? loop_pred_taken : base_branch_dir_pred;
    wire ras_nonempty = RAS_ENABLED && |ras_sp;
    wire [RAS_PTR_WIDTH-1:0] ras_top_ptr =
        ras_sp - {{(RAS_PTR_WIDTH-1){1'b0}}, 1'b1};
    wire [RAS_INDEX_WIDTH-1:0] ras_top_index =
        ras_nonempty ? ras_top_ptr[RAS_INDEX_WIDTH-1:0] :
                       {RAS_INDEX_WIDTH{1'b0}};
    wire [`INST_ADDR_WIDTH-1:0] ras_target =
        ras_nonempty ? ras_stack[ras_top_index] : btb_hit_target;
    reg predict_taken;
    reg predict_branch;
    reg predict_jalr;
    reg [`INST_ADDR_WIDTH-1:0] predict_target;
    // 下方生成块分别为压缩指令模式和固定宽度模式提供预测结果
    // 固定宽度模式由 query_pc_q 与 query_ghr_q 驱动 BTB、BHT 和可选 TAGE 的异步读端
    // 这些预测表在当前周期产生 query_pc_q 的预测结果
    wire published_pred_taken;
    wire published_pred_branch;
    wire published_pred_jalr;
    wire [`INST_ADDR_WIDTH-1:0] published_pred_target;
    wire [GHR_WIDTH-1:0] published_pred_ghr;
    wire fetch_meta_live_taken;
    wire fetch_meta_live_branch;
    wire fetch_meta_live_jalr;
    wire [GHR_WIDTH-1:0] fetch_meta_live_ghr;
    // 固定宽度模式在预测错误修正地址或中断入口之后，先跳过该地址本身的预测
    // prediction_suspended 由 IFU 延后一拍的 suspend_after_jump_token_i 和本地等待标记组成
    // 该信号不使用当前周期 BRU 或中断的组合控制
    wire prediction_suspended;

    // 本组合块先按 BTB 类别生成基础预测，再对条件分支采用方向预测结果
    always_comb begin
        predict_taken = 1'b0;
        predict_branch = 1'b0;
        predict_jalr = 1'b0;
        // 只有 predict_taken 为高时才使用目标地址
        // 不在此处选择顺序 PC，避免在 IFU 的 PC 选择器前增加冗余的 PC+4 与 BTB 目标地址选择器
        predict_target = btb_hit_target;

        if (btb_hit) begin
            unique case (btb_hit_kind)
                `BPKIND_BRANCH: begin
                    predict_taken = branch_dir_pred;
                    predict_branch = branch_dir_pred;
                end
                `BPKIND_JAL,
                `BPKIND_CALL: begin
                    predict_taken = 1'b1;
                    predict_target = btb_hit_target;
                end
                `BPKIND_RET: begin
                    predict_taken = 1'b1;
                    predict_jalr = 1'b1;
                    predict_target = ras_target;
                end
                `BPKIND_INDIRECT,
                `BPKIND_ICALL: begin
                    predict_taken = 1'b1;
                    predict_jalr = 1'b1;
                    predict_target = btb_hit_target;
                end
                default: begin
                end
            endcase
        end
    end

    assign branch_taken_o =
        pc_valid_i && !prediction_suspended && published_pred_taken;
    assign branch_addr_o = prediction_suspended ?
        {`INST_ADDR_WIDTH{1'b0}} : published_pred_target;
    assign pred_taken_o =
        pc_valid_i && !prediction_suspended && published_pred_taken;
    assign is_pred_branch_o =
        pc_valid_i && !prediction_suspended && published_pred_branch;
    assign is_pred_jalr_o =
        pc_valid_i && !prediction_suspended && published_pred_jalr;
    // prediction_suspended 为高时，预测错误修正地址或中断入口的 AXI 请求只保存查询 GHR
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
    assign pred_ghr_o = fetch_meta_live_ghr;

    // 每个被 AXI 接受的读地址都保存对应的预测方向、控制流类别、目标地址和 GHR
    // 地址 FIFO 与指令 FIFO 使用相同槽编号传递这些字段，直到该请求的指令响应到达
    // 地址侧写入和响应侧复制均使用非阻塞赋值，响应在同一时钟沿只能读取写入前的槽内容
    // 该顺序避免返回指令与新请求的预测字段错配
    generate
        if (!ENABLE_C) begin : gen_fetch_meta_fifo
            localparam int FETCH_META_FLAGS_WIDTH = 3;
            localparam int FETCH_META_DATA_WIDTH =
                `INST_ADDR_WIDTH + BPU_GHR_BITS;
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
            wire [FETCH_META_FLAGS_WIDTH-1:0] live_fetch_meta_flags = {
                fetch_meta_live_taken,
                fetch_meta_live_branch,
                fetch_meta_live_jalr
            };
            wire [FETCH_META_FLAGS_WIDTH-1:0] stored_live_fetch_meta_flags =
                fetch_meta_flags_code(live_fetch_meta_flags);
            wire [FETCH_META_DATA_WIDTH-1:0] live_fetch_meta_data = {
                prediction_suspended ? {`INST_ADDR_WIDTH{1'b0}} :
                                       pred_target_o,
                fetch_meta_live_ghr
            };
            // 预测方向和控制流类别只有三个比特，使用四个显式双槽寄存器保存
            // 这样 query_ghr_q 到 TAGE 的查询路径不会进入目标地址和 GHR 的宽数据存储端口
            // 目标地址和 GHR 仍使用双槽数组支持异步读取
            reg [FETCH_META_FLAGS_WIDTH-1:0] fetch_addr_meta_flags0_q;
            reg [FETCH_META_FLAGS_WIDTH-1:0] fetch_addr_meta_flags1_q;
            reg [FETCH_META_FLAGS_WIDTH-1:0] fetch_inst_meta_flags0_q;
            reg [FETCH_META_FLAGS_WIDTH-1:0] fetch_inst_meta_flags1_q;
            reg [FETCH_META_DATA_WIDTH-1:0] fetch_addr_meta_data [0:1];
            reg [FETCH_META_DATA_WIDTH-1:0] fetch_inst_meta_data [0:1];

            // 这些拼接 wire 保留原有的层次化观察名，供定向回归检查预测方向、类别、目标地址和 GHR
            // 这些 wire 不驱动综合逻辑，实际运行数据使用上方分离的存储结构
            wire [FETCH_META_WIDTH-1:0] fetch_addr_meta [0:1];
            wire [FETCH_META_WIDTH-1:0] fetch_inst_meta [0:1];
            assign fetch_addr_meta[0] = {
                fetch_meta_flags_code(fetch_addr_meta_flags0_q),
                fetch_addr_meta_data[0]};
            assign fetch_addr_meta[1] = {
                fetch_meta_flags_code(fetch_addr_meta_flags1_q),
                fetch_addr_meta_data[1]};
            assign fetch_inst_meta[0] = {
                fetch_meta_flags_code(fetch_inst_meta_flags0_q),
                fetch_inst_meta_data[0]};
            assign fetch_inst_meta[1] = {
                fetch_meta_flags_code(fetch_inst_meta_flags1_q),
                fetch_inst_meta_data[1]};

            // 存储数组以未知读指针访问时应返回 X
            // 当两个槽内容相同时，三元选择会错误返回已知值，因此此处使用 case 保留 X 传播
            reg [FETCH_META_FLAGS_WIDTH-1:0] selected_fetch_addr_stored_flags;
            reg [FETCH_META_FLAGS_WIDTH-1:0] selected_fetch_inst_stored_flags;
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

            wire [FETCH_META_FLAGS_WIDTH-1:0] selected_fetch_addr_flags =
                fetch_meta_flags_code(selected_fetch_addr_stored_flags);
            wire [FETCH_META_FLAGS_WIDTH-1:0] selected_fetch_inst_flags =
                fetch_meta_flags_code(selected_fetch_inst_stored_flags);

            wire [FETCH_META_DATA_WIDTH-1:0] selected_fetch_meta_data =
                fetch_meta_inst_empty_i ?
                    fetch_addr_meta_data[fetch_meta_addr_rd_ptr_i] :
                    fetch_inst_meta_data[fetch_meta_inst_rd_ptr_i];
            wire [FETCH_META_FLAGS_WIDTH-1:0] selected_fetch_meta_flags =
                fetch_meta_inst_empty_i ?
                    selected_fetch_addr_flags : selected_fetch_inst_flags;
            wire [FETCH_META_WIDTH-1:0] selected_fetch_meta = {
                selected_fetch_meta_flags, selected_fetch_meta_data};

            always_ff @(posedge clk) begin
                if (fetch_meta_addr_push_i) begin
                    fetch_addr_meta_data[fetch_meta_addr_push_ptr_i] <=
                        live_fetch_meta_data;
                    // 存储数组以未知写指针写入时不应修改任何槽
                    // 不能使用 if (ptr)，因为它会将 X 或 Z 视为假并错误写入 slot0
                    case (fetch_meta_addr_push_ptr_i)
                        1'b0: fetch_addr_meta_flags0_q <=
                            stored_live_fetch_meta_flags;
                        1'b1: fetch_addr_meta_flags1_q <=
                            stored_live_fetch_meta_flags;
                        default: begin
                        end
                    endcase
                end

                if (fetch_meta_inst_push_i) begin
                    fetch_inst_meta_data[fetch_meta_inst_wr_ptr_i] <=
                        fetch_addr_meta_data[fetch_meta_addr_rd_ptr_i];
                    case (fetch_meta_inst_wr_ptr_i)
                        1'b0: fetch_inst_meta_flags0_q <=
                            selected_fetch_addr_stored_flags;
                        1'b1: fetch_inst_meta_flags1_q <=
                            selected_fetch_addr_stored_flags;
                        default: begin
                        end
                    endcase
                end
            end

            assign {
                fetch_pred_taken_o,
                fetch_is_pred_branch_o,
                fetch_is_pred_jalr_o,
                fetch_pred_target_o,
                fetch_pred_ghr_o
            } = selected_fetch_meta;
        end else begin : gen_no_fetch_meta_fifo
            assign fetch_pred_taken_o = 1'b0;
            assign fetch_is_pred_branch_o = 1'b0;
            assign fetch_is_pred_jalr_o = 1'b0;
            assign fetch_pred_target_o = {`INST_ADDR_WIDTH{1'b0}};
            assign fetch_pred_ghr_o = {BPU_GHR_BITS{1'b0}};
        end
    endgenerate

    wire [BTB_INDEX_WIDTH-1:0] update_btb_idx =
        update_pc_i[BTB_INDEX_WIDTH+PC_ALIGN_BITS-1:PC_ALIGN_BITS] ^
        (BTB_INDEX_FOLD_ACTIVE ?
            BTB_INDEX_WIDTH'({5'b0, update_pc_i[9], update_pc_i[10]}) :
            {BTB_INDEX_WIDTH{1'b0}});
    wire [BTB_TAG_WIDTH-1:0] update_btb_tag =
        update_pc_i[`INST_ADDR_WIDTH-1:BTB_INDEX_WIDTH+PC_ALIGN_BITS];
    wire [BTB_ENTRY_WIDTH-1:0] update_btb_entry =
        {(update_kind_i != `BPKIND_INVALID),
         update_backward_i, update_btb_tag, update_kind_i, update_target_i};
    wire update_is_branch = update_valid_i && (update_kind_i == `BPKIND_BRANCH);
    wire update_backward = update_backward_i;
    wire [1:0] bht_update_ctr = real_taken_i ?
        ((bht_update_ctr_raw == STRONG_TAKEN) ?
            bht_update_ctr_raw : bht_update_ctr_raw + 2'b01) :
        ((bht_update_ctr_raw == STRONG_NOT_TAKEN) ?
            bht_update_ctr_raw : bht_update_ctr_raw - 2'b01);

    // 初始化写优先于训练写，与原单端口数组在同一时钟沿的写入优先级保持一致
    wire bht_write_enable = !bht_init_done || update_is_branch;
    wire [BHT_INDEX_WIDTH-1:0] bht_write_idx =
        bht_init_done ? update_bht_idx : bht_init_idx;
    wire [1:0] bht_write_entry =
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

    wire btb_update_write = update_valid_i &&
        ((update_kind_i != `BPKIND_BRANCH) || real_taken_i);
    wire btb_write_enable = !btb_init_done || btb_update_write;
    wire [BTB_INDEX_WIDTH-1:0] btb_write_idx =
        btb_init_done ? update_btb_idx : btb_init_idx;
    wire [BTB_ENTRY_WIDTH-1:0] btb_write_entry =
        btb_init_done ? update_btb_entry : {BTB_ENTRY_WIDTH{1'b0}};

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

    wire [LOOP_INDEX_WIDTH-1:0] loop_update_index =
        update_pc_i[PC_ALIGN_BITS+:LOOP_INDEX_WIDTH];
    wire [LOOP_TAG_WIDTH-1:0] loop_update_tag =
        update_pc_i[LOOP_TAG_LSB+:LOOP_TAG_WIDTH];
    wire loop_update_hit =
        ENABLE_LOOP_PRED &&
        loop_valid[loop_update_index] &&
        (loop_tag[loop_update_index] == loop_update_tag);
    wire loop_iter_sat = &loop_iter[loop_update_index];
    wire [LOOP_COUNT_WIDTH-1:0] loop_observed_trip =
        loop_iter_sat ? {LOOP_COUNT_WIDTH{1'b1}} :
                        (loop_iter[loop_update_index] +
                         {{(LOOP_COUNT_WIDTH-1){1'b0}}, 1'b1});

    integer loop_i;
    // 循环预测训练状态机只更新已恢复的后向分支，饱和计数避免迭代次数回绕
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (loop_i = 0; loop_i < LOOP_ENTRIES; loop_i = loop_i + 1) begin
                loop_valid[loop_i] <= 1'b0;
                loop_tag[loop_i] <= {LOOP_TAG_WIDTH{1'b0}};
                loop_trip[loop_i] <= {LOOP_COUNT_WIDTH{1'b0}};
                loop_iter[loop_i] <= {LOOP_COUNT_WIDTH{1'b0}};
                loop_conf[loop_i] <= 2'b00;
            end
        end else begin
            if (ENABLE_LOOP_PRED && update_is_branch && update_backward) begin
                if (!loop_update_hit) begin
                    loop_valid[loop_update_index] <= 1'b1;
                    loop_tag[loop_update_index] <= loop_update_tag;
                    loop_trip[loop_update_index] <= {LOOP_COUNT_WIDTH{1'b0}};
                    loop_iter[loop_update_index] <=
                        real_taken_i ? {{(LOOP_COUNT_WIDTH-1){1'b0}}, 1'b1} :
                                       {LOOP_COUNT_WIDTH{1'b0}};
                    loop_conf[loop_update_index] <= 2'b00;
                end else if (real_taken_i) begin
                    if (!loop_iter_sat) begin
                        loop_iter[loop_update_index] <=
                            loop_iter[loop_update_index] +
                            {{(LOOP_COUNT_WIDTH-1){1'b0}}, 1'b1};
                    end
                end else begin
                    if ((loop_trip[loop_update_index] == loop_observed_trip) &&
                        (loop_trip[loop_update_index] != {LOOP_COUNT_WIDTH{1'b0}})) begin
                        if (loop_conf[loop_update_index] != 2'b11) begin
                            loop_conf[loop_update_index] <= loop_conf[loop_update_index] + 2'b01;
                        end
                    end else begin
                        loop_trip[loop_update_index] <= loop_observed_trip;
                        loop_conf[loop_update_index] <= 2'b00;
                    end
                    loop_iter[loop_update_index] <= {LOOP_COUNT_WIDTH{1'b0}};
                end
            end
        end
    end

    // 压缩指令模式按提交顺序更新 GHR，固定宽度模式保存每次查询对应的地址和 GHR
    // 两套状态由静态参数隔离，未选择的一套不会生成硬件
    generate
        if (ENABLE_C) begin : gen_c_predictor_state
            reg [GHR_WIDTH-1:0] c_ghr_q;
            wire [GHR_WIDTH-1:0] c_ghr_after_update;
            wire c_update_is_control =
                update_valid_i && (update_kind_i != `BPKIND_INVALID);

            if (GHR_WIDTH == 1) begin : gen_single_bit_c_ghr_update
                assign c_ghr_after_update = real_taken_i;
            end else begin : gen_multi_bit_c_ghr_update
                assign c_ghr_after_update =
                    {c_ghr_q[GHR_WIDTH-2:0], real_taken_i};
            end

            // 训练在当前时钟沿发生时，查询逻辑直接使用更新后的 GHR
            assign predictor_ghr =
                (update_valid_i && (update_kind_i != `BPKIND_INVALID)) ?
                c_ghr_after_update : c_ghr_q;
            assign predictor_pc = pc_i;
            assign published_pred_taken = predict_taken;
            assign published_pred_branch = predict_branch;
            assign published_pred_jalr = predict_jalr;
            assign published_pred_target = predict_target;
            assign published_pred_ghr = predictor_ghr;
            assign fetch_meta_live_ghr = predictor_ghr;
            assign prediction_suspended = 1'b0;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    c_ghr_q <= {GHR_WIDTH{1'b0}};
                end else if (c_update_is_control) begin
                    c_ghr_q <= c_ghr_after_update;
                end
            end
        end else begin : gen_no_c_predictor_state
            // 固定宽度模式在这两个寄存器中保存下一次查询的地址和 GHR
            // 下一周期，唯一的 BTB、BHT 和 TAGE 异步读端由这组寄存器驱动
            reg [`INST_ADDR_WIDTH-1:0] query_pc_q;
            reg [GHR_WIDTH-1:0]        query_ghr_q;
            // previous_query_ghr_q 保存 query_ghr_q 的上一拍值
            // IFU 完成跳转地址修正或切换中断入口后，恢复标记在下一拍才到达 BPU
            // 因此恢复标记首次有效时，该寄存器保存地址修正前的查询 GHR
            // 该值只恢复查询状态，不表示触发地址修正指令的精确提交 GHR
            reg [GHR_WIDTH-1:0]        previous_query_ghr_q;
            // IFU 的恢复标记只持续一拍，AXI 读地址通道 stall 时无法覆盖完整恢复过程
            // 预测错误修正地址或中断入口尚未完成 AXI 地址握手时，该寄存器延长预测关闭状态
            // 该寄存器不使用当前 BRU 的组合控制
            reg                        suspend_after_jump_hold_q;
            wire [GHR_WIDTH-1:0]       query_ghr_after_predict;
            wire                        normal_query_pred_taken;
            wire [`INST_ADDR_WIDTH-1:0] normal_query_pc_next;
            wire [`INST_ADDR_WIDTH-1:0] suspend_after_jump_query_pc;
            wire [GHR_WIDTH-1:0]       suspend_after_jump_query_ghr;
            wire                        suspend_after_jump_active;
            wire                        normal_query_advance;

            // 只有已识别为条件分支的预测结果会推进查询 GHR
            // 条件分支方向预测错误时，下方专用恢复分支写入执行级计算出的 GHR
            if (GHR_WIDTH == 1) begin : gen_single_bit_query_ghr
                assign query_ghr_after_predict = branch_dir_pred;
            end else begin : gen_multi_bit_query_ghr
                assign query_ghr_after_predict =
                    {query_ghr_q[GHR_WIDTH-2:0], branch_dir_pred};
            end

            assign predictor_pc = query_pc_q;
            assign predictor_ghr = query_ghr_q;
            assign published_pred_taken = predict_taken;
            assign published_pred_branch = predict_branch;
            assign published_pred_jalr = predict_jalr;
            assign published_pred_target = predict_target;
            assign published_pred_ghr = query_ghr_q;

            // 正常查询时，预测跳转采用最终预测目标地址，顺序执行采用当前 query_pc_q 加 4
            // 此选择器不使用 pc_valid_i，因为 BRU 跳转地址修正会将 pc_valid_i 清零
            // 若使用 pc_valid_i，BRU 控制会进入 query_pc_q 的更新路径
            // 本预测结果只更新 query_pc_q，不驱动 IFU 架构 PC、AXI 清理或保存到请求 FIFO 的预测字段
            // published_pred_target 已包含 RAS 为 RET 选择的返回地址，不能改为原始 BTB 目标地址
            assign normal_query_pred_taken = published_pred_taken;
            assign normal_query_pc_next = normal_query_pred_taken ?
                published_pred_target : query_pc_q + `INST_ADDR_WIDTH'd4;

            // pc_i 是 IFU 已寄存的架构取指 PC
            // 预测关闭时，BPU 不查询 pc_i 本身，而将查询地址预置为 pc_i 的顺序下一地址 PC+4
            // 该加法器不接收 BRU 的跳转地址总线
            assign suspend_after_jump_query_pc = pc_i + `INST_ADDR_WIDTH'd4;

            // 预测关闭状态由 IFU 已寄存的一拍恢复标记和本地 stall 状态组成
            // AXI 地址通道没有 stall 时，关闭状态只持续一拍
            // 预测错误修正地址或中断入口尚未完成 AXI 地址握手时，本地状态会延长关闭时间
            // 两个控制均不选择当前 BRU 地址，也不参与 BTB、BHT 或 TAGE 的读地址选择
            assign suspend_after_jump_active = suspend_after_jump_token_i ||
                                                suspend_after_jump_hold_q;
            assign prediction_suspended = suspend_after_jump_active;
            assign normal_query_advance = lookup_advance_i &&
                                          !suspend_after_jump_active;

            // 预测关闭时，预测错误修正地址或中断入口的首个请求携带地址修正前保存的 GHR
            // 若 AXI stall 延长关闭状态，首个关闭周期已恢复 GHR，后续周期直接继续使用该值
            // 其他预测字段在模块输出端置零
            assign fetch_meta_live_ghr = prediction_suspended ?
                suspend_after_jump_query_ghr : query_ghr_q;
            assign suspend_after_jump_query_ghr = suspend_after_jump_token_i ?
                previous_query_ghr_q : query_ghr_q;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    query_pc_q <= `PC_RESET_ADDR;
                    query_ghr_q <= {GHR_WIDTH{1'b0}};
                    previous_query_ghr_q <= {GHR_WIDTH{1'b0}};
                    suspend_after_jump_hold_q <= 1'b0;
                end else begin
                    // 本块无条件保存本拍更新前的查询 GHR
                    // 该寄存器的数据和写使能不依赖当前 BRU 或中断控制，为下一拍恢复标记提供时序边界
                    previous_query_ghr_q <= query_ghr_q;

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

                    if (cond_recovery_select_i) begin
                        // 发射级寄存器随条件分支保存实际下一条地址和 GHR
                        // 本拍同时更新查询地址和 GHR，不经过 BRU 的跳转地址总线
                        query_pc_q <= cond_recovery_pc_i;
                        query_ghr_q <= cond_recovery_ghr_i;
                    end else if (suspend_after_jump_active) begin
                        // IFU 已在上一拍将架构 PC 写为预测错误修正地址或中断入口
                        // 当前周期将查询地址置为该已寄存地址的 PC+4，并关闭预测输出
                        // 本块不会读取或转发当前 BRU 的跳转地址
                        query_pc_q <= suspend_after_jump_query_pc;
                        query_ghr_q <= suspend_after_jump_query_ghr;
                    end else if (normal_query_advance) begin
                        query_pc_q <= normal_query_pc_next;
                        if (btb_hit && (btb_hit_kind == `BPKIND_BRANCH)) begin
                            query_ghr_q <= query_ghr_after_predict;
                        end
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

    // RAS 写入保留独立时序块；BTB 写入由其三个一读一写副本承担
    always_ff @(posedge clk) begin
        if (RAS_ENABLED && update_valid_i &&
            ((update_kind_i == `BPKIND_CALL) ||
             (update_kind_i == `BPKIND_ICALL))) begin
            ras_stack[ras_sp[RAS_INDEX_WIDTH-1:0]] <= update_next_i;
        end
    end
endmodule
