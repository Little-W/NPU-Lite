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

// 轻量分支预测器使用 BHT，并可选择循环预测、相关预测、RAS 和 JALR 目标表
// 固定宽度取指在请求拍保存预测方向、目标地址和类别，响应拍只使用窄标志以缩短取指时间
// 未启用的预测表不参与结果选择，保留较小的基础预测结构
module sbpu #(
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
    parameter int BPU_RAS_DEPTH         = 2
) (
    input wire clk,
    input wire rst_n,

    input wire [`INST_DATA_WIDTH-1:0] inst_i,        // 指令内容
    input wire                        inst_valid_i,  // 指令有效信号
    input wire                        inst_len_2_i,
    input wire [`INST_ADDR_WIDTH-1:0] pc_i,          // PC指针
    // 固定宽度取指在 AXI 地址握手周期采样条件分支方向，并随双项地址 FIFO 和指令 FIFO 传递
    // pc_i 仍表示响应侧 PC，供指令译码、直接目标计算和间接预测使用
    input wire [`INST_ADDR_WIDTH-1:0] request_pc_i,
    input wire [`INST_ADDR_WIDTH-1:0] direct_target_i,
    // 固定宽度取指时，JALR 标签命中在请求周期写入匹配取指地址槽原本恒为零的位 0
    input wire                        jalr_hit_meta_i,
    input wire                        fetch_meta_addr_push_i,
    input wire                        fetch_meta_addr_push_ptr_i,
    input wire                        fetch_meta_addr_rd_ptr_i,
    input wire                        fetch_meta_inst_push_i,
    input wire                        fetch_meta_inst_wr_ptr_i,
    input wire                        fetch_meta_inst_rd_ptr_i,
    input wire                        fetch_meta_inst_empty_i,
    input wire                        any_stall_i,   // 流水线 stall 信号
    input wire                        bp_update_valid_i,
    input wire [`INST_ADDR_WIDTH-1:0] bp_update_pc_i,
    input wire                        bp_update_taken_i,
    input wire                        bp_update_static_taken_i,
    input wire                        bp_update_backward_i,
    input wire                        jalr_update_valid_i,
    input wire [`INST_ADDR_WIDTH-1:0] jalr_update_pc_i,
    input wire [`INST_ADDR_WIDTH-1:0] jalr_update_target_i,

    output wire branch_taken_o,  // 预测是否为分支
    output wire [`INST_ADDR_WIDTH-1:0] branch_addr_o,  // 预测的分支地址
    // 直接输出给 IFetch 的固定宽度预测类别位，压缩模式下这些类别位全部为零
    output wire direct_predict_o,
    output wire jalr_predict_o,
    // 输出预测分支标志，供 EXU 判断当前指令是否需要分支方向处理
    output wire is_pred_branch_o, // 当前指令是经过预测的有条件分支指令
    output wire is_pred_jalr_o,
    output wire [`INST_ADDR_WIDTH-1:0] pred_target_o,
    output wire                        jalr_request_hit_o
    // 预测验证由 EXU 完成，本模块只接收预测更新信息
);
    // 所有表项数先规范为至少两个且为二的幂，索引宽度可由参数稳定推导
    localparam int BHT_REQUESTED_ENTRIES =
        (BPU_BHT_ENTRIES < 2) ? 2 : BPU_BHT_ENTRIES;
    localparam int BHT_INDEX_WIDTH = $clog2(BHT_REQUESTED_ENTRIES);
    localparam int BHT_ENTRIES = (1 << BHT_INDEX_WIDTH);
    localparam bit ENABLE_LOOP_PRED = ENABLE_BPU_LOOP_PRED;
    localparam int LOOP_REQUESTED_ENTRIES =
        (BPU_LOOP_ENTRIES < 2) ? 2 : BPU_LOOP_ENTRIES;
    localparam int LOOP_INDEX_WIDTH =
        (LOOP_REQUESTED_ENTRIES <= 1) ? 1 : $clog2(LOOP_REQUESTED_ENTRIES);
    localparam int LOOP_ENTRIES = (1 << LOOP_INDEX_WIDTH);
    localparam int LOOP_TAG_WIDTH =
        (BPU_LOOP_TAG_WIDTH < 1) ? 1 : BPU_LOOP_TAG_WIDTH;
    localparam int LOOP_COUNT_WIDTH =
        (BPU_LOOP_COUNT_WIDTH < 1) ? 1 : BPU_LOOP_COUNT_WIDTH;
    localparam bit ENABLE_CORR_PRED = ENABLE_BPU_CORR_PRED;
    localparam int CORR_HISTORY_REQUESTED_ENTRIES =
        (BPU_CORR_HISTORY_ENTRIES < 2) ? 2 : BPU_CORR_HISTORY_ENTRIES;
    localparam int CORR_HISTORY_INDEX_WIDTH =
        $clog2(CORR_HISTORY_REQUESTED_ENTRIES);
    localparam int CORR_HISTORY_ENTRIES = (1 << CORR_HISTORY_INDEX_WIDTH);
    localparam int CORR_PHT_REQUESTED_ENTRIES =
        (BPU_CORR_PHT_ENTRIES < 2) ? 2 : BPU_CORR_PHT_ENTRIES;
    localparam int CORR_PHT_INDEX_WIDTH = $clog2(CORR_PHT_REQUESTED_ENTRIES);
    localparam int CORR_PHT_ENTRIES = (1 << CORR_PHT_INDEX_WIDTH);
    localparam int CORR_HISTORY_REQUESTED_BITS =
        (BPU_CORR_HISTORY_BITS < 1) ? 1 : BPU_CORR_HISTORY_BITS;
    localparam int CORR_HISTORY_BITS =
        (CORR_HISTORY_REQUESTED_BITS > CORR_PHT_INDEX_WIDTH) ?
        CORR_PHT_INDEX_WIDTH : CORR_HISTORY_REQUESTED_BITS;
    localparam int JALR_REQUESTED_ENTRIES =
        (BPU_JALR_ENTRIES < 2) ? 2 : BPU_JALR_ENTRIES;
    localparam int JALR_INDEX_WIDTH = $clog2(JALR_REQUESTED_ENTRIES);
    localparam int JALR_ENTRIES = (1 << JALR_INDEX_WIDTH);
    localparam int JALR_TAG_WIDTH = `INST_ADDR_WIDTH - 2 - JALR_INDEX_WIDTH;
    localparam int JALR_TARGET_WIDTH = `INST_ADDR_WIDTH;
    localparam int JALR_TAG_VALID_WIDTH = 1 + JALR_TAG_WIDTH;
    localparam int JALR_VALID_BIT = JALR_TAG_WIDTH;
    localparam int RAS_DEPTH = (BPU_RAS_DEPTH < 1) ? 1 : BPU_RAS_DEPTH;
    localparam int RAS_INDEX_WIDTH = (RAS_DEPTH <= 1) ? 1 : $clog2(RAS_DEPTH);
    localparam int RAS_PTR_WIDTH = RAS_INDEX_WIDTH + 1;
    // RAS 深度先在整数域完成规范化，再显式截取为硬件比较器所需位宽
    // 这样可避免不同流水线配置下的隐式位宽扩展告警
    localparam int RAS_DEPTH_MINUS_ONE = RAS_DEPTH - 1;
    localparam [RAS_PTR_WIDTH-1:0] RAS_DEPTH_VALUE =
        RAS_DEPTH[RAS_PTR_WIDTH-1:0];
    localparam [RAS_INDEX_WIDTH-1:0] RAS_LAST_INDEX =
        RAS_DEPTH_MINUS_ONE[RAS_INDEX_WIDTH-1:0];

    // 小表采用分布式 RAM，读取无需增加取指级寄存器，适合低容量预测状态
    logic [1:0] bht_ctr [0:BHT_ENTRIES-1];
    logic loop_valid [0:LOOP_ENTRIES-1];
    logic [LOOP_TAG_WIDTH-1:0] loop_tag [0:LOOP_ENTRIES-1];
    logic [LOOP_COUNT_WIDTH-1:0] loop_trip [0:LOOP_ENTRIES-1];
    logic [LOOP_COUNT_WIDTH-1:0] loop_iter [0:LOOP_ENTRIES-1];
    logic [1:0] loop_conf [0:LOOP_ENTRIES-1];
    // 预计算末次迭代标志（loop_iter == loop_trip - 1），消除预测/更新路径上的减法器
    logic       loop_last_iter [0:LOOP_ENTRIES-1];
    logic [CORR_HISTORY_BITS-1:0] corr_hist [0:CORR_HISTORY_ENTRIES-1];
    logic [1:0] corr_ctr [0:CORR_PHT_ENTRIES-1];
    logic [1:0] corr_sel [0:CORR_HISTORY_ENTRIES-1];
    // 固定宽度预测在请求周期读取标签和有效位，在响应周期读取目标字段
    // 将标签和目标分开存储可以让每个存储器只使用一个读地址，否则 Vivado 可能复制整个合并 LUTRAM 以支持两个异步读地址
    logic [JALR_TAG_VALID_WIDTH-1:0] jalr_tag_valid [0:JALR_ENTRIES-1];
    logic [JALR_TARGET_WIDTH-1:0] jalr_target [0:JALR_ENTRIES-1];

    // 固定宽度模式在请求拍查方向，压缩模式使用当前响应 PC 完成译码后查询
    logic [`INST_ADDR_WIDTH-1:0] cond_lookup_pc;
    assign cond_lookup_pc =
        ENABLE_C ? pc_i : request_pc_i;
    logic [BHT_INDEX_WIDTH-1:0] pred_index;
    assign pred_index =
        cond_lookup_pc[2+:BHT_INDEX_WIDTH] ^
        cond_lookup_pc[6+:BHT_INDEX_WIDTH];
    logic [BHT_INDEX_WIDTH-1:0] update_index;
    assign update_index =
        bp_update_pc_i[2+:BHT_INDEX_WIDTH] ^ bp_update_pc_i[6+:BHT_INDEX_WIDTH];
    logic [LOOP_INDEX_WIDTH-1:0] loop_pred_index;
    assign loop_pred_index =
        cond_lookup_pc[2+:LOOP_INDEX_WIDTH];
    logic [LOOP_INDEX_WIDTH-1:0] loop_update_index;
    assign loop_update_index = bp_update_pc_i[2+:LOOP_INDEX_WIDTH];
    logic [LOOP_TAG_WIDTH-1:0] loop_pred_tag;
    assign loop_pred_tag =
        cond_lookup_pc[6+:LOOP_TAG_WIDTH];
    logic [LOOP_TAG_WIDTH-1:0] loop_update_tag;
    assign loop_update_tag = bp_update_pc_i[6+:LOOP_TAG_WIDTH];
    logic [CORR_HISTORY_INDEX_WIDTH-1:0] corr_pred_hist_index;
    assign corr_pred_hist_index =
        cond_lookup_pc[2+:CORR_HISTORY_INDEX_WIDTH] ^
        cond_lookup_pc[11+:CORR_HISTORY_INDEX_WIDTH];
    logic [CORR_HISTORY_INDEX_WIDTH-1:0] corr_update_hist_index;
    assign corr_update_hist_index =
        bp_update_pc_i[2+:CORR_HISTORY_INDEX_WIDTH] ^
        bp_update_pc_i[11+:CORR_HISTORY_INDEX_WIDTH];
    logic [CORR_PHT_INDEX_WIDTH-1:0] corr_pred_pc_index;
    assign corr_pred_pc_index =
        cond_lookup_pc[2+:CORR_PHT_INDEX_WIDTH] ^
        cond_lookup_pc[11+:CORR_PHT_INDEX_WIDTH];
    logic [CORR_PHT_INDEX_WIDTH-1:0] corr_update_pc_index;
    assign corr_update_pc_index =
        bp_update_pc_i[2+:CORR_PHT_INDEX_WIDTH] ^
        bp_update_pc_i[11+:CORR_PHT_INDEX_WIDTH];
    logic [CORR_PHT_INDEX_WIDTH-1:0] corr_pred_hist_fold;
    logic [CORR_PHT_INDEX_WIDTH-1:0] corr_update_hist_fold;
    // 相关预测历史宽度不足表索引时在高位补零，保证任意合法参数都能生成固定宽度索引
    generate
        if (CORR_HISTORY_BITS == CORR_PHT_INDEX_WIDTH) begin : gen_corr_hist_full_width
            assign corr_pred_hist_fold = corr_hist[corr_pred_hist_index];
            assign corr_update_hist_fold = corr_hist[corr_update_hist_index];
        end else begin : gen_corr_hist_zero_extend
            assign corr_pred_hist_fold =
                {{(CORR_PHT_INDEX_WIDTH-CORR_HISTORY_BITS){1'b0}},
                 corr_hist[corr_pred_hist_index]};
            assign corr_update_hist_fold =
                {{(CORR_PHT_INDEX_WIDTH-CORR_HISTORY_BITS){1'b0}},
                 corr_hist[corr_update_hist_index]};
        end
    endgenerate
    logic [CORR_PHT_INDEX_WIDTH-1:0] corr_pred_index;
    assign corr_pred_index =
        corr_pred_pc_index ^ corr_pred_hist_fold;
    logic [CORR_PHT_INDEX_WIDTH-1:0] corr_update_index;
    assign corr_update_index =
        corr_update_pc_index ^ corr_update_hist_fold;
    logic [JALR_INDEX_WIDTH-1:0] jalr_pred_index;
    assign jalr_pred_index = pc_i[2+:JALR_INDEX_WIDTH];
    logic [JALR_INDEX_WIDTH-1:0] jalr_update_index;
    assign jalr_update_index =
        jalr_update_pc_i[2+:JALR_INDEX_WIDTH];
    logic [JALR_TAG_WIDTH-1:0] jalr_pred_tag;
    assign jalr_pred_tag =
        pc_i[2+JALR_INDEX_WIDTH+:JALR_TAG_WIDTH];
    logic [JALR_TAG_WIDTH-1:0] jalr_update_tag;
    assign jalr_update_tag =
        jalr_update_pc_i[2+JALR_INDEX_WIDTH+:JALR_TAG_WIDTH];
    logic [JALR_TAG_VALID_WIDTH-1:0] jalr_pred_entry;
    assign jalr_pred_entry =
        jalr_tag_valid[jalr_pred_index];
    logic jalr_pred_valid;
    assign jalr_pred_valid = jalr_pred_entry[JALR_VALID_BIT];
    logic [JALR_TAG_WIDTH-1:0] jalr_table_pred_tag;
    assign jalr_table_pred_tag =
        jalr_pred_entry[JALR_TAG_WIDTH-1:0];
    logic [JALR_TARGET_WIDTH-1:0] jalr_table_pred_target;
    assign jalr_table_pred_target =
        jalr_target[jalr_pred_index];

    // JALR 目标表在请求拍完成标签命中，命中位随后随取指地址和指令信息传递
    logic [JALR_INDEX_WIDTH-1:0] jalr_request_index;
    assign jalr_request_index =
        request_pc_i[2+:JALR_INDEX_WIDTH];
    logic [JALR_TAG_WIDTH-1:0] jalr_request_tag;
    assign jalr_request_tag =
        request_pc_i[2+JALR_INDEX_WIDTH+:JALR_TAG_WIDTH];
    logic [JALR_TAG_VALID_WIDTH-1:0] jalr_request_entry;
    assign jalr_request_entry =
        jalr_tag_valid[jalr_request_index];
    logic jalr_request_btb_hit;
    assign jalr_request_btb_hit =
        jalr_request_entry[JALR_VALID_BIT] &&
        (jalr_request_entry[JALR_TAG_WIDTH-1:0] == jalr_request_tag);
    assign jalr_request_hit_o = ENABLE_C ? 1'b0 : jalr_request_btb_hit;

    // 初始状态取弱预测跳转；循环、相关和 JALR 表均以无效状态开始
    integer bht_i;
    initial begin
        for (bht_i = 0; bht_i < BHT_ENTRIES; bht_i = bht_i + 1) begin
            bht_ctr[bht_i] = 2'b10;
        end
        for (bht_i = 0; bht_i < LOOP_ENTRIES; bht_i = bht_i + 1) begin
            loop_valid[bht_i] = 1'b0;
            loop_tag[bht_i] = {LOOP_TAG_WIDTH{1'b0}};
            loop_trip[bht_i] = {LOOP_COUNT_WIDTH{1'b0}};
            loop_iter[bht_i] = {LOOP_COUNT_WIDTH{1'b0}};
            loop_conf[bht_i] = 2'b00;
            loop_last_iter[bht_i] = 1'b0;
        end
        for (bht_i = 0; bht_i < CORR_HISTORY_ENTRIES; bht_i = bht_i + 1) begin
            corr_hist[bht_i] = {CORR_HISTORY_BITS{1'b0}};
            corr_sel[bht_i] = 2'b01;
        end
        for (bht_i = 0; bht_i < CORR_PHT_ENTRIES; bht_i = bht_i + 1) begin
            corr_ctr[bht_i] = 2'b10;
        end
        for (bht_i = 0; bht_i < JALR_ENTRIES; bht_i = bht_i + 1) begin
            jalr_tag_valid[bht_i] = {JALR_TAG_VALID_WIDTH{1'b0}};
            jalr_target[bht_i] = {JALR_TARGET_WIDTH{1'b0}};
        end
    end

    logic [6:0] opcode;
    assign opcode = inst_i[6:0];

    logic opcode_1100011;
    assign opcode_1100011 = (opcode == 7'b1100011);
    logic opcode_1101111;
    assign opcode_1101111 = (opcode == 7'b1101111);
    logic opcode_1100111;
    assign opcode_1100111 = (opcode == 7'b1100111);

    logic [4:0] rd;
    assign rd = inst_i[11:7];
    logic [4:0] rs1;
    assign rs1 = inst_i[19:15];
    // 基础 RV 控制流分类只查看 opcode 与寄存器字段，供 RAS 和目标表并行使用
    logic rv_inst_type_branch;
    assign rv_inst_type_branch = opcode_1100011;
    logic rv_inst_jal;
    assign rv_inst_jal = opcode_1101111;
    logic rv_inst_jalr;
    assign rv_inst_jalr = opcode_1100111;
    logic rv_inst_jal_call;
    assign rv_inst_jal_call =
        rv_inst_jal && ((rd == 5'd1) || (rd == 5'd5));
    // RAS 提示由 rd 和 rs1 定义，而不是由 JALR 立即数定义
    // 例如 JALR x0, imm(x1/x5) 对任意立即数都执行 RAS 弹出
    // 直接并行译码该提示和操作码类别，既覆盖完整提示含义，又使 12 位较晚 IMEM 立即数不进入 RAS 命中到取指 PC 的逻辑路径
    logic rv_jalr_return_fields;
    assign rv_jalr_return_fields =
        (rd == 5'd0) &&
        (rs1[4:3] == 2'b00) && (rs1[1:0] == 2'b01);
    logic rv_inst_jalr_ret;
    assign rv_inst_jalr_ret =
        rv_inst_jalr && rv_jalr_return_fields;

    logic use_c_decode;
    // 压缩指令模式才需要从 16 位编码重新识别控制流，固定宽度直接使用 RV opcode
    generate
        if (ENABLE_C) begin : gen_c_decode_enable
            assign use_c_decode = inst_len_2_i;
        end else begin : gen_no_c_decode_enable
            assign use_c_decode = 1'b0;
        end
    endgenerate
    logic [1:0] c_op;
    assign c_op = inst_i[1:0];
    logic [2:0] c_funct3;
    assign c_funct3 = inst_i[15:13];
    logic [4:0] c_rs1;
    assign c_rs1 = inst_i[11:7];
    logic [4:0] c_rs2;
    assign c_rs2 = inst_i[6:2];
    logic c_op_01;
    assign c_op_01 = (c_op == 2'b01);
    logic c_op_10;
    assign c_op_10 = (c_op == 2'b10);
    logic c_branch_beqz;
    assign c_branch_beqz = c_op_01 && (c_funct3 == 3'b110);
    logic c_branch_bnez;
    assign c_branch_bnez = c_op_01 && (c_funct3 == 3'b111);
    logic c_inst_type_branch;
    assign c_inst_type_branch = c_branch_beqz || c_branch_bnez;
    logic c_inst_jal;
    assign c_inst_jal =
        c_op_01 &&
        ((c_funct3 == 3'b101) ||
         ((c_funct3 == 3'b001) && !ENABLE_RV64));
    logic c_inst_jal_call;
    assign c_inst_jal_call =
        c_op_01 && (c_funct3 == 3'b001) && !ENABLE_RV64;
    logic c_inst_jalr;
    assign c_inst_jalr =
        c_op_10 && (c_funct3 == 3'b100) &&
        (c_rs2 == 5'd0) && (c_rs1 != 5'd0);
    logic c_inst_jalr_ret;
    assign c_inst_jalr_ret =
        c_inst_jalr && !inst_i[12] &&
        ((c_rs1 == 5'd1) || (c_rs1 == 5'd5));
    logic [12:0] c_b_imm;
    assign c_b_imm =
        {{4{inst_i[12]}}, inst_i[12], inst_i[6:5], inst_i[2],
         inst_i[11:10], inst_i[4:3], 1'b0};
    logic [20:0] c_j_imm;
    assign c_j_imm =
        {{9{inst_i[12]}}, inst_i[12], inst_i[8], inst_i[10:9],
         inst_i[6], inst_i[7], inst_i[2], inst_i[11], inst_i[5:3], 1'b0};
    logic [`INST_ADDR_WIDTH-1:0] c_inst_j_type_imm;
    assign c_inst_j_type_imm =
        {{(`INST_ADDR_WIDTH-21){c_j_imm[20]}}, c_j_imm};

    logic inst_type_branch;
    logic inst_jal;
    logic inst_jalr;
    logic inst_jal_call;
    logic inst_jalr_ret;

    // RVC 和标准指令的控制流类别统一为五个布尔量，后续 RAS 逻辑无需关心编码长度
    generate
        if (ENABLE_C) begin : gen_c_inst_class
            assign inst_type_branch = use_c_decode ? c_inst_type_branch : rv_inst_type_branch;
            assign inst_jal = use_c_decode ? c_inst_jal : rv_inst_jal;
            assign inst_jalr = use_c_decode ? c_inst_jalr : rv_inst_jalr;
            assign inst_jal_call = use_c_decode ? c_inst_jal_call : rv_inst_jal_call;
            assign inst_jalr_ret = use_c_decode ? c_inst_jalr_ret : rv_inst_jalr_ret;
        end else begin : gen_rv_inst_class
            assign inst_type_branch = rv_inst_type_branch;
            assign inst_jal = rv_inst_jal;
            assign inst_jalr = rv_inst_jalr;
            assign inst_jal_call = rv_inst_jal_call;
            assign inst_jalr_ret = rv_inst_jalr_ret;
        end
    endgenerate
    // 下方选择 RAS 存储默认固定宽度/深度二特化直接输出顶部寄存器，其他配置保留原有指针索引栈
    logic ras_nonempty;
    logic [`INST_ADDR_WIDTH-1:0] ras_pred_target;
    // 这些原始命中不依赖操作码
    // 固定宽度快速路径只在最终有效门处与操作码类别合并，以缩短 IMEM 操作码到 RAS 命中再到 PC 的控制路径
    // RAS 与 JALR 表的原始命中先独立形成，最终再与指令类别组合以缩短查表路径
    logic rv_raw_ras_pred_hit;
    assign rv_raw_ras_pred_hit = rv_jalr_return_fields && ras_nonempty;
    // 宽标签匹配已在请求接收时完成，其一位结果随取指地址传递，而保存的 PC 索引仍在此选择目标存储器
    logic rv_raw_jalr_btb_hit;
    assign rv_raw_jalr_btb_hit = jalr_hit_meta_i;
    logic rv_raw_jalr_pred_hit;
    assign rv_raw_jalr_pred_hit =
        rv_raw_ras_pred_hit || rv_raw_jalr_btb_hit;
    logic ras_pred_hit;
    assign ras_pred_hit = inst_jalr_ret && ras_nonempty;
    logic jalr_btb_hit;
    assign jalr_btb_hit =
        inst_jalr &&
        jalr_pred_valid &&
        (jalr_table_pred_tag == jalr_pred_tag);
    logic jalr_pred_hit;
    assign jalr_pred_hit = ras_pred_hit || jalr_btb_hit;
    logic [`INST_ADDR_WIDTH-1:0] jalr_btb_target;
    assign jalr_btb_target =
        jalr_table_pred_target;
    logic [`INST_ADDR_WIDTH-1:0] jalr_pred_target;
    assign jalr_pred_target =
        ras_pred_hit ? ras_pred_target : jalr_btb_target;
    logic [`INST_ADDR_WIDTH-1:0] rv_raw_jalr_pred_target;
    assign rv_raw_jalr_pred_target =
        rv_raw_ras_pred_hit ? ras_pred_target : jalr_btb_target;

    logic [`INST_ADDR_WIDTH-1:0] rv_inst_b_type_imm;
    assign rv_inst_b_type_imm = {{(`INST_ADDR_WIDTH-12){inst_i[31]}}, inst_i[7], inst_i[30:25], inst_i[11:8], 1'b0};
    logic [`INST_ADDR_WIDTH-1:0] rv_inst_j_type_imm;
    assign rv_inst_j_type_imm = {
        {(`INST_ADDR_WIDTH-20){inst_i[31]}}, inst_i[19:12], inst_i[20], inst_i[30:21], 1'b0
    };
    logic inst_b_type_backward;
    logic [`INST_ADDR_WIDTH-1:0] inst_j_type_imm;

    logic [2:0] branch_funct3;
    assign branch_funct3 = inst_i[14:12];
    logic rv_branch_forward_likely;
    assign rv_branch_forward_likely =
        !rv_inst_b_type_imm[`INST_ADDR_WIDTH-1] &&
        ((branch_funct3 == 3'b001) || (branch_funct3 == 3'b111));
    logic branch_forward_likely;

    // 分支立即数按是否压缩选择，静态方向预测始终使用同一位的符号定义
    generate
        if (ENABLE_C) begin : gen_c_branch_imm_select
            assign inst_b_type_backward =
                use_c_decode ? c_b_imm[12] : rv_inst_b_type_imm[`INST_ADDR_WIDTH-1];
            assign inst_j_type_imm =
                use_c_decode ? c_inst_j_type_imm : rv_inst_j_type_imm;
            assign branch_forward_likely = !use_c_decode && rv_branch_forward_likely;
        end else begin : gen_rv_branch_imm_select
            assign inst_b_type_backward = rv_inst_b_type_imm[`INST_ADDR_WIDTH-1];
            assign inst_j_type_imm = rv_inst_j_type_imm;
            assign branch_forward_likely = rv_branch_forward_likely;
        end
    endgenerate
    // 静态策略优先预测后向分支；特定前向条件分支用启发式修正
    logic static_pred_branch;
    assign static_pred_branch =
        inst_b_type_backward || branch_forward_likely;
    logic [1:0] pred_state;
    assign pred_state = bht_ctr[pred_index];
    logic loop_pred_hit;
    assign loop_pred_hit =
        ENABLE_LOOP_PRED &&
        (!ENABLE_C || inst_type_branch) &&
        loop_valid[loop_pred_index] &&
        (loop_tag[loop_pred_index] == loop_pred_tag);
    logic loop_pred_ready;
    assign loop_pred_ready =
        loop_pred_hit &&
        (|loop_conf[loop_pred_index]) &&
        (loop_trip[loop_pred_index] != {LOOP_COUNT_WIDTH{1'b0}});
    logic loop_pred_last_iter;
    assign loop_pred_last_iter = loop_last_iter[loop_pred_index];
    logic loop_pred_agree;
    assign loop_pred_agree = !loop_pred_last_iter;
    logic corr_pred_select;
    assign corr_pred_select =
        ENABLE_CORR_PRED && corr_sel[corr_pred_hist_index][1];
    logic live_cond_pred_agree;
    assign live_cond_pred_agree =
        loop_pred_ready ? loop_pred_agree :
        (corr_pred_select ? corr_ctr[corr_pred_index][1] : pred_state[1]);
    logic selected_cond_pred_agree;

    // 地址和预测方向信息保持到匹配响应
    // 如果较早指令占用响应 FIFO，就把这些字段复制到对应的指令槽
    // 固定宽度模式因此可以在响应周期直接使用保存的方向结果，不必重新读取预测表
    generate
        if (!ENABLE_C) begin : gen_cond_pred_meta_fifo
            logic cond_pred_addr_meta_0_q;
            logic cond_pred_addr_meta_1_q;
            logic cond_pred_inst_meta_0_q;
            logic cond_pred_inst_meta_1_q;
            logic cond_pred_addr_rd_val;
            logic cond_pred_inst_rd_val;

            always_comb begin
                case (fetch_meta_addr_rd_ptr_i)
                    1'b0:    cond_pred_addr_rd_val = cond_pred_addr_meta_0_q;
                    1'b1:    cond_pred_addr_rd_val = cond_pred_addr_meta_1_q;
                    default: cond_pred_addr_rd_val = 1'bx;
                endcase
                case (fetch_meta_inst_rd_ptr_i)
                    1'b0:    cond_pred_inst_rd_val = cond_pred_inst_meta_0_q;
                    1'b1:    cond_pred_inst_rd_val = cond_pred_inst_meta_1_q;
                    default: cond_pred_inst_rd_val = 1'bx;
                endcase
            end

            always_ff @(posedge clk) begin
                if (fetch_meta_addr_push_i) begin
                    case (fetch_meta_addr_push_ptr_i)
                        1'b0:    cond_pred_addr_meta_0_q <= live_cond_pred_agree;
                        1'b1:    cond_pred_addr_meta_1_q <= live_cond_pred_agree;
                        default: begin end
                    endcase
                end

                if (fetch_meta_inst_push_i) begin
                    case (fetch_meta_inst_wr_ptr_i)
                        1'b0:    cond_pred_inst_meta_0_q <= cond_pred_addr_rd_val;
                        1'b1:    cond_pred_inst_meta_1_q <= cond_pred_addr_rd_val;
                        default: begin end
                    endcase
                end
            end

            assign selected_cond_pred_agree = fetch_meta_inst_empty_i ?
                cond_pred_addr_rd_val : cond_pred_inst_rd_val;
        end else begin : gen_direct_cond_prediction
            assign selected_cond_pred_agree = live_cond_pred_agree;
        end
    endgenerate

    logic cond_pred_branch;
    assign cond_pred_branch = selected_cond_pred_agree ?
        static_pred_branch : !static_pred_branch;
    logic update_agree;
    assign update_agree = (bp_update_taken_i == bp_update_static_taken_i);
    logic loop_update_hit;
    assign loop_update_hit =
        ENABLE_LOOP_PRED &&
        loop_valid[loop_update_index] &&
        (loop_tag[loop_update_index] == loop_update_tag);
    logic loop_update_ready;
    assign loop_update_ready =
        loop_update_hit &&
        (|loop_conf[loop_update_index]) &&
        (loop_trip[loop_update_index] != {LOOP_COUNT_WIDTH{1'b0}});
    logic loop_update_last_iter;
    assign loop_update_last_iter = loop_last_iter[loop_update_index];
    logic loop_update_pred_agree;
    assign loop_update_pred_agree = !loop_update_last_iter;
    logic loop_update_pred_branch;
    assign loop_update_pred_branch =
        loop_update_pred_agree ? bp_update_static_taken_i :
                                 !bp_update_static_taken_i;
    logic bht_update_pred_branch;
    assign bht_update_pred_branch =
        bht_ctr[update_index][1] ? bp_update_static_taken_i :
        !bp_update_static_taken_i;
    logic base_update_pred_branch;
    assign base_update_pred_branch =
        loop_update_ready ? loop_update_pred_branch : bht_update_pred_branch;
    logic corr_update_pred_branch;
    assign corr_update_pred_branch =
        corr_ctr[corr_update_index][1] ? bp_update_static_taken_i :
        !bp_update_static_taken_i;
    logic loop_iter_sat;
    assign loop_iter_sat = &loop_iter[loop_update_index];
    logic [LOOP_COUNT_WIDTH-1:0] loop_observed_trip;
    assign loop_observed_trip =
        loop_iter_sat ? {LOOP_COUNT_WIDTH{1'b1}} :
                        (loop_iter[loop_update_index] +
                         {{(LOOP_COUNT_WIDTH-1){1'b0}}, 1'b1});
    logic [CORR_HISTORY_BITS-1:0] corr_update_hist_next;
    // 相关历史位宽为一时不需要拼接移位，多位历史则保留旧历史并移入最新方向
    generate
        if (CORR_HISTORY_BITS == 1) begin : gen_corr_hist_shift_single
            assign corr_update_hist_next = bp_update_taken_i;
        end else begin : gen_corr_hist_shift_multi
            assign corr_update_hist_next =
                {corr_hist[corr_update_hist_index][CORR_HISTORY_BITS-2:0],
                 bp_update_taken_i};
        end
    endgenerate
    logic [`INST_ADDR_WIDTH-1:0] link_pc_step;
    generate
        if (ENABLE_C) begin : gen_c_link_step
            assign link_pc_step = inst_len_2_i ? `INST_ADDR_WIDTH'd2 : `INST_ADDR_WIDTH'd4;
        end else begin : gen_rv_link_step
            assign link_pc_step = `INST_ADDR_WIDTH'd4;
        end
    endgenerate

    logic [`INST_ADDR_WIDTH-1:0] link_pc;
    assign link_pc = pc_i + link_pc_step;

    // 返回地址栈深度为二时采用三个物理寄存器轮换角色，其他深度使用通用栈指针
    generate
        if (!ENABLE_C && (RAS_DEPTH == 2)) begin : gen_rv_ras_depth2_shift
            // 三组物理数据寄存器循环承担栈顶、暂存和较早返回地址三个逻辑角色
            // 每个周期捕获 link_pc，与响应周期的调用和返回译码分开
            // 调用只更新窄角色状态，使新捕获的返回地址成为栈顶；满栈弹出时交换栈顶和较早地址的角色
            // 该结构保持深度为二的饱和栈行为
            // 指令译码不进入任何 32 位返回地址寄存器的 CE，也不让全部 64 位返回地址经过下一状态选择器
            logic [1:0] ras_count_q;
            logic [1:0] ras_count_d;
            logic [1:0] ras_top_bank_q;
            logic [1:0] ras_scratch_bank_q;
            logic [JALR_TARGET_WIDTH-1:0] ras_data_bank0;
            logic [JALR_TARGET_WIDTH-1:0] ras_data_bank1;
            logic [JALR_TARGET_WIDTH-1:0] ras_data_bank2;
            logic [JALR_TARGET_WIDTH-1:0] ras_top_data;

            initial begin
                ras_count_q = 2'd0;
                ras_top_bank_q = 2'd0;
                ras_scratch_bank_q = 2'd2;
                ras_data_bank0 = {JALR_TARGET_WIDTH{1'b0}};
                ras_data_bank1 = {JALR_TARGET_WIDTH{1'b0}};
                ras_data_bank2 = {JALR_TARGET_WIDTH{1'b0}};
            end

            assign ras_nonempty = (ras_count_q != 2'd0);
            assign ras_pred_target = ras_top_data;
            // 栈顶和暂存角色必须是 {0,1,2} 中不同的成员，未被选择的成员就是较早的返回地址
            logic [1:0] ras_older_bank;
            // 逻辑较早项由当前 top 与暂存寄存器角色确定，三种角色始终互不相同
            always_comb begin
                case ({ras_top_bank_q, ras_scratch_bank_q})
                    4'b00_01, 4'b01_00: ras_older_bank = 2'd2;
                    4'b00_10, 4'b10_00: ras_older_bank = 2'd1;
                    default:            ras_older_bank = 2'd0;
                endcase
            end

            // 栈顶数据只从当前角色对应的寄存器读取，调用和返回不直接驱动宽数据写使能
            always_comb begin
                case (ras_top_bank_q)
                    2'd0: ras_top_data = ras_data_bank0;
                    2'd1: ras_top_data = ras_data_bank1;
                    default: ras_top_data = ras_data_bank2;
                endcase
            end

            // 将三个可达占用数编码为一个状态向量
            // 如果使用两个独立的写入标志，综合可能把响应周期的调用和返回译码放到专用 S/R 引脚
            // 其建立时间要求远严于 D 输入的完整下一状态函数，因此将该译码保留在普通状态数据逻辑中，同时保持两级状态行为
            // RAS 占用数下一状态仅响应有效调用或返回，空栈返回不会使计数下溢
            always_comb begin
                ras_count_d = ras_count_q;
                if (rst_n && inst_valid_i && !any_stall_i) begin
                    if (inst_jal_call) begin
                        if (ras_count_q == 2'd0) begin
                            ras_count_d = 2'd1;
                        end else begin
                            ras_count_d = 2'd2;
                        end
                    end else if (ras_pred_hit) begin
                        if (ras_count_q == 2'd2) begin
                            ras_count_d = 2'd1;
                        end else begin
                            ras_count_d = 2'd0;
                        end
                    end
                end
            end

            // 每拍先写入暂存角色的返回地址，再按调用或返回更新窄角色选择寄存器
            always_ff @(posedge clk) begin
                ras_count_q <= ras_count_d;

                // 恰有一组物理寄存器作为暂存，其 CE 只由寄存器角色状态决定
                // 调用和返回译码只更新选择器，不进入返回地址寄存器的控制引脚
                case (ras_scratch_bank_q)
                    2'd0: ras_data_bank0 <=
                        link_pc[JALR_TARGET_WIDTH-1:0];
                    2'd1: ras_data_bank1 <=
                        link_pc[JALR_TARGET_WIDTH-1:0];
                    default: ras_data_bank2 <=
                        link_pc[JALR_TARGET_WIDTH-1:0];
                endcase

                if (rst_n && inst_valid_i && !any_stall_i) begin
                    if (inst_jal_call) begin
                        ras_top_bank_q <= ras_scratch_bank_q;
                        if (ras_count_q == 2'd0) begin
                            ras_scratch_bank_q <= ras_top_bank_q;
                        end else if (ras_count_q == 2'd1) begin
                            ras_scratch_bank_q <= ras_older_bank;
                        end else begin
                            // 满栈压入仅替换逻辑顶部
                            ras_scratch_bank_q <= ras_top_bank_q;
                        end
                    end else if (ras_pred_hit) begin
                        if (ras_count_q == 2'd2) begin
                            ras_top_bank_q <= ras_older_bank;
                        end
                    end
                end
            end
        end else begin : gen_pointer_ras
            logic [JALR_TARGET_WIDTH-1:0] ras_stack [0:RAS_DEPTH-1];
            logic [RAS_PTR_WIDTH-1:0] ras_sp;
            integer ras_i;

            logic ras_full;
            assign ras_full = (ras_sp == RAS_DEPTH_VALUE);
            logic [RAS_PTR_WIDTH-1:0] ras_sp_top;
            assign ras_sp_top =
                ras_sp - {{(RAS_PTR_WIDTH-1){1'b0}}, 1'b1};
            logic [RAS_INDEX_WIDTH-1:0] ras_top_index;
            assign ras_top_index =
                (|ras_sp) ? ras_sp_top[RAS_INDEX_WIDTH-1:0] :
                            {RAS_INDEX_WIDTH{1'b0}};
            logic [RAS_INDEX_WIDTH-1:0] ras_push_index;
            assign ras_push_index =
                ras_full ? RAS_LAST_INDEX :
                           ras_sp[RAS_INDEX_WIDTH-1:0];

            initial begin
                for (ras_i = 0; ras_i < RAS_DEPTH; ras_i = ras_i + 1) begin
                    ras_stack[ras_i] = {JALR_TARGET_WIDTH{1'b0}};
                end
                ras_sp = {RAS_PTR_WIDTH{1'b0}};
            end

            assign ras_nonempty = |ras_sp;
            assign ras_pred_target = ras_stack[ras_top_index];

            // 通用 RAS 在调用时压栈、返回时弹栈，满栈调用覆盖最旧可写位置
            always_ff @(posedge clk) begin
                if (rst_n && inst_valid_i && !any_stall_i) begin
                    if (inst_jal_call) begin
                        ras_stack[ras_push_index] <=
                            link_pc[JALR_TARGET_WIDTH-1:0];
                        if (!ras_full) begin
                            ras_sp <= ras_sp +
                                {{(RAS_PTR_WIDTH-1){1'b0}}, 1'b1};
                        end
                    end else if (ras_pred_hit) begin
                        ras_sp <= ras_sp -
                            {{(RAS_PTR_WIDTH-1){1'b0}}, 1'b1};
                    end
                end
            end
        end
    endgenerate

    // 训练端根据实际方向更新 BHT 计数器、循环次数和相关历史，每个表项只在有效训练事件发生时写入
    // BHT、循环表和相关表共享同一训练有效条件
    always_ff @(posedge clk) begin
        if (rst_n && bp_update_valid_i) begin
            if (ENABLE_CORR_PRED) begin
                if (corr_update_pred_branch != base_update_pred_branch) begin
                    if (corr_update_pred_branch == bp_update_taken_i) begin
                        if (corr_sel[corr_update_hist_index] != 2'b11) begin
                            corr_sel[corr_update_hist_index] <=
                                corr_sel[corr_update_hist_index] + 2'b01;
                        end
                    end else if (base_update_pred_branch == bp_update_taken_i) begin
                        if (corr_sel[corr_update_hist_index] != 2'b00) begin
                            corr_sel[corr_update_hist_index] <=
                                corr_sel[corr_update_hist_index] - 2'b01;
                        end
                    end
                end

                case (corr_ctr[corr_update_index])
                    2'b00: corr_ctr[corr_update_index] <= update_agree ? 2'b01 : 2'b00;
                    2'b01: corr_ctr[corr_update_index] <= update_agree ? 2'b10 : 2'b00;
                    2'b10: corr_ctr[corr_update_index] <= update_agree ? 2'b11 : 2'b01;
                    default: corr_ctr[corr_update_index] <= update_agree ? 2'b11 : 2'b10;
                endcase
                corr_hist[corr_update_hist_index] <= corr_update_hist_next;
            end

            case (bht_ctr[update_index])
                2'b00: bht_ctr[update_index] <= update_agree ? 2'b01 : 2'b00;
                2'b01: bht_ctr[update_index] <= update_agree ? 2'b10 : 2'b00;
                2'b10: bht_ctr[update_index] <= update_agree ? 2'b11 : 2'b01;
                default: bht_ctr[update_index] <= update_agree ? 2'b11 : 2'b10;
            endcase

            if (ENABLE_LOOP_PRED) begin
                if (!loop_update_hit) begin
                    loop_valid[loop_update_index] <= 1'b1;
                    loop_tag[loop_update_index] <= loop_update_tag;
                    loop_trip[loop_update_index] <= {LOOP_COUNT_WIDTH{1'b0}};
                    loop_iter[loop_update_index] <=
                        update_agree ? {{(LOOP_COUNT_WIDTH-1){1'b0}}, 1'b1} :
                                       {LOOP_COUNT_WIDTH{1'b0}};
                    loop_conf[loop_update_index]      <= 2'b00;
                    loop_last_iter[loop_update_index] <= 1'b0;
                end else if (update_agree) begin
                    if (!loop_iter_sat) begin
                        loop_iter[loop_update_index] <= loop_observed_trip;
                        // 下一拍迭代计数为 loop_observed_trip，判断 (loop_observed_trip + 1) == loop_trip
                        loop_last_iter[loop_update_index] <=
                            !(&loop_observed_trip) &&
                            ((loop_observed_trip + {{(LOOP_COUNT_WIDTH-1){1'b0}}, 1'b1}) ==
                             loop_trip[loop_update_index]);
                    end else begin
                        loop_last_iter[loop_update_index] <= 1'b0;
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
                    loop_iter[loop_update_index]      <= {LOOP_COUNT_WIDTH{1'b0}};
                    // 迭代归零后，仅当新 trip 计数为 1 时下一拍即为末次迭代
                    loop_last_iter[loop_update_index] <=
                        (loop_observed_trip == {{(LOOP_COUNT_WIDTH-1){1'b0}}, 1'b1});
                end
            end
        end
        if (rst_n && jalr_update_valid_i) begin
            jalr_tag_valid[jalr_update_index] <= {1'b1, jalr_update_tag};
            jalr_target[jalr_update_index] <=
                jalr_update_target_i[JALR_TARGET_WIDTH-1:0];
        end
    end

    // 分支与 JAL 目标地址：定宽模式直接复用取指侧预计算目标；压缩模式共享单一 pc_i + bj_imm 加法器
    logic [`INST_ADDR_WIDTH-1:0] branch_target_addr;
    logic [`INST_ADDR_WIDTH-1:0] jal_target_addr;

    generate
        if (ENABLE_C) begin : gen_c_shared_bj_target
            logic [`INST_ADDR_WIDTH-1:0] bj_imm;
            logic [`INST_ADDR_WIDTH-1:0] bj_target_addr;
            logic [`INST_ADDR_WIDTH-1:0] c_b_imm_ext;
            assign c_b_imm_ext = {{(`INST_ADDR_WIDTH-13){c_b_imm[12]}}, c_b_imm};
            assign bj_imm = inst_jal ? inst_j_type_imm :
                            (use_c_decode ? c_b_imm_ext : rv_inst_b_type_imm);
            assign bj_target_addr     = pc_i + bj_imm;
            assign branch_target_addr = bj_target_addr;
            assign jal_target_addr    = bj_target_addr;
        end else begin : gen_rv_branch_target
            assign branch_target_addr = direct_target_i;
            assign jal_target_addr    = direct_target_i;
        end
    endgenerate

    // 内部信号
    logic is_pred_branch;
    logic is_pred_jal;
    logic is_pred_jalr;
    logic branch_taken;
    logic direct_predict;
    logic jalr_predict;
    logic pred_enable;
    assign pred_enable = ~any_stall_i;

    // 输出分成固定宽度快速路径和压缩译码路径，二者均在 stall 时抑制预测跳转
    generate
        if (!ENABLE_C) begin : gen_rv_fast_prediction_output
            // BRANCH、JALR 和 JAL 共享 opcode[6:5]=11 以及 opcode[1:0]=11，在最终有效门只译码一次公共部分
            // 三个类别条件及原始 RAS/BTB 命中并行计算，组合逻辑不再依赖低位操作码
            logic rv_control_opcode_common;
            assign rv_control_opcode_common =
                (opcode[6:5] == 2'b11) && (opcode[1:0] == 2'b11);
            logic rv_branch_class;
            assign rv_branch_class = opcode[4:2] == 3'b000;
            logic rv_jalr_class;
            assign rv_jalr_class = opcode[4:2] == 3'b001;
            logic rv_jal_class;
            assign rv_jal_class = opcode[4:2] == 3'b011;
            logic rv_raw_branch_taken;
            assign rv_raw_branch_taken = rv_branch_class && cond_pred_branch;
            logic rv_raw_jal_taken;
            assign rv_raw_jal_taken = rv_jal_class;
            logic rv_raw_jalr_taken;
            assign rv_raw_jalr_taken =
                rv_jalr_class && rv_raw_jalr_pred_hit;
            logic rv_metadata_enable;
            assign rv_metadata_enable =
                inst_valid_i && rv_control_opcode_common;
            logic rv_prediction_enable;
            assign rv_prediction_enable =
                pred_enable && rv_metadata_enable;
            logic rv_direct_prediction_taken;
            assign rv_direct_prediction_taken =
                rv_prediction_enable &&
                (rv_raw_branch_taken || rv_raw_jal_taken);
            logic rv_jalr_prediction_taken;
            assign rv_jalr_prediction_taken =
                rv_prediction_enable && rv_raw_jalr_taken;
            // 在支持的固定宽度控制操作码中，opcode[2] 与 !opcode[3] 唯一标识 JALR
            // 先根据该类别选择目标，而不是等待较晚的 RAS 或 BTB 命中；未命中时 branch_taken 保持低，不使用目标地址
            logic rv_target_is_jalr_class;
            assign rv_target_is_jalr_class = opcode[2] && !opcode[3];
            logic [`INST_ADDR_WIDTH-1:0] rv_class_prediction_target;
            assign rv_class_prediction_target =
                rv_target_is_jalr_class ? rv_raw_jalr_pred_target :
                                          branch_target_addr;

            assign is_pred_branch =
                rv_metadata_enable && rv_raw_branch_taken;
            assign is_pred_jal =
                rv_metadata_enable && rv_raw_jal_taken;
            assign is_pred_jalr =
                rv_metadata_enable && rv_raw_jalr_taken;
            assign direct_predict = rv_direct_prediction_taken;
            assign jalr_predict = rv_jalr_prediction_taken;
            assign branch_taken = direct_predict || jalr_predict;
            assign branch_addr_o = rv_class_prediction_target;
        end else begin : gen_c_prediction_output
            // 压缩遗留模式保持原有译码及输出网络不变
            logic c_path_pred_branch;
            assign c_path_pred_branch =
                inst_valid_i && inst_type_branch && cond_pred_branch;
            logic c_path_pred_jal;
            assign c_path_pred_jal = inst_valid_i && inst_jal;
            logic c_path_pred_jalr;
            assign c_path_pred_jalr = inst_valid_i && jalr_pred_hit;
            logic c_path_branch_taken;
            assign c_path_branch_taken =
                pred_enable &&
                (c_path_pred_branch || c_path_pred_jal || c_path_pred_jalr);

            assign is_pred_branch = c_path_pred_branch;
            assign is_pred_jal = c_path_pred_jal;
            assign is_pred_jalr = c_path_pred_jalr;
            assign direct_predict = 1'b0;
            assign jalr_predict = 1'b0;
            assign branch_taken = c_path_branch_taken;
            assign branch_addr_o =
                (pred_enable && c_path_pred_jalr) ? jalr_pred_target :
                (pred_enable && c_path_pred_jal)  ? jal_target_addr :
                                                   branch_target_addr;
        end
    endgenerate

    // 标识当前指令是否为条件分支，并将该信息传递给 EXU
    // JALR 和 JAL 不属于条件分支
    assign is_pred_branch_o = is_pred_branch;
    assign is_pred_jalr_o = is_pred_jalr;
    assign direct_predict_o = direct_predict;
    assign jalr_predict_o = jalr_predict;

    assign branch_taken_o = branch_taken;  // 分支预测结果，且不在 stall 状态
    assign pred_target_o = branch_addr_o;

    // 预测为跳转而实际不跳转的情况由 EXU 处理
endmodule
