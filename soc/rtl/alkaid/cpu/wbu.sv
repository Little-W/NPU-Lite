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
// 模块名称: wbu
// 功能描述: 写回单元（Write-Back Unit）
//           对来自 LSU/MUL/ALU/DIV/CSR 的完成结果进行优先级仲裁，通过
//           commit_id 最新写回编号表过滤 WAW 过期结果，并打拍输出至 GPR 与 CSR。
//           通过 PIPELINE_STAGES 参数隔离 P3 紧凑实现与 P4/P5 缓冲实现。
// ============================================================================
module wbu #(
    parameter int PIPELINE_STAGES     = 5,     // 流水线级数（3/4/5）
    parameter bit ENABLE_BPU_ENHANCED = 1'b0   // 增强分支预测开关
) (
    input  logic                               clk,
    input  logic                               rst_n,

    // 发射侧分配信息（用于写回侧 WAW 最新值过滤）
    input  logic                               alloc_valid_i,
    input  logic [ `REG_ADDR_WIDTH-1:0]        alloc_waddr_i,
    input  logic [`COMMIT_ID_WIDTH-1:0]        alloc_commit_id_i,
    input  logic                               alloc_rollback_i,
    input  logic [`COMMIT_ID_WIDTH-1:0]        alloc_rollback_commit_id_i,
    input  logic                               alloc_prewrite_inhibit_i,
    input  logic [`COMMIT_ID_WIDTH-1:0]        alloc_prewrite_inhibit_commit_id_i,

    // P3 专用传输编号与架构有效查询接口
    input  logic [(1 << `COMMIT_ID_WIDTH)-1:0] stage3_arch_live_i,
    input  logic                               stage3_tag_valid_i,
    input  logic [ `REG_ADDR_WIDTH-1:0]        stage3_tag_waddr_i,
    output logic                               stage3_tag_query_valid_o,
    output logic [`COMMIT_ID_WIDTH-1:0]        stage3_tag_query_id_o,

    // 来自 EXU 的 ALU 写回数据
    input  logic [ `REG_DATA_WIDTH-1:0]        alu_reg_wdata_i,
    input  logic                               alu_reg_we_i,
    input  logic [ `REG_ADDR_WIDTH-1:0]        alu_reg_waddr_i,
    input  logic [`COMMIT_ID_WIDTH-1:0]        alu_commit_id_i,
    input  logic                               alu_ticket_valid_i,
    output logic                               alu_ready_o,

    // 来自 EXU 的 MUL 写回数据
    input  logic [ `REG_DATA_WIDTH-1:0]        mul_reg_wdata_i,
    input  logic                               mul_reg_we_i,
    input  logic [ `REG_ADDR_WIDTH-1:0]        mul_reg_waddr_i,
    input  logic [`COMMIT_ID_WIDTH-1:0]        mul_commit_id_i,
    input  logic                               mul_ticket_valid_i,
    output logic                               mul_ready_o,

    // 来自 EXU 的 DIV 写回数据
    input  logic [ `REG_DATA_WIDTH-1:0]        div_reg_wdata_i,
    input  logic                               div_reg_we_i,
    input  logic [ `REG_ADDR_WIDTH-1:0]        div_reg_waddr_i,
    input  logic [`COMMIT_ID_WIDTH-1:0]        div_commit_id_i,
    input  logic                               div_ticket_valid_i,
    output logic                               div_ready_o,

    // 来自 EXU 的 CSR 写回请求
    input  logic [ `REG_DATA_WIDTH-1:0]        csr_wdata_i,
    input  logic                               csr_we_i,
    input  logic [ `BUS_ADDR_WIDTH-1:0]        csr_waddr_i,
    input  logic [`COMMIT_ID_WIDTH-1:0]        csr_commit_id_i,
    output logic                               csr_ready_o,

    // 来自 EXU 的 CSR 读结果写回 GPR
    input  logic [ `REG_DATA_WIDTH-1:0]        csr_reg_wdata_i,
    input  logic [ `REG_ADDR_WIDTH-1:0]        csr_reg_waddr_i,
    input  logic                               csr_reg_we_i,
    input  logic                               csr_ticket_valid_i,

    // 来自 EXU 的 LSU 写回数据
    input  logic [ `REG_DATA_WIDTH-1:0]        lsu_reg_wdata_i,
    input  logic                               lsu_reg_we_i,
    input  logic                               lsu_reg_hot_we_i,
    input  logic [ `REG_ADDR_WIDTH-1:0]        lsu_pending_reg_waddr_i,
    input  logic [`COMMIT_ID_WIDTH-1:0]        lsu_pending_commit_id_i,
    input  logic                               lsu_pending_ticket_valid_i,
    input  logic [ `REG_ADDR_WIDTH-1:0]        lsu_hot_reg_waddr_i,
    input  logic [`COMMIT_ID_WIDTH-1:0]        lsu_hot_commit_id_i,
    input  logic                               lsu_hot_ticket_valid_i,

    // 长指令完成提交信号（对接 HDU）
    output logic                               commit_valid_o,
    output logic [`COMMIT_ID_WIDTH-1:0]        commit_id_o,

    // 通用寄存器堆写回接口与候选数据总线
    output logic [ `REG_DATA_WIDTH-1:0]        reg_wdata_o,
    output logic                               reg_we_o,
    output logic [ `REG_ADDR_WIDTH-1:0]        reg_waddr_o,
    output logic [2:0]                         reg_wdata_src_sel_o,
    output logic [7:0][`REG_DATA_WIDTH-1:0]    reg_wdata_candidates_o,

    // CSR 写回接口
    output logic [ `REG_DATA_WIDTH-1:0]        csr_wdata_o,
    output logic                               csr_we_o,
    output logic [ `BUS_ADDR_WIDTH-1:0]        csr_waddr_o
);

    generate
        if (PIPELINE_STAGES == 3) begin : gen_three_stage_wbu
            // ================================================================
            // P3 专用紧凑写回实现：单项 ALU 暂存槽 + HDU 编号表查址
            // ================================================================
            logic lsu_active;
            logic mul_active;
            logic div_active;
            logic csr_reg_active;
            logic alu_active;
            assign lsu_active     = lsu_reg_we_i;
            assign mul_active     = mul_reg_we_i;
            assign div_active     = div_reg_we_i;
            assign csr_reg_active = csr_reg_we_i;
            assign alu_active     = alu_reg_we_i;

            // 单项 ALU 暂存槽，吸收 ALU 与长操作同拍完成的冲突
            logic [`REG_DATA_WIDTH-1:0]  alu_skid_wdata_q;
            logic [`COMMIT_ID_WIDTH-1:0] alu_skid_commit_id_q;
            logic                        alu_skid_valid_q;
            logic                        alu_skid_empty;
            logic                        alu_skid_full;
            logic                        alu_skid_push;
            logic                        alu_skid_pop;
            logic                        non_alu_active;
            logic                        alu_direct_select;

            assign alu_skid_empty    = !alu_skid_valid_q;
            assign alu_skid_full     = alu_skid_valid_q;
            assign non_alu_active    = lsu_active || mul_active || div_active || csr_reg_active;
            assign alu_skid_pop      = !non_alu_active && !alu_skid_empty;
            assign alu_direct_select = alu_active && !non_alu_active && alu_skid_empty;
            assign alu_skid_push     = alu_active && alu_ticket_valid_i && !alu_direct_select &&
                                       (!alu_skid_full || alu_skid_pop);

            assign mul_ready_o = !lsu_active;
            assign div_ready_o = !lsu_active && !mul_active;
            assign csr_ready_o = !lsu_active && !mul_active && !div_active;
            assign alu_ready_o = !alu_skid_full || alu_skid_pop;

            // 暂存数据与编号仅在入槽时更新，不复位
            always_ff @(posedge clk) begin
                if (alu_skid_push) begin
                    alu_skid_wdata_q     <= alu_reg_wdata_i;
                    alu_skid_commit_id_q <= alu_commit_id_i;
                end
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    alu_skid_valid_q <= 1'b0;
                end else if (alu_skid_push) begin
                    alu_skid_valid_q <= 1'b1;
                end else if (alu_skid_pop) begin
                    alu_skid_valid_q <= 1'b0;
                end
            end

            // 固定优先级仲裁：LSU > MUL > DIV > CSR > ALU Skid > ALU Direct
            logic [`REG_DATA_WIDTH-1:0]  selected_wdata;
            logic [`COMMIT_ID_WIDTH-1:0] selected_commit_id;
            logic                        selected_valid;
            logic                        selected_ticket_valid;

            always_comb begin
                selected_wdata        = `ZeroWord;
                selected_commit_id    = {`COMMIT_ID_WIDTH{1'b0}};
                selected_valid        = 1'b0;
                selected_ticket_valid = 1'b0;

                if (lsu_active) begin
                    selected_wdata        = lsu_reg_wdata_i;
                    selected_commit_id    = lsu_reg_hot_we_i ? lsu_hot_commit_id_i : lsu_pending_commit_id_i;
                    selected_valid        = 1'b1;
                    selected_ticket_valid = lsu_reg_hot_we_i ? lsu_hot_ticket_valid_i : lsu_pending_ticket_valid_i;
                end else if (mul_active) begin
                    selected_wdata        = mul_reg_wdata_i;
                    selected_commit_id    = mul_commit_id_i;
                    selected_valid        = 1'b1;
                    selected_ticket_valid = mul_ticket_valid_i;
                end else if (div_active) begin
                    selected_wdata        = div_reg_wdata_i;
                    selected_commit_id    = div_commit_id_i;
                    selected_valid        = 1'b1;
                    selected_ticket_valid = div_ticket_valid_i;
                end else if (csr_reg_active) begin
                    selected_wdata        = csr_reg_wdata_i;
                    selected_commit_id    = csr_commit_id_i;
                    selected_valid        = 1'b1;
                    selected_ticket_valid = csr_ticket_valid_i;
                end else if (!alu_skid_empty) begin
                    selected_wdata        = alu_skid_wdata_q;
                    selected_commit_id    = alu_skid_commit_id_q;
                    selected_valid        = 1'b1;
                    selected_ticket_valid = 1'b1;
                end else if (alu_active) begin
                    selected_wdata        = alu_reg_wdata_i;
                    selected_commit_id    = alu_commit_id_i;
                    selected_valid        = 1'b1;
                    selected_ticket_valid = alu_ticket_valid_i;
                end
            end

            logic                        selected_same_cycle_alloc;
            logic                        selected_wb_eligible;
            logic                        selected_transport_valid;
            logic [ `REG_ADDR_WIDTH-1:0] selected_waddr;
            logic                        selected_stage3_live;
            logic                        selected_publish;

            assign selected_same_cycle_alloc = selected_valid && selected_ticket_valid && alloc_valid_i &&
                                               (alloc_commit_id_i == selected_commit_id);
            assign selected_wb_eligible      = selected_valid && (selected_same_cycle_alloc || selected_ticket_valid);
            assign selected_transport_valid  = selected_same_cycle_alloc ||
                                               (selected_valid && selected_ticket_valid && stage3_tag_valid_i);
            assign selected_waddr            = selected_same_cycle_alloc ? alloc_waddr_i : stage3_tag_waddr_i;

            assign stage3_tag_query_valid_o  = selected_valid && selected_ticket_valid && !selected_same_cycle_alloc;
            assign stage3_tag_query_id_o     = selected_commit_id;

            assign selected_stage3_live      = selected_same_cycle_alloc ? 1'b1 :
                                               (selected_transport_valid && stage3_arch_live_i[selected_commit_id]);
            assign selected_publish          = selected_valid && selected_wb_eligible && selected_transport_valid;

            // P3 写回级打拍寄存器（CSR 地址仅保留 12 位有效宽度）
            logic [`REG_DATA_WIDTH-1:0]  reg_wdata_q;
            logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_q;
            logic [`COMMIT_ID_WIDTH-1:0] commit_id_q;
            logic                        reg_we_q;
            logic                        commit_valid_q;
            logic                        csr_we_q;
            logic [`REG_DATA_WIDTH-1:0]  csr_wdata_q;
            logic [11:0]                 csr_waddr_q;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    reg_we_q       <= 1'b0;
                    commit_valid_q <= 1'b0;
                    csr_we_q       <= 1'b0;
                end else begin
                    reg_we_q       <= selected_publish && selected_stage3_live;
                    commit_valid_q <= selected_publish;
                    csr_we_q       <= csr_we_i;
                end
            end

            always_ff @(posedge clk) begin
                reg_wdata_q <= selected_wdata;
                reg_waddr_q <= selected_waddr;
                commit_id_q <= selected_commit_id;
                csr_wdata_q <= csr_wdata_i;
                csr_waddr_q <= csr_waddr_i[11:0];
            end

            assign reg_wdata_o               = reg_wdata_q;
            assign reg_we_o                  = reg_we_q;
            assign reg_waddr_o               = reg_waddr_q;
            assign commit_valid_o            = commit_valid_q;
            assign commit_id_o               = commit_id_q;
            assign reg_wdata_src_sel_o       = 3'd1;
            assign reg_wdata_candidates_o[0] = `ZeroWord;
            assign reg_wdata_candidates_o[1] = reg_wdata_q;
            assign reg_wdata_candidates_o[2] = `ZeroWord;
            assign reg_wdata_candidates_o[3] = `ZeroWord;
            assign reg_wdata_candidates_o[4] = `ZeroWord;
            assign reg_wdata_candidates_o[5] = `ZeroWord;
            assign reg_wdata_candidates_o[6] = `ZeroWord;
            assign reg_wdata_candidates_o[7] = `ZeroWord;
            assign csr_wdata_o               = csr_wdata_q;
            assign csr_we_o                  = csr_we_q;
            assign csr_waddr_o               = {{(`BUS_ADDR_WIDTH-12){1'b0}}, csr_waddr_q};

        end else begin : gen_registered_wbu
            // ================================================================
            // P4/P5 带缓冲写回实现：MUL/ALU 写回 FIFO + 3 份并行 WAW 编号表
            // ================================================================
            assign stage3_tag_query_valid_o = 1'b0;
            assign stage3_tag_query_id_o    = {`COMMIT_ID_WIDTH{1'b0}};

            localparam int unsigned MUL_FIFO_DEPTH = 1;
            localparam int unsigned ALU_FIFO_DEPTH = 2;
            localparam int unsigned WB_REG_COUNT   = (1 << `REG_ADDR_WIDTH);

            // MUL 写回缓冲（深度 1）
            logic [`REG_DATA_WIDTH-1:0]  mul_fifo_wdata;
            logic [ `REG_ADDR_WIDTH-1:0] mul_fifo_waddr;
            logic [`COMMIT_ID_WIDTH-1:0] mul_fifo_commit_id;
            logic                        mul_fifo_push;
            logic                        mul_fifo_pop;
            logic                        mul_fifo_full;
            logic                        mul_fifo_empty;
            logic [$clog2(MUL_FIFO_DEPTH+1)-1:0] unused_mul_fifo_count;

            reg_wb_fifo #(.FIFO_DEPTH(MUL_FIFO_DEPTH)) mul_fifo_inst (
                .clk        (clk),
                .rst_n      (rst_n),
                .wdata_i    (mul_reg_wdata_i),
                .waddr_i    (mul_reg_waddr_i),
                .commit_id_i(mul_commit_id_i),
                .push       (mul_fifo_push),
                .pop        (mul_fifo_pop),
                .wdata_o    (mul_fifo_wdata),
                .waddr_o    (mul_fifo_waddr),
                .commit_id_o(mul_fifo_commit_id),
                .full       (mul_fifo_full),
                .empty      (mul_fifo_empty),
                .count      (unused_mul_fifo_count)
            );

            // ALU 写回缓冲（深度 2）
            logic [`REG_DATA_WIDTH-1:0]  alu_fifo_wdata;
            logic [ `REG_ADDR_WIDTH-1:0] alu_fifo_waddr;
            logic [`COMMIT_ID_WIDTH-1:0] alu_fifo_commit_id;
            logic                        alu_fifo_push;
            logic                        alu_fifo_pop;
            logic                        alu_fifo_full;
            logic                        alu_fifo_empty;
            logic [$clog2(ALU_FIFO_DEPTH+1)-1:0] unused_alu_fifo_count;

            reg_wb_fifo #(.FIFO_DEPTH(ALU_FIFO_DEPTH)) alu_fifo_inst (
                .clk        (clk),
                .rst_n      (rst_n),
                .wdata_i    (alu_reg_wdata_i),
                .waddr_i    (alu_reg_waddr_i),
                .commit_id_i(alu_commit_id_i),
                .push       (alu_fifo_push),
                .pop        (alu_fifo_pop),
                .wdata_o    (alu_fifo_wdata),
                .waddr_o    (alu_fifo_waddr),
                .commit_id_o(alu_fifo_commit_id),
                .full       (alu_fifo_full),
                .empty      (alu_fifo_empty),
                .count      (unused_alu_fifo_count)
            );

            // 仲裁有效标志（优先级: LSU > MUL FIFO > ALU FIFO > ALU > MUL > DIV > CSR）
            logic lsu_active;
            logic mul_active;
            logic div_active;
            logic csr_reg_active;
            logic alu_active;
            logic any_fifo_valid;
            assign lsu_active     = lsu_reg_we_i;
            assign mul_active     = mul_reg_we_i;
            assign div_active     = div_reg_we_i;
            assign csr_reg_active = csr_reg_we_i;
            assign alu_active     = alu_reg_we_i;
            assign any_fifo_valid = !mul_fifo_empty || !alu_fifo_empty;

            // 三份并行分布式写回编号表（非 LSU、LSU 挂起、LSU 热缓存），避免晚到控制串接 RAM 读地址
            logic [`COMMIT_ID_WIDTH-1:0] wb_reg_owner             [0:WB_REG_COUNT-1];
            logic [`COMMIT_ID_WIDTH-1:0] wb_reg_owner_lsu_pending [0:WB_REG_COUNT-1];
            logic [`COMMIT_ID_WIDTH-1:0] wb_reg_owner_lsu_hot     [0:WB_REG_COUNT-1];

            // 延迟写表寄存器（降低发射级对 3 张分布式 RAM 写使能的扇出）
            logic                        wb_alloc_valid_q;
            logic [ `REG_ADDR_WIDTH-1:0] wb_alloc_waddr_q;
            logic [`COMMIT_ID_WIDTH-1:0] wb_alloc_commit_id_q;
            logic                        wb_alloc_rollback_match;
            logic                        wb_alloc_prewrite_inhibit_match;
            logic                        wb_alloc_live_q;

            assign wb_alloc_rollback_match = alloc_rollback_i &&
                                             (alloc_rollback_commit_id_i == wb_alloc_commit_id_q);

            if ((PIPELINE_STAGES == 5) && ENABLE_BPU_ENHANCED) begin : gen_p5_perf_prewrite_inhibit
                assign wb_alloc_prewrite_inhibit_match =
                    alloc_prewrite_inhibit_i &&
                    (alloc_prewrite_inhibit_commit_id_i == wb_alloc_commit_id_q);
            end else begin : gen_default_prewrite_inhibit
                assign wb_alloc_prewrite_inhibit_match = 1'b0;
            end

            assign wb_alloc_live_q = wb_alloc_valid_q &&
                                     !wb_alloc_rollback_match &&
                                     !wb_alloc_prewrite_inhibit_match;

            // LSU 双路并行编号表查询（去除无效的 P3 同拍旁路项）
            logic lsu_pending_waddr_nonzero;
            logic lsu_hot_waddr_nonzero;
            logic lsu_pending_owner_forward;
            logic lsu_pending_owner_match;
            logic lsu_hot_owner_forward;
            logic lsu_hot_owner_match;
            logic lsu_owner_match;

            assign lsu_pending_waddr_nonzero = (lsu_pending_reg_waddr_i != `ZeroReg);
            assign lsu_hot_waddr_nonzero     = (lsu_hot_reg_waddr_i != `ZeroReg);
            assign lsu_pending_owner_forward = wb_alloc_live_q && (wb_alloc_waddr_q == lsu_pending_reg_waddr_i);
            assign lsu_pending_owner_match   = lsu_pending_waddr_nonzero &&
                                               (lsu_pending_owner_forward ?
                                                   (wb_alloc_commit_id_q == lsu_pending_commit_id_i) :
                                                   (wb_reg_owner_lsu_pending[lsu_pending_reg_waddr_i] == lsu_pending_commit_id_i));
            assign lsu_hot_owner_forward     = wb_alloc_live_q && (wb_alloc_waddr_q == lsu_hot_reg_waddr_i);
            assign lsu_hot_owner_match       = lsu_hot_waddr_nonzero &&
                                               (lsu_hot_owner_forward ?
                                                   (wb_alloc_commit_id_q == lsu_hot_commit_id_i) :
                                                   (wb_reg_owner_lsu_hot[lsu_hot_reg_waddr_i] == lsu_hot_commit_id_i));
            assign lsu_owner_match           = lsu_reg_hot_we_i ? lsu_hot_owner_match : lsu_pending_owner_match;

            // 预寄存 MUL 写回就绪标志（与深度 1 FIFO 互反），消除 mul_ready_o 发射端反相 LUT
            logic mul_ready_q;
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    mul_ready_q <= 1'b1;
                end else if (mul_fifo_push) begin
                    mul_ready_q <= 1'b0;
                end else if (mul_fifo_pop) begin
                    mul_ready_q <= 1'b1;
                end
            end

            assign mul_ready_o = mul_ready_q;
            assign alu_ready_o = !alu_fifo_full;

            // 非 LSU 候选提前独立仲裁
            logic non_lsu_mul_fifo_sel;
            logic non_lsu_alu_fifo_sel;
            logic non_lsu_alu_sel;
            logic non_lsu_mul_sel;
            logic non_lsu_div_sel;
            logic non_lsu_csr_sel;
            assign non_lsu_mul_fifo_sel = !mul_fifo_empty;
            assign non_lsu_alu_fifo_sel = mul_fifo_empty && !alu_fifo_empty;
            assign non_lsu_alu_sel      = !any_fifo_valid && alu_active;
            assign non_lsu_mul_sel      = !any_fifo_valid && !alu_active && mul_active;
            assign non_lsu_div_sel      = !any_fifo_valid && !alu_active && !mul_active && div_active;
            assign non_lsu_csr_sel      = !any_fifo_valid && !alu_active && !mul_active && !div_active && csr_reg_active;

            logic mul_fifo_en;
            logic alu_fifo_en;
            logic div_en;
            logic csr_en;
            assign mul_fifo_en = non_lsu_mul_fifo_sel && !lsu_active;
            assign alu_fifo_en = non_lsu_alu_fifo_sel && !lsu_active;
            assign div_en      = non_lsu_div_sel      && !lsu_active;
            assign csr_en      = non_lsu_csr_sel      && !lsu_active;

            assign div_ready_o   = !div_active     || div_en;
            assign csr_ready_o   = !csr_reg_active || csr_en;
            assign mul_fifo_push = mul_active && mul_ready_o && (lsu_active || alu_active || any_fifo_valid);
            assign mul_fifo_pop  = mul_fifo_en;
            assign alu_fifo_push = alu_active && alu_ready_o && (lsu_active || any_fifo_valid);
            assign alu_fifo_pop  = alu_fifo_en;

            // 写回数据来源编码（与候选数据阵列一一对应）
            localparam logic [2:0] WB_SRC_NONE     = 3'd0;
            localparam logic [2:0] WB_SRC_LSU      = 3'd1;
            localparam logic [2:0] WB_SRC_MUL_FIFO = 3'd2;
            localparam logic [2:0] WB_SRC_ALU_FIFO = 3'd3;
            localparam logic [2:0] WB_SRC_MUL      = 3'd4;
            localparam logic [2:0] WB_SRC_DIV      = 3'd5;
            localparam logic [2:0] WB_SRC_ALU      = 3'd6;
            localparam logic [2:0] WB_SRC_CSR      = 3'd7;

            logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_r;
            logic [`COMMIT_ID_WIDTH-1:0] commit_id_r;
            logic                        reg_we_r;
            logic                        commit_valid_sel;
            logic [2:0]                  wb_src_sel_r;
            logic [ `REG_ADDR_WIDTH-1:0] non_lsu_reg_waddr;
            logic [`COMMIT_ID_WIDTH-1:0] non_lsu_commit_id;
            logic                        non_lsu_valid;
            logic [2:0]                  non_lsu_src_sel;

            // 非 LSU 候选控制信号选择
            always_comb begin
                non_lsu_reg_waddr = {`REG_ADDR_WIDTH{1'b0}};
                non_lsu_commit_id = {`COMMIT_ID_WIDTH{1'b0}};
                non_lsu_valid     = 1'b0;
                non_lsu_src_sel   = WB_SRC_NONE;

                if (non_lsu_mul_fifo_sel) begin
                    non_lsu_reg_waddr = mul_fifo_waddr;
                    non_lsu_commit_id = mul_fifo_commit_id;
                    non_lsu_valid     = 1'b1;
                    non_lsu_src_sel   = WB_SRC_MUL_FIFO;
                end else if (non_lsu_alu_fifo_sel) begin
                    non_lsu_reg_waddr = alu_fifo_waddr;
                    non_lsu_commit_id = alu_fifo_commit_id;
                    non_lsu_valid     = 1'b1;
                    non_lsu_src_sel   = WB_SRC_ALU_FIFO;
                end else if (non_lsu_alu_sel) begin
                    non_lsu_reg_waddr = alu_reg_waddr_i;
                    non_lsu_commit_id = alu_commit_id_i;
                    non_lsu_valid     = 1'b1;
                    non_lsu_src_sel   = WB_SRC_ALU;
                end else if (non_lsu_mul_sel) begin
                    non_lsu_reg_waddr = mul_reg_waddr_i;
                    non_lsu_commit_id = mul_commit_id_i;
                    non_lsu_valid     = 1'b1;
                    non_lsu_src_sel   = WB_SRC_MUL;
                end else if (non_lsu_div_sel) begin
                    non_lsu_reg_waddr = div_reg_waddr_i;
                    non_lsu_commit_id = div_commit_id_i;
                    non_lsu_valid     = 1'b1;
                    non_lsu_src_sel   = WB_SRC_DIV;
                end else if (non_lsu_csr_sel) begin
                    non_lsu_reg_waddr = csr_reg_waddr_i;
                    non_lsu_commit_id = csr_commit_id_i;
                    non_lsu_valid     = 1'b1;
                    non_lsu_src_sel   = WB_SRC_CSR;
                end
            end

            // 非 LSU 编号表匹配（与 LSU 并行）
            logic non_lsu_owner_forward;
            logic non_lsu_owner_match;
            assign non_lsu_owner_forward = wb_alloc_live_q && (wb_alloc_waddr_q == non_lsu_reg_waddr);
            assign non_lsu_owner_match   = non_lsu_valid && (non_lsu_reg_waddr != `ZeroReg) &&
                                           (non_lsu_owner_forward ?
                                               (wb_alloc_commit_id_q == non_lsu_commit_id) :
                                               (wb_reg_owner[non_lsu_reg_waddr] == non_lsu_commit_id));

            // 最终两路仲裁（LSU 优先于非 LSU）
            always_comb begin
                reg_waddr_r      = non_lsu_reg_waddr;
                commit_id_r      = non_lsu_commit_id;
                reg_we_r         = non_lsu_owner_match;
                commit_valid_sel = non_lsu_valid && (non_lsu_reg_waddr != `ZeroReg);
                wb_src_sel_r     = non_lsu_src_sel;

                if (lsu_active) begin
                    reg_waddr_r      = lsu_reg_hot_we_i ? lsu_hot_reg_waddr_i : lsu_pending_reg_waddr_i;
                    commit_id_r      = lsu_reg_hot_we_i ? lsu_hot_commit_id_i : lsu_pending_commit_id_i;
                    reg_we_r         = lsu_owner_match;
                    commit_valid_sel = lsu_reg_hot_we_i ? lsu_hot_waddr_nonzero : lsu_pending_waddr_nonzero;
                    wb_src_sel_r     = WB_SRC_LSU;
                end
            end

            // 延迟写表寄存器更新
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    wb_alloc_valid_q <= 1'b0;
                end else begin
                    wb_alloc_valid_q <= alloc_valid_i;
                end
            end

            always_ff @(posedge clk) begin
                if (alloc_valid_i) begin
                    wb_alloc_waddr_q     <= alloc_waddr_i;
                    wb_alloc_commit_id_q <= alloc_commit_id_i;
                end
            end

            // 三份分布式编号表同步写入
            always_ff @(posedge clk) begin
                if (wb_alloc_live_q) begin
                    wb_reg_owner[wb_alloc_waddr_q]             <= wb_alloc_commit_id_q;
                    wb_reg_owner_lsu_pending[wb_alloc_waddr_q] <= wb_alloc_commit_id_q;
                    wb_reg_owner_lsu_hot[wb_alloc_waddr_q]     <= wb_alloc_commit_id_q;
                end
            end

            // 写回级打拍输出寄存器（CSR 写地址仅保留 12 位有效宽度）
            logic [2:0]                  wb_src_sel_ff;
            logic [`REG_DATA_WIDTH-1:0]  lsu_wdata_ff;
            logic [`REG_DATA_WIDTH-1:0]  mul_fifo_wdata_ff;
            logic [`REG_DATA_WIDTH-1:0]  alu_fifo_wdata_ff;
            logic [`REG_DATA_WIDTH-1:0]  mul_wdata_ff;
            logic [`REG_DATA_WIDTH-1:0]  div_wdata_ff;
            logic [`REG_DATA_WIDTH-1:0]  alu_wdata_ff;
            logic [`REG_DATA_WIDTH-1:0]  csr_reg_wdata_ff;
            logic [ `REG_ADDR_WIDTH-1:0] reg_waddr_ff;
            logic [`COMMIT_ID_WIDTH-1:0] commit_id_ff;
            logic                        reg_we_ff;
            logic                        commit_valid_ff;
            logic [`REG_DATA_WIDTH-1:0]  reg_wdata_mux;
            logic                        csr_we_ff;
            logic [`REG_DATA_WIDTH-1:0]  csr_wdata_ff;
            logic [11:0]                 csr_waddr_ff;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    reg_we_ff       <= 1'b0;
                    commit_valid_ff <= 1'b0;
                    csr_we_ff       <= 1'b0;
                    wb_src_sel_ff   <= WB_SRC_NONE;
                end else begin
                    reg_we_ff       <= reg_we_r;
                    commit_valid_ff <= commit_valid_sel;
                    csr_we_ff       <= csr_reg_active ? (csr_en && csr_we_i) : csr_we_i;
                    wb_src_sel_ff   <= wb_src_sel_r;
                end
            end

            if (PIPELINE_STAGES == 5) begin : gen_p5_lsu_wdata_dinput
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        lsu_wdata_ff <= {`REG_DATA_WIDTH{1'b0}};
                    end else begin
                        lsu_wdata_ff <= lsu_reg_wdata_i;
                    end
                end
            end else begin : gen_standard_lsu_wdata
                always_ff @(posedge clk) begin
                    lsu_wdata_ff <= lsu_reg_wdata_i;
                end
            end

            always_ff @(posedge clk) begin
                mul_fifo_wdata_ff <= mul_fifo_wdata;
                alu_fifo_wdata_ff <= alu_fifo_wdata;
                mul_wdata_ff      <= mul_reg_wdata_i;
                div_wdata_ff      <= div_reg_wdata_i;
                alu_wdata_ff      <= alu_reg_wdata_i;
                csr_reg_wdata_ff  <= csr_reg_wdata_i;
                reg_waddr_ff      <= reg_waddr_r;
                commit_id_ff      <= commit_id_r;
                csr_wdata_ff      <= csr_wdata_i;
                csr_waddr_ff      <= csr_waddr_i[11:0];
            end

            // 打拍后 8:1 写回数据选择
            always_comb begin
                unique case (wb_src_sel_ff)
                    WB_SRC_LSU:      reg_wdata_mux = lsu_wdata_ff;
                    WB_SRC_MUL_FIFO: reg_wdata_mux = mul_fifo_wdata_ff;
                    WB_SRC_ALU_FIFO: reg_wdata_mux = alu_fifo_wdata_ff;
                    WB_SRC_MUL:      reg_wdata_mux = mul_wdata_ff;
                    WB_SRC_DIV:      reg_wdata_mux = div_wdata_ff;
                    WB_SRC_ALU:      reg_wdata_mux = alu_wdata_ff;
                    WB_SRC_CSR:      reg_wdata_mux = csr_reg_wdata_ff;
                    default:         reg_wdata_mux = `ZeroWord;
                endcase
            end

            assign reg_we_o                                = reg_we_ff;
            assign reg_wdata_o                             = reg_wdata_mux;
            assign reg_waddr_o                             = reg_waddr_ff;
            assign reg_wdata_src_sel_o                     = wb_src_sel_ff;
            assign reg_wdata_candidates_o[WB_SRC_NONE]     = `ZeroWord;
            assign reg_wdata_candidates_o[WB_SRC_LSU]      = lsu_wdata_ff;
            assign reg_wdata_candidates_o[WB_SRC_MUL_FIFO] = mul_fifo_wdata_ff;
            assign reg_wdata_candidates_o[WB_SRC_ALU_FIFO] = alu_fifo_wdata_ff;
            assign reg_wdata_candidates_o[WB_SRC_MUL]      = mul_wdata_ff;
            assign reg_wdata_candidates_o[WB_SRC_DIV]      = div_wdata_ff;
            assign reg_wdata_candidates_o[WB_SRC_ALU]      = alu_wdata_ff;
            assign reg_wdata_candidates_o[WB_SRC_CSR]      = csr_reg_wdata_ff;

            assign csr_we_o       = csr_we_ff;
            assign csr_wdata_o    = csr_wdata_ff;
            assign csr_waddr_o    = {{(`BUS_ADDR_WIDTH-12){1'b0}}, csr_waddr_ff};
            assign commit_valid_o = commit_valid_ff;
            assign commit_id_o    = commit_id_ff;
        end
    endgenerate

endmodule
