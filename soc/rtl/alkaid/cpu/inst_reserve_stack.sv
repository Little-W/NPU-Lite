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

// 指令保留栈（IRS）模块
// 功能：在 ID 级发生停顿时缓存来自 IF/ID 的指令码、PC 与分支预测元数据，空闲时直通旁路，
//       冲刷时清空旧取指项。按 FIFO_DEPTH 提供深度 1（P3 单项暂存）、深度 2、深度 3（P4/P5 环形）
//       及通用深度四种实现，并裁剪恒零 PC 低位以节省寄存器与分布式 RAM 位宽。
module inst_reserve_stack #(
    parameter int FIFO_DEPTH          = 4,    // 保留栈深度（P3=1，P4/P5=3）
    parameter bit ENABLE_C            = 1'b0, // 使能 RVC 压缩指令（影响 PC 最低位裁剪与长度位）
    parameter bit ENABLE_BPU_ENHANCED = 1'b0  // 使能增强分支预测器元数据存储
) (
    input  wire                        clk,
    input  wire                        rst_n,

    // 保留栈停顿、推入与冲刷控制接口
    input  wire                        push_req_i,       // 请求暂存当前输入指令
    input  wire                        fifo_stall_i,     // 下游停顿信号
    input  wire                        fifo_flush_i,     // 流水线冲刷信号
    output wire                        fifo_full_o,      // 保留栈满背压信号

    // 来自 IF/ID 打拍级的输入载荷
    input  wire [`INST_DATA_WIDTH-1:0] inst_i,           // 指令码
    input  wire [`INST_ADDR_WIDTH-1:0] inst_addr_i,      // 指令地址
    input  wire                        inst_len_2_i,     // 压缩指令标志
    input  wire                        pred_taken_i,     // 预测跳转标志
    input  wire                        is_pred_branch_i, // 预测条件分支标志
    input  wire                        is_pred_jalr_i,   // 预测 JALR 标志
    input  wire [`INST_ADDR_WIDTH-1:0] pred_target_i,    // 预测目标地址
    input  wire                        inst_valid_i,     // 指令有效标志

    // 输出到译码器与 ID/EX 级的载荷
    output wire [`INST_DATA_WIDTH-1:0] inst_o,           // 指令码输出
    output wire [`INST_ADDR_WIDTH-1:0] inst_addr_o,      // 指令地址输出
    output wire                        inst_len_2_o,     // 压缩指令标志输出
    output wire                        pred_taken_o,     // 预测跳转标志输出
    output wire                        is_pred_branch_o, // 预测条件分支标志输出
    output wire                        is_pred_jalr_o,   // 预测 JALR 标志输出
    output wire [`INST_ADDR_WIDTH-1:0] pred_target_o,    // 预测目标地址输出
    output wire                        inst_valid_o      // 指令有效输出
);

    // 裁剪恒零地址低位：定宽模式 PC[1:0] 恒为 0，RVC 模式 PC[0] 恒为 0；预测目标位 0 恒为 0
    localparam int PC_LSB           = ENABLE_C ? 1 : 2;
    localparam int PC_STORE_WIDTH   = `INST_ADDR_WIDTH - PC_LSB;
    localparam int PRED_LSB         = 1;
    localparam int PRED_STORE_WIDTH = `INST_ADDR_WIDTH - PRED_LSB;

    generate
        if (FIFO_DEPTH == 1) begin : gen_depth1_skid
            // P3 专用深度 1 单项暂存器：空闲时直通旁路，阻塞时锁存 1 条指令并产生背压
            logic                        skid_valid_q;
            logic [`INST_DATA_WIDTH-1:0] skid_inst_q;
            logic [PC_STORE_WIDTH-1:0]   skid_inst_addr_q;
            logic                        skid_is_pred_branch_q;
            logic                        skid_is_pred_jalr_q;
            logic [PRED_STORE_WIDTH-1:0] skid_pred_target_q;

            logic skid_can_drain;
            logic skid_capture_i;

            assign skid_can_drain   = !fifo_stall_i;
            assign skid_capture_i   = inst_valid_i && (skid_valid_q ? skid_can_drain : !skid_can_drain);

            assign fifo_full_o      = skid_valid_q && !skid_can_drain;
            assign inst_o           = skid_valid_q ? skid_inst_q : inst_i;
            assign inst_addr_o      = skid_valid_q ? {skid_inst_addr_q, {PC_LSB{1'b0}}} : inst_addr_i;
            assign is_pred_branch_o = skid_valid_q ? skid_is_pred_branch_q : is_pred_branch_i;
            assign is_pred_jalr_o   = skid_valid_q ? skid_is_pred_jalr_q : is_pred_jalr_i;
            assign pred_target_o    = skid_valid_q ? {skid_pred_target_q, {PRED_LSB{1'b0}}} : pred_target_i;
            assign inst_valid_o     = skid_valid_q ? 1'b1 : inst_valid_i;

            // RVC 压缩指令长度位按参数隔离
            if (ENABLE_C) begin : gen_depth1_c_meta
                logic skid_inst_len_2_q;
                always_ff @(posedge clk) begin
                    if (!fifo_flush_i && skid_capture_i) begin
                        skid_inst_len_2_q <= inst_len_2_i;
                    end
                end
                assign inst_len_2_o = skid_valid_q ? skid_inst_len_2_q : inst_len_2_i;
            end else begin : gen_depth1_no_c_meta
                assign inst_len_2_o = 1'b0;
            end

            // 增强 BPU 元数据按参数隔离
            if (ENABLE_BPU_ENHANCED) begin : gen_depth1_enhanced_meta
                logic skid_pred_taken_q;
                always_ff @(posedge clk) begin
                    if (!fifo_flush_i && skid_capture_i) begin
                        skid_pred_taken_q <= pred_taken_i;
                    end
                end
                assign pred_taken_o = skid_valid_q ? skid_pred_taken_q : pred_taken_i;
            end else begin : gen_depth1_no_enhanced_meta
                assign pred_taken_o = 1'b0;
            end

            // 有效位状态机与数据载荷打拍（仅有效位需要异步复位）
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    skid_valid_q <= 1'b0;
                end else if (fifo_flush_i) begin
                    skid_valid_q <= 1'b0;
                end else if (skid_capture_i) begin
                    skid_valid_q <= 1'b1;
                end else if (skid_valid_q && skid_can_drain) begin
                    skid_valid_q <= 1'b0;
                end
            end

            always_ff @(posedge clk) begin
                if (!fifo_flush_i && skid_capture_i) begin
                    skid_inst_q           <= inst_i;
                    skid_inst_addr_q      <= inst_addr_i[`INST_ADDR_WIDTH-1:PC_LSB];
                    skid_is_pred_branch_q <= is_pred_branch_i;
                    skid_is_pred_jalr_q   <= is_pred_jalr_i;
                    skid_pred_target_q    <= pred_target_i[`INST_ADDR_WIDTH-1:PRED_LSB];
                end
            end
        end else if (FIFO_DEPTH == 2) begin : gen_depth2
            // 深度 2 专用双槽 FIFO
            typedef struct packed {
                logic [`INST_DATA_WIDTH-1:0] inst;
                logic [PC_STORE_WIDTH-1:0]   inst_addr;
                logic                        inst_len_2;
                logic                        is_pred_branch;
                logic                        is_pred_jalr;
                logic [PRED_STORE_WIDTH-1:0] pred_target;
            } fifo_data_t;

            localparam int FIFO_DATA_WIDTH = $bits(fifo_data_t);

            logic [1:0] fifo_count;
            logic       wr_ptr;
            logic       rd_ptr;
            logic       fifo_full_r;
            logic [FIFO_DATA_WIDTH-1:0] fifo_mem [0:1];

            logic       fifo_empty;
            logic       fifo_full;
            logic       push_en;
            logic       pop_en;
            logic       push_do;
            logic [1:0] fifo_op;

            assign fifo_empty = (fifo_count == 2'd0);
            assign fifo_full  = (fifo_count == 2'd2);
            assign push_en    = inst_valid_i && (push_req_i || !fifo_empty);
            assign pop_en     = !fifo_empty && !fifo_stall_i;
            assign push_do    = push_en && !fifo_full;
            assign fifo_op    = {push_do, pop_en};

            fifo_data_t input_data;
            assign input_data.inst           = inst_i;
            assign input_data.inst_addr      = inst_addr_i[`INST_ADDR_WIDTH-1:PC_LSB];
            assign input_data.is_pred_branch = is_pred_branch_i;
            assign input_data.is_pred_jalr   = is_pred_jalr_i;
            assign input_data.pred_target    = pred_target_i[`INST_ADDR_WIDTH-1:PRED_LSB];

            fifo_data_t output_data;
            assign output_data = fifo_empty ? input_data : fifo_data_t'(fifo_mem[rd_ptr]);

            assign inst_o           = output_data.inst;
            assign inst_addr_o      = {output_data.inst_addr, {PC_LSB{1'b0}}};
            assign is_pred_branch_o = output_data.is_pred_branch;
            assign is_pred_jalr_o   = output_data.is_pred_jalr;
            assign pred_target_o    = {output_data.pred_target, {PRED_LSB{1'b0}}};
            assign inst_valid_o     = fifo_empty ? inst_valid_i : 1'b1;
            assign fifo_full_o      = fifo_full_r;

            if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_meta
                logic meta_pred_taken [0:1];

                always_ff @(posedge clk) begin
                    if (push_do) begin
                        meta_pred_taken[wr_ptr] <= pred_taken_i;
                    end
                end

                assign pred_taken_o = fifo_empty ? pred_taken_i : meta_pred_taken[rd_ptr];
            end else begin : gen_no_enhanced_meta
                assign pred_taken_o = 1'b0;
            end

            if (ENABLE_C) begin : gen_c_len
                assign input_data.inst_len_2 = inst_len_2_i;
                assign inst_len_2_o          = output_data.inst_len_2;
            end else begin : gen_no_c_len
                assign input_data.inst_len_2 = 1'b0;
                assign inst_len_2_o          = 1'b0;
            end

            always_ff @(posedge clk) begin
                if (push_do) begin
                    fifo_mem[wr_ptr] <= input_data;
                end
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    fifo_count  <= 2'd0;
                    wr_ptr      <= 1'b0;
                    rd_ptr      <= 1'b0;
                    fifo_full_r <= 1'b0;
                end else if (fifo_flush_i) begin
                    fifo_count  <= 2'd0;
                    wr_ptr      <= 1'b0;
                    rd_ptr      <= 1'b0;
                    fifo_full_r <= 1'b0;
                end else begin
                    case (fifo_op)
                        2'b10: begin
                            wr_ptr      <= ~wr_ptr;
                            fifo_count  <= fifo_count + 2'd1;
                            fifo_full_r <= ((fifo_count + 2'd1) == 2'd2);
                        end
                        2'b01: begin
                            rd_ptr      <= ~rd_ptr;
                            fifo_count  <= fifo_count - 2'd1;
                            fifo_full_r <= 1'b0;
                        end
                        2'b11: begin
                            wr_ptr      <= ~wr_ptr;
                            rd_ptr      <= ~rd_ptr;
                            fifo_full_r <= fifo_full;
                        end
                        default: begin
                            fifo_full_r <= fifo_full;
                        end
                    endcase
                end
            end
        end else if (FIFO_DEPTH == 3) begin : gen_depth3_ring
            // P4/P5 专用深度 3 环形 FIFO：指令与侧带元数据分体存储，减少分布式 RAM 端口复制
            localparam int SIDEBAND_BASE_WIDTH        = PC_STORE_WIDTH + 2 + PRED_STORE_WIDTH;
            localparam int SIDEBAND_LEN_WIDTH         = ENABLE_C ? 1 : 0;
            localparam int SIDEBAND_ENH_WIDTH         = ENABLE_BPU_ENHANCED ? 1 : 0;
            localparam int SIDEBAND_WIDTH             = SIDEBAND_BASE_WIDTH + SIDEBAND_LEN_WIDTH + SIDEBAND_ENH_WIDTH;
            localparam int SIDEBAND_PRED_TARGET_LSB   = 0;
            localparam int SIDEBAND_IS_PRED_JALR_BIT  = PRED_STORE_WIDTH;
            localparam int SIDEBAND_IS_PRED_BRANCH_BIT = SIDEBAND_IS_PRED_JALR_BIT + 1;
            localparam int SIDEBAND_INST_ADDR_LSB     = SIDEBAND_IS_PRED_BRANCH_BIT + 1;
            localparam int SIDEBAND_INST_LEN_2_BIT    = SIDEBAND_BASE_WIDTH;
            localparam int SIDEBAND_ENH_LSB           = SIDEBAND_BASE_WIDTH + SIDEBAND_LEN_WIDTH;

            logic [1:0] fifo_count;
            logic [1:0] wr_ptr;
            logic [1:0] rd_ptr;
            logic       flush_pending_q;
            logic [1:0] inst_rd_ptr;

            logic [`INST_DATA_WIDTH-1:0] fifo_inst_mem [0:2];
            logic [SIDEBAND_WIDTH-1:0]   fifo_sideband_mem [0:2];

            function automatic logic [1:0] ptr_inc3(input logic [1:0] ptr);
                ptr_inc3 = (ptr == 2'd2) ? 2'd0 : (ptr + 2'd1);
            endfunction

            logic fifo_empty;
            logic fifo_full;
            logic push_en;
            logic push_do;
            logic fifo_mem_wr_en;

            assign fifo_empty     = flush_pending_q || (fifo_count == 2'd0);
            assign fifo_full      = !flush_pending_q && (fifo_count == 2'd3);
            assign push_en        = inst_valid_i && (push_req_i || !fifo_empty);
            assign push_do        = push_en && !fifo_full;
            assign fifo_mem_wr_en = inst_valid_i && !fifo_full;

            logic [SIDEBAND_WIDTH-1:0] input_sideband;
            logic [SIDEBAND_WIDTH-1:0] fifo_sideband_data;

            assign input_sideband[SIDEBAND_PRED_TARGET_LSB +: PRED_STORE_WIDTH] =
                pred_target_i[`INST_ADDR_WIDTH-1:PRED_LSB];
            assign input_sideband[SIDEBAND_IS_PRED_JALR_BIT]   = is_pred_jalr_i;
            assign input_sideband[SIDEBAND_IS_PRED_BRANCH_BIT] = is_pred_branch_i;
            assign input_sideband[SIDEBAND_INST_ADDR_LSB +: PC_STORE_WIDTH] =
                inst_addr_i[`INST_ADDR_WIDTH-1:PC_LSB];

            assign fifo_sideband_data = fifo_sideband_mem[rd_ptr];

            assign inst_o = fifo_empty ? inst_i : fifo_inst_mem[inst_rd_ptr];
            assign inst_addr_o = fifo_empty ? inst_addr_i :
                {fifo_sideband_data[SIDEBAND_INST_ADDR_LSB +: PC_STORE_WIDTH], {PC_LSB{1'b0}}};
            assign is_pred_branch_o = fifo_empty ? is_pred_branch_i :
                fifo_sideband_data[SIDEBAND_IS_PRED_BRANCH_BIT];
            assign is_pred_jalr_o = fifo_empty ? is_pred_jalr_i :
                fifo_sideband_data[SIDEBAND_IS_PRED_JALR_BIT];
            assign pred_target_o = fifo_empty ? pred_target_i :
                {fifo_sideband_data[SIDEBAND_PRED_TARGET_LSB +: PRED_STORE_WIDTH], {PRED_LSB{1'b0}}};

            if (ENABLE_C) begin : gen_depth3_c_meta
                assign input_sideband[SIDEBAND_INST_LEN_2_BIT] = inst_len_2_i;
                assign inst_len_2_o = fifo_empty ? inst_len_2_i :
                    fifo_sideband_data[SIDEBAND_INST_LEN_2_BIT];
            end else begin : gen_depth3_no_c_meta
                assign inst_len_2_o = 1'b0;
            end

            if (ENABLE_BPU_ENHANCED) begin : gen_depth3_enhanced_meta
                assign input_sideband[SIDEBAND_ENH_LSB] = pred_taken_i;
                assign pred_taken_o = fifo_empty ? pred_taken_i :
                    fifo_sideband_data[SIDEBAND_ENH_LSB];
            end else begin : gen_depth3_no_enhanced_meta
                assign pred_taken_o = 1'b0;
            end

            assign inst_valid_o = fifo_empty ? inst_valid_i : 1'b1;
            assign fifo_full_o  = fifo_full;

            always_ff @(posedge clk) begin
                if (fifo_mem_wr_en) begin
                    fifo_inst_mem[wr_ptr]     <= inst_i;
                    fifo_sideband_mem[wr_ptr] <= input_sideband;
                end
            end

            // 空态输出走直通旁路，读指针在空态无条件对齐 wr_ptr（消除 inst_valid_i/push_req_i 依赖），
            // 并以显式下一拍数据直驱触发器 D 端，将 fifo_stall_i 到读指针与计数的组合深度压缩为单级 LUT
            logic [1:0] rd_ptr_nxt;
            logic [1:0] inst_rd_ptr_nxt;
            logic [1:0] fifo_count_nxt;

            assign rd_ptr_nxt      = fifo_empty ? wr_ptr : (fifo_stall_i ? rd_ptr : ptr_inc3(rd_ptr));
            assign inst_rd_ptr_nxt = fifo_empty ? wr_ptr : (fifo_stall_i ? inst_rd_ptr : ptr_inc3(inst_rd_ptr));

            always_comb begin
                if (fifo_empty) begin
                    fifo_count_nxt = (inst_valid_i && push_req_i) ? 2'd1 : 2'd0;
                end else if (fifo_full) begin
                    fifo_count_nxt = fifo_stall_i ? 2'd3 : 2'd2;
                end else if (inst_valid_i && fifo_stall_i) begin
                    fifo_count_nxt = fifo_count + 2'd1;
                end else if (!inst_valid_i && !fifo_stall_i) begin
                    fifo_count_nxt = fifo_count - 2'd1;
                end else begin
                    fifo_count_nxt = fifo_count;
                end
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    wr_ptr <= 2'd0;
                    rd_ptr <= 2'd0;
                end else begin
                    if (push_do) begin
                        wr_ptr <= ptr_inc3(wr_ptr);
                    end
                    rd_ptr <= rd_ptr_nxt;
                end
            end

            always_ff @(posedge clk) begin
                inst_rd_ptr <= inst_rd_ptr_nxt;
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    flush_pending_q <= 1'b0;
                end else begin
                    flush_pending_q <= fifo_flush_i;
                end
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    fifo_count <= 2'd0;
                end else begin
                    fifo_count <= fifo_count_nxt;
                end
            end
        end else begin : gen_generic
            // 通用深度环形 FIFO 实现
            localparam int PTR_WIDTH   = (FIFO_DEPTH <= 1) ? 1 : $clog2(FIFO_DEPTH);
            localparam int COUNT_WIDTH = $clog2(FIFO_DEPTH) + 1;

            logic [COUNT_WIDTH-1:0] fifo_count;
            logic [PTR_WIDTH-1:0]   wr_ptr;
            logic [PTR_WIDTH-1:0]   rd_ptr;
            logic                   fifo_full_r;

            logic       fifo_empty;
            logic       fifo_full;
            logic       push_en;
            logic       pop_en;
            logic       push_do;
            logic [1:0] fifo_op;

            assign fifo_empty = (fifo_count == {COUNT_WIDTH{1'b0}});
            assign fifo_full  = (fifo_count == COUNT_WIDTH'(FIFO_DEPTH));
            assign push_en    = inst_valid_i && (push_req_i || !fifo_empty);
            assign pop_en     = !fifo_empty && !fifo_stall_i;
            assign push_do    = push_en && !fifo_full;
            assign fifo_op    = {push_do, pop_en};

            typedef struct packed {
                logic [`INST_DATA_WIDTH-1:0] inst;
                logic [PC_STORE_WIDTH-1:0]   inst_addr;
                logic                        inst_len_2;
                logic                        is_pred_branch;
                logic                        is_pred_jalr;
                logic [PRED_STORE_WIDTH-1:0] pred_target;
            } fifo_data_t;

            fifo_data_t fifo_mem [0:FIFO_DEPTH-1];

            function automatic logic [PTR_WIDTH-1:0] ptr_inc(input logic [PTR_WIDTH-1:0] ptr);
                if (FIFO_DEPTH <= 1) begin
                    ptr_inc = {PTR_WIDTH{1'b0}};
                end else if ((FIFO_DEPTH & (FIFO_DEPTH - 1)) == 0) begin
                    ptr_inc = ptr + {{(PTR_WIDTH-1){1'b0}}, 1'b1};
                end else begin
                    ptr_inc = (ptr == PTR_WIDTH'(FIFO_DEPTH - 1)) ?
                              {PTR_WIDTH{1'b0}} :
                              (ptr + {{(PTR_WIDTH-1){1'b0}}, 1'b1});
                end
            endfunction

            fifo_data_t input_data;
            fifo_data_t output_data;

            assign input_data.inst           = inst_i;
            assign input_data.inst_addr      = inst_addr_i[`INST_ADDR_WIDTH-1:PC_LSB];
            assign input_data.is_pred_branch = is_pred_branch_i;
            assign input_data.is_pred_jalr   = is_pred_jalr_i;
            assign input_data.pred_target    = pred_target_i[`INST_ADDR_WIDTH-1:PRED_LSB];

            assign output_data      = fifo_empty ? input_data : fifo_mem[rd_ptr];
            assign inst_o           = output_data.inst;
            assign inst_addr_o      = {output_data.inst_addr, {PC_LSB{1'b0}}};
            assign is_pred_branch_o = output_data.is_pred_branch;
            assign is_pred_jalr_o   = output_data.is_pred_jalr;
            assign pred_target_o    = {output_data.pred_target, {PRED_LSB{1'b0}}};
            assign inst_valid_o     = fifo_empty ? inst_valid_i : 1'b1;
            assign fifo_full_o      = fifo_full_r;

            if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_meta
                logic meta_pred_taken [0:FIFO_DEPTH-1];

                always_ff @(posedge clk) begin
                    if (fifo_op[1]) begin
                        meta_pred_taken[wr_ptr] <= pred_taken_i;
                    end
                end

                assign pred_taken_o = fifo_empty ? pred_taken_i : meta_pred_taken[rd_ptr];
            end else begin : gen_no_enhanced_meta
                assign pred_taken_o = 1'b0;
            end

            if (ENABLE_C) begin : gen_c_len
                assign input_data.inst_len_2 = inst_len_2_i;
                assign inst_len_2_o          = output_data.inst_len_2;
            end else begin : gen_no_c_len
                assign input_data.inst_len_2 = 1'b0;
                assign inst_len_2_o          = 1'b0;
            end

            for (genvar fifo_mem_i = 0; fifo_mem_i < FIFO_DEPTH; fifo_mem_i = fifo_mem_i + 1) begin : gen_fifo_mem_regs
                localparam logic [PTR_WIDTH-1:0] FIFO_MEM_IDX = PTR_WIDTH'(fifo_mem_i);
                always_ff @(posedge clk) begin
                    if (fifo_op[1] && (wr_ptr == FIFO_MEM_IDX)) begin
                        fifo_mem[fifo_mem_i] <= input_data;
                    end
                end
            end

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    fifo_count  <= {COUNT_WIDTH{1'b0}};
                    wr_ptr      <= {PTR_WIDTH{1'b0}};
                    rd_ptr      <= {PTR_WIDTH{1'b0}};
                    fifo_full_r <= 1'b0;
                end else if (fifo_flush_i) begin
                    fifo_count  <= {COUNT_WIDTH{1'b0}};
                    wr_ptr      <= {PTR_WIDTH{1'b0}};
                    rd_ptr      <= {PTR_WIDTH{1'b0}};
                    fifo_full_r <= 1'b0;
                end else begin
                    case (fifo_op)
                        2'b10: begin
                            wr_ptr      <= ptr_inc(wr_ptr);
                            fifo_count  <= fifo_count + {{(COUNT_WIDTH-1){1'b0}}, 1'b1};
                            fifo_full_r <= ((fifo_count + {{(COUNT_WIDTH-1){1'b0}}, 1'b1}) == COUNT_WIDTH'(FIFO_DEPTH));
                        end
                        2'b01: begin
                            rd_ptr      <= ptr_inc(rd_ptr);
                            fifo_count  <= fifo_count - {{(COUNT_WIDTH-1){1'b0}}, 1'b1};
                            fifo_full_r <= 1'b0;
                        end
                        2'b11: begin
                            wr_ptr      <= ptr_inc(wr_ptr);
                            rd_ptr      <= ptr_inc(rd_ptr);
                            fifo_full_r <= fifo_full;
                        end
                        default: begin
                            fifo_full_r <= fifo_full;
                        end
                    endcase
                end
            end
        end
    endgenerate

endmodule
