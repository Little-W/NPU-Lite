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

// IFU AXI4-Full 取指主机模块
// 功能：
//   1. 支持最多 2 笔在途（outstanding）AXI 读请求与 2 项指令响应缓存；
//   2. 通过批次号（arid_reg / live_arid）和单拍延迟清理标志（fifo_cleanup_pending_q）
//      过滤跳转冲刷后仍返回的旧路径 AXI 响应，避免跳转控制进入宽 FIFO 写使能关键路径；
//   3. 将原独立维护的 2 项地址 FIFO 与 2 项指令地址 FIFO 合并为统一 4 项 pc_ring，
//      同时按参数隔离定宽遗留 BPU 所需的直接目标预计算与 JALR 命中元数据。
module ifu_axi_master #(
    parameter int ID_WIDTH             = 2,    // AXI 事务 ID 位宽（兼作请求批次号）
    parameter int C_M_AXI_ADDR_WIDTH   = 32,   // AXI 地址总线位宽
    parameter int C_M_AXI_DATA_WIDTH   = 32,   // AXI 数据总线位宽
    parameter bit ENABLE_C             = 1'b0, // 使能 RVC 压缩指令（影响 PC 最低有效位裁剪）
    parameter bit ENABLE_DIRECT_TARGET = 1'b1, // 使能响应侧直接跳转目标预计算与缓存
    parameter bit ENABLE_JALR_META     = 1'b1  // 使能地址环低位复用保存 JALR 命中元数据
) (
    // 时钟与异步低有效复位
    input  wire                        clk,
    input  wire                        rst_n,

    // 流水线控制输入与错误状态输出
    input  wire                        stall_axi_i,        // 下游停顿或阻塞取指标志
    input  wire                        jump_flag_i,        // 跳转冲刷标志（推进批次号）
    input  wire [`INST_ADDR_WIDTH-1:0] pc_i,               // 当前取指 PC
    output wire                        read_resp_error_o,  // 粘滞 AXI 读响应错误标志

    // 指令输出与背压接口
    output wire [`INST_DATA_WIDTH-1:0] inst_data_o,        // 取出的 32 位指令字
    output wire [`INST_ADDR_WIDTH-1:0] inst_addr_o,        // 对应指令 PC
    output wire [`INST_ADDR_WIDTH-1:0] direct_target_o,    // 预计算的直接跳转/分支目标地址
    input  wire                        jalr_request_hit_i, // 请求拍的 JALR 预测命中标志
    output wire                        jalr_hit_meta_o,    // 随指令返回的 JALR 命中标志
    output wire                        inst_valid_o,       // 输出指令有效标志
    output wire                        pc_stall_o,         // 反馈给 IFetch 的 PC 停顿信号

    // 同步给分支预测器本地元数据 FIFO 的指针与状态信号
    output wire                        meta_addr_push_o,
    output wire                        meta_addr_push_ptr_o,
    output wire                        meta_addr_rd_ptr_o,
    output wire                        meta_inst_push_o,
    output wire                        meta_inst_wr_ptr_o,
    output wire                        meta_inst_rd_ptr_o,
    output wire                        meta_inst_fifo_empty_o,

    // AXI4-Full 读地址通道
    output wire [ID_WIDTH-1:0]           M_AXI_ARID,
    output wire [C_M_AXI_ADDR_WIDTH-1:0] M_AXI_ARADDR,
    output wire [7:0]                    M_AXI_ARLEN,
    output wire [2:0]                    M_AXI_ARSIZE,
    output wire [1:0]                    M_AXI_ARBURST,
    output wire                          M_AXI_ARLOCK,
    output wire [3:0]                    M_AXI_ARCACHE,
    output wire [2:0]                    M_AXI_ARPROT,
    output wire [3:0]                    M_AXI_ARQOS,
    output wire                          M_AXI_ARVALID,
    input  wire                          M_AXI_ARREADY,

    // AXI4-Full 读数据通道
    input  wire [ID_WIDTH-1:0]           M_AXI_RID,
    input  wire [C_M_AXI_DATA_WIDTH-1:0] M_AXI_RDATA,
    input  wire [1:0]                    M_AXI_RRESP,
    input  wire                          M_AXI_RLAST,
    input  wire                          M_AXI_RVALID,
    output wire                          M_AXI_RREADY
);

    // 内部深度与位宽派生参数
    localparam int ADDR_FIFO_DEPTH    = 2;
    localparam int INST_FIFO_DEPTH    = 2;
    localparam int REQ_ID_FIFO_DEPTH  = 2;
    localparam int PC_RING_DEPTH      = ADDR_FIFO_DEPTH + INST_FIFO_DEPTH; // 4 项合并地址环
    localparam int INSTS_PER_AXI_BEAT = C_M_AXI_DATA_WIDTH / `INST_DATA_WIDTH;
    localparam int AXI_ARSIZE_INT     = $clog2(C_M_AXI_DATA_WIDTH / 8);
    // 启用 JALR 元数据时保留完整 PC 位宽（位 0 存 JALR 命中）；否则裁剪恒零 PC 低位
    localparam int PC_RING_LSB        = ENABLE_JALR_META ? 0 : (ENABLE_C ? 1 : 2);
    localparam int PC_RING_WIDTH      = `INST_ADDR_WIDTH - PC_RING_LSB;

    // 内部状态寄存器
    logic                error_reg;
    logic [ID_WIDTH-1:0] arid_reg;
    logic                fifo_cleanup_pending_q;

    // 合并 4 项 PC 环形缓存（替代原 2 项 addr_fifo + 2 项 inst_fifo_addr）
    // 不变量：
    //   (ring_wr_ptr   - ring_resp_ptr) mod 4 == addr_fifo_count（在途 AXI 请求数，0..2）
    //   (ring_resp_ptr - ring_out_ptr)  mod 4 == inst_fifo_count（已缓存响应数，0..2）
    // 因此当 inst_fifo 为空时 ring_out_ptr == ring_resp_ptr，可直接读出当前响应 PC，无需输出 32 位选择器
    logic [PC_RING_WIDTH-1:0] pc_ring [0:PC_RING_DEPTH-1];
    logic [1:0]               ring_wr_ptr;
    logic [1:0]               ring_resp_ptr;
    logic [1:0]               ring_out_ptr;
    logic [1:0]               addr_fifo_count;

    // 2 项指令数据 FIFO（缓存下游 stall 期间到达的 AXI 指令字）
    logic [`INST_DATA_WIDTH-1:0] inst_fifo_data [0:INST_FIFO_DEPTH-1];
    logic                        inst_rd_ptr;
    logic                        inst_wr_ptr;
    logic [1:0]                  inst_fifo_count;

    // 2 项在途请求批次 ID FIFO（按 AXI 握手顺序退休旧批次响应）
    logic [ID_WIDTH-1:0] req_id_fifo_0_q;
    logic [ID_WIDTH-1:0] req_id_fifo_1_q;
    logic [ID_WIDTH-1:0] req_id_fifo_top;
    logic                req_id_rd_ptr;
    logic                req_id_wr_ptr;
    logic [1:0]          req_id_fifo_count;

    // 经单拍延迟清理屏蔽后的实时指针与计数
    logic [1:0] ring_wr_ptr_live;
    logic [1:0] ring_resp_ptr_live;
    logic [1:0] ring_out_ptr_live;
    logic [1:0] addr_fifo_count_live;
    logic       inst_rd_ptr_live;
    logic       inst_wr_ptr_live;
    logic [1:0] inst_fifo_count_live;

    assign ring_wr_ptr_live     = fifo_cleanup_pending_q ? 2'd0 : ring_wr_ptr;
    assign ring_resp_ptr_live   = fifo_cleanup_pending_q ? 2'd0 : ring_resp_ptr;
    assign ring_out_ptr_live    = fifo_cleanup_pending_q ? 2'd0 : ring_out_ptr;
    assign addr_fifo_count_live = fifo_cleanup_pending_q ? 2'd0 : addr_fifo_count;
    assign inst_rd_ptr_live     = fifo_cleanup_pending_q ? 1'b0 : inst_rd_ptr;
    assign inst_wr_ptr_live     = fifo_cleanup_pending_q ? 1'b0 : inst_wr_ptr;
    assign inst_fifo_count_live = fifo_cleanup_pending_q ? 2'd0 : inst_fifo_count;

    // 各 FIFO 空/满状态
    logic addr_fifo_empty;
    logic addr_fifo_full;
    logic inst_fifo_empty;
    logic inst_fifo_full;
    logic req_id_fifo_empty;
    logic req_id_fifo_full;

    assign addr_fifo_empty   = (addr_fifo_count_live == 2'd0);
    assign addr_fifo_full    = (addr_fifo_count_live == 2'd2);
    assign inst_fifo_empty   = (inst_fifo_count_live == 2'd0);
    assign inst_fifo_full    = (inst_fifo_count_live == 2'd2);
    assign req_id_fifo_empty = (req_id_fifo_count == 2'd0);
    assign req_id_fifo_full  = (req_id_fifo_count == 2'd2);
    assign req_id_fifo_top   = req_id_rd_ptr ? req_id_fifo_1_q : req_id_fifo_0_q;

    // AXI 响应握手与批次过滤
    logic                resp_accept;
    logic                read_hsked;
    logic [ID_WIDTH-1:0] live_arid;
    logic                resp_batch_match;
    logic                valid_resp;

    assign resp_accept      = M_AXI_RVALID && M_AXI_RREADY;
    assign read_hsked       = resp_accept && !M_AXI_RRESP[1];
    assign live_arid        = arid_reg + {{(ID_WIDTH-1){1'b0}}, fifo_cleanup_pending_q};
    assign resp_batch_match = !req_id_fifo_empty &&
                              (req_id_fifo_top == M_AXI_RID) &&
                              (M_AXI_RID == live_arid);
    assign valid_resp       = read_hsked && resp_batch_match;

    // 合并地址环写入值与读出值重构
    logic [PC_RING_WIDTH-1:0]   pc_ring_wr_entry;
    logic [PC_RING_WIDTH-1:0]   pc_ring_out_entry;
    logic [`INST_ADDR_WIDTH-1:0] out_addr_full;
    logic                        out_jalr_meta;

    assign pc_ring_out_entry = pc_ring[ring_out_ptr_live];

    generate
        if (ENABLE_JALR_META) begin : gen_pc_ring_with_jalr_meta
            assign pc_ring_wr_entry = {M_AXI_ARADDR[`INST_ADDR_WIDTH-1:1], jalr_request_hit_i};
            assign out_addr_full    = {pc_ring_out_entry[`INST_ADDR_WIDTH-1:1], 1'b0};
            assign out_jalr_meta    = pc_ring_out_entry[0];
        end else if (ENABLE_C) begin : gen_pc_ring_c_only
            assign pc_ring_wr_entry = M_AXI_ARADDR[`INST_ADDR_WIDTH-1:1];
            assign out_addr_full    = {pc_ring_out_entry, 1'b0};
            assign out_jalr_meta    = 1'b0;
        end else begin : gen_pc_ring_word_aligned
            // 定宽无 JALR 元数据模式：非对齐请求已被 IFU 阻塞，低 2 位恒为 2'b00
            assign pc_ring_wr_entry = M_AXI_ARADDR[`INST_ADDR_WIDTH-1:2];
            assign out_addr_full    = {pc_ring_out_entry, 2'b00};
            assign out_jalr_meta    = 1'b0;
        end
    endgenerate

    // 响应侧地址（仅在宽总线子字选择或定宽直接目标预计算启用时读取 pc_ring 第二个读端口）
    logic [`INST_ADDR_WIDTH-1:0] resp_addr;
    generate
        if ((INSTS_PER_AXI_BEAT > 1) || ENABLE_DIRECT_TARGET) begin : gen_resp_addr_port
            logic [PC_RING_WIDTH-1:0] pc_ring_resp_entry;
            assign pc_ring_resp_entry = pc_ring[ring_resp_ptr_live];
            if (ENABLE_JALR_META) begin : gen_resp_addr_jalr
                assign resp_addr = {pc_ring_resp_entry[`INST_ADDR_WIDTH-1:1], 1'b0};
            end else if (ENABLE_C) begin : gen_resp_addr_c
                assign resp_addr = {pc_ring_resp_entry, 1'b0};
            end else begin : gen_resp_addr_w
                assign resp_addr = {pc_ring_resp_entry, 2'b00};
            end
        end else begin : gen_no_resp_addr_port
            assign resp_addr = {`INST_ADDR_WIDTH{1'b0}};
        end
    endgenerate

    // 从 AXI 数据拍中提取 32 位指令字（支持 32 位与 64 位总线，无位宽截断告警）
    logic [`INST_DATA_WIDTH-1:0] selected_inst_data;
    generate
        if (INSTS_PER_AXI_BEAT > 1) begin : gen_wide_beat_pick
            localparam int BEAT_IDX_W = $clog2(INSTS_PER_AXI_BEAT);
            logic [BEAT_IDX_W-1:0] inst_beat_idx;
            assign inst_beat_idx      = resp_addr[2 +: BEAT_IDX_W];
            assign selected_inst_data = M_AXI_RDATA[inst_beat_idx * `INST_DATA_WIDTH +: `INST_DATA_WIDTH];
        end else begin : gen_narrow_beat_pick
            assign selected_inst_data = M_AXI_RDATA[`INST_DATA_WIDTH-1:0];
        end
    endgenerate

    // FIFO 入队/出队与背压控制信号
    logic       inst_fifo_pop_room;
    logic       inst_fifo_push_room;
    logic       ar_ready_for_req;
    logic       axi_ar_req;
    logic       push_addr_fifo;
    logic       pop_addr_fifo;
    logic [1:0] addr_fifo_op;
    logic       push_inst_fifo;
    logic       pop_inst_fifo;
    logic [1:0] inst_fifo_op;
    logic       push_req_id_fifo;
    logic       pop_req_id_fifo;
    logic [1:0] req_id_fifo_op;
    logic       ring_out_inc;

    assign inst_fifo_pop_room  = !inst_fifo_full || (!stall_axi_i && !inst_fifo_empty);
    assign inst_fifo_push_room = !inst_fifo_full;
    assign pc_stall_o          = (M_AXI_ARVALID && !M_AXI_ARREADY) || addr_fifo_full ||
                                 req_id_fifo_full || !inst_fifo_pop_room;

    assign ar_ready_for_req = !stall_axi_i && !addr_fifo_full && !req_id_fifo_full &&
                              inst_fifo_pop_room;
    assign axi_ar_req       = ar_ready_for_req;
    assign push_addr_fifo   = axi_ar_req && M_AXI_ARREADY && !addr_fifo_full;
    assign pop_addr_fifo    = valid_resp && !addr_fifo_empty;
    assign addr_fifo_op     = {push_addr_fifo, pop_addr_fifo};

    assign push_inst_fifo   = valid_resp && (stall_axi_i || !inst_fifo_empty) &&
                              inst_fifo_push_room;
    assign pop_inst_fifo    = !stall_axi_i && !inst_fifo_empty;
    assign inst_fifo_op     = {push_inst_fifo, pop_inst_fifo};

    // ring_out_ptr 在指令 FIFO 弹出或空队列直通消费时推进 1（两条件互斥）
    assign ring_out_inc     = pop_inst_fifo || (pop_addr_fifo && !push_inst_fifo);

    assign push_req_id_fifo = axi_ar_req && M_AXI_ARREADY && !req_id_fifo_full;
    assign pop_req_id_fifo  = resp_accept && !req_id_fifo_empty;
    assign req_id_fifo_op   = {push_req_id_fifo, pop_req_id_fifo};

    // 预测器元数据同步接口（使用合并地址环指针低位，与 2 项元数据表严格对齐）
    assign meta_addr_push_o       = push_addr_fifo;
    assign meta_addr_push_ptr_o   = ring_wr_ptr_live[0];
    assign meta_addr_rd_ptr_o     = ring_resp_ptr_live[0];
    assign meta_inst_push_o       = push_inst_fifo;
    assign meta_inst_wr_ptr_o     = inst_wr_ptr_live;
    assign meta_inst_rd_ptr_o     = inst_rd_ptr_live;
    assign meta_inst_fifo_empty_o = inst_fifo_empty;

    // 可选直接跳转/分支目标地址预计算与缓存（仅定宽遗留 BPU 模式生成）
    generate
        if (ENABLE_DIRECT_TARGET) begin : gen_direct_target
            logic [`INST_ADDR_WIDTH-1:0] raw_branch_imm;
            logic [`INST_ADDR_WIDTH-1:0] raw_jal_imm;
            logic [`INST_ADDR_WIDTH-1:0] raw_direct_imm;
            logic [`INST_ADDR_WIDTH-1:0] raw_direct_target;
            logic [`INST_ADDR_WIDTH-1:0] inst_fifo_direct_target [0:INST_FIFO_DEPTH-1];

            assign raw_branch_imm = {
                {(`INST_ADDR_WIDTH-12){selected_inst_data[31]}},
                selected_inst_data[7], selected_inst_data[30:25],
                selected_inst_data[11:8], 1'b0
            };
            assign raw_jal_imm = {
                {(`INST_ADDR_WIDTH-20){selected_inst_data[31]}},
                selected_inst_data[19:12], selected_inst_data[20],
                selected_inst_data[30:21], 1'b0
            };
            assign raw_direct_imm    = selected_inst_data[3] ? raw_jal_imm : raw_branch_imm;
            assign raw_direct_target = resp_addr + raw_direct_imm;

            always_ff @(posedge clk) begin
                if (push_inst_fifo) begin
                    inst_fifo_direct_target[inst_wr_ptr_live] <= raw_direct_target;
                end
            end

            assign direct_target_o = !inst_fifo_empty ?
                inst_fifo_direct_target[inst_rd_ptr_live] : raw_direct_target;
        end else begin : gen_no_direct_target
            assign direct_target_o = {`INST_ADDR_WIDTH{1'b0}};
        end
    endgenerate

    // AXI4-Full 通道输出驱动
    assign M_AXI_ARID    = live_arid;
    assign M_AXI_ARADDR  = pc_i;
    assign M_AXI_ARLEN   = 8'd0;
    assign M_AXI_ARSIZE  = AXI_ARSIZE_INT[2:0];
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0000;
    assign M_AXI_ARPROT  = 3'h0;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARVALID = axi_ar_req;
    assign M_AXI_RREADY  = inst_fifo_push_room;

    // 读响应错误检测
    logic read_resp_error;
    assign read_resp_error   = resp_accept & M_AXI_RRESP[1] & resp_batch_match;
    assign read_resp_error_o = error_reg;

    // 存储体写入时序（无复位，综合为分布式 RAM）
    always_ff @(posedge clk) begin
        if (push_inst_fifo) begin
            inst_fifo_data[inst_wr_ptr_live] <= selected_inst_data;
        end

        if (push_addr_fifo) begin
            pc_ring[ring_wr_ptr_live] <= pc_ring_wr_entry;
        end

        if (push_req_id_fifo) begin
            if (req_id_wr_ptr) begin
                req_id_fifo_1_q <= live_arid;
            end else begin
                req_id_fifo_0_q <= live_arid;
            end
        end
    end

    // FIFO 指针、计数与批次号控制状态机
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ring_wr_ptr            <= 2'd0;
            ring_resp_ptr          <= 2'd0;
            ring_out_ptr           <= 2'd0;
            addr_fifo_count        <= 2'd0;
            inst_rd_ptr            <= 1'b0;
            inst_wr_ptr            <= 1'b0;
            inst_fifo_count        <= 2'd0;
            fifo_cleanup_pending_q <= 1'b0;
            req_id_rd_ptr          <= 1'b0;
            req_id_wr_ptr          <= 1'b0;
            req_id_fifo_count      <= 2'd0;
            error_reg              <= 1'b0;
            arid_reg               <= {ID_WIDTH{1'b0}};
        end else begin
            // 跳转冲刷打一拍为本地清理有效位，并在清理拍回写新批次号
            fifo_cleanup_pending_q <= jump_flag_i;
            if (fifo_cleanup_pending_q) begin
                arid_reg <= live_arid;
            end

            if (!jump_flag_i && read_resp_error) begin
                error_reg <= 1'b1;
            end

            // 指令数据 FIFO 指针与计数更新
            case (inst_fifo_op)
                2'b10: begin // 仅入队
                    inst_rd_ptr     <= (inst_fifo_count_live == 2'd0) ?
                                       inst_wr_ptr_live : inst_rd_ptr_live;
                    inst_wr_ptr     <= ~inst_wr_ptr_live;
                    inst_fifo_count <= inst_fifo_count_live + 2'd1;
                end
                2'b01: begin // 仅出队
                    if (inst_fifo_count_live != 2'd0) begin
                        inst_rd_ptr     <= ~inst_rd_ptr_live;
                        inst_wr_ptr     <= inst_wr_ptr_live;
                        inst_fifo_count <= inst_fifo_count_live - 2'd1;
                    end
                end
                2'b11: begin // 同时入队与出队
                    inst_wr_ptr     <= ~inst_wr_ptr_live;
                    inst_rd_ptr     <= ~inst_rd_ptr_live;
                    inst_fifo_count <= inst_fifo_count_live;
                end
                default: begin // 无操作（清理拍回写清零状态）
                    if (fifo_cleanup_pending_q) begin
                        inst_rd_ptr     <= inst_rd_ptr_live;
                        inst_wr_ptr     <= inst_wr_ptr_live;
                        inst_fifo_count <= inst_fifo_count_live;
                    end
                end
            endcase

            // 合并地址环写指针/响应指针与在途请求计数更新
            case (addr_fifo_op)
                2'b10: begin // 仅发起新请求
                    ring_wr_ptr     <= ring_wr_ptr_live + 2'd1;
                    ring_resp_ptr   <= ring_resp_ptr_live;
                    addr_fifo_count <= addr_fifo_count_live + 2'd1;
                end
                2'b01: begin // 仅回收响应
                    if (addr_fifo_count_live != 2'd0) begin
                        ring_wr_ptr     <= ring_wr_ptr_live;
                        ring_resp_ptr   <= ring_resp_ptr_live + 2'd1;
                        addr_fifo_count <= addr_fifo_count_live - 2'd1;
                    end
                end
                2'b11: begin // 同拍发起与回收
                    ring_wr_ptr     <= ring_wr_ptr_live + 2'd1;
                    ring_resp_ptr   <= ring_resp_ptr_live + 2'd1;
                    addr_fifo_count <= addr_fifo_count_live;
                end
                default: begin // 无操作（清理拍回写清零状态）
                    if (fifo_cleanup_pending_q) begin
                        ring_wr_ptr     <= ring_wr_ptr_live;
                        ring_resp_ptr   <= ring_resp_ptr_live;
                        addr_fifo_count <= addr_fifo_count_live;
                    end
                end
            endcase

            // 合并地址环输出指针更新
            if (ring_out_inc) begin
                ring_out_ptr <= ring_out_ptr_live + 2'd1;
            end else if (fifo_cleanup_pending_q) begin
                ring_out_ptr <= ring_out_ptr_live;
            end

            // 在途请求批次 ID FIFO 更新（独立于跳转清理，严格按 AXI 握手退休）
            case (req_id_fifo_op)
                2'b10: begin
                    req_id_wr_ptr     <= ~req_id_wr_ptr;
                    req_id_fifo_count <= req_id_fifo_count + 2'd1;
                end
                2'b01: begin
                    if (req_id_fifo_count != 2'd0) begin
                        req_id_rd_ptr     <= ~req_id_rd_ptr;
                        req_id_fifo_count <= req_id_fifo_count - 2'd1;
                    end
                end
                2'b11: begin
                    req_id_wr_ptr <= ~req_id_wr_ptr;
                    req_id_rd_ptr <= ~req_id_rd_ptr;
                end
                default: begin
                end
            endcase
        end
    end

    // 下游指令与地址输出：pc_ring[ring_out_ptr_live] 自动覆盖缓存与直通两种路径
    assign inst_data_o     = !inst_fifo_empty ? inst_fifo_data[inst_rd_ptr_live] : selected_inst_data;
    assign inst_addr_o     = out_addr_full;
    assign jalr_hit_meta_o = out_jalr_meta;
    assign inst_valid_o    = !inst_fifo_empty || valid_resp;

endmodule
