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

// 指令获取模块的AXI主机接口
module ifu_axi_master #(
    parameter ID_WIDTH   = 2,   // AXI ID宽度
    parameter C_M_AXI_ADDR_WIDTH = 32,  // AXI地址宽度
    parameter C_M_AXI_DATA_WIDTH = 32  // AXI数据宽度
) (
    // 基本信号
    input wire clk,
    input wire rst_n,

    // 控制信号
    input wire stall_axi_i,  // 无法接受新的指令(Flush或者Stall)
    input wire jump_flag_i,  // 跳转标志信号
    input wire [`INST_ADDR_WIDTH-1:0] pc_i,  // PC指针
    output wire read_resp_error_o,  // 读响应错误信号

    // 输出
    output wire [`INST_DATA_WIDTH-1:0] inst_data_o,   // 指令数据输出
    output wire [`INST_ADDR_WIDTH-1:0] inst_addr_o,   // 指令地址输出
    // 固定宽度取指时，AXI 响应到达后先根据指令编码计算 JAL 或直接条件分支目标，再交给 FIFO 和遗留预测器
    // 启用 C 扩展时，目标地址由指令流整理器在完成指令边界确认后计算
    output wire [`INST_ADDR_WIDTH-1:0] direct_target_o,
    input  wire                        jalr_request_hit_i,
    output wire                        jalr_hit_meta_o,
    output wire                        inst_valid_o,  // 指令有效信号输出
    output wire                        pc_stall_o,    // PC stall 信号输出

    // 预测器本地请求表的地址指针和指令入队控制信号
    output wire                        meta_addr_push_o,
    output wire                        meta_addr_push_ptr_o,
    output wire                        meta_addr_rd_ptr_o,
    output wire                        meta_inst_push_o,
    output wire                        meta_inst_wr_ptr_o,
    output wire                        meta_inst_rd_ptr_o,
    output wire                        meta_inst_fifo_empty_o,

    // AXI4-Full read address channel.  Fetches are single-beat INCR
    // transactions, but retain a real ID so two queued IFU requests can be
    // outstanding and responses are checked by ID.
    output wire [ID_WIDTH-1:0] M_AXI_ARID,
    output wire [C_M_AXI_ADDR_WIDTH-1:0] M_AXI_ARADDR,
    output wire [7:0]                    M_AXI_ARLEN,
    output wire [2:0]                    M_AXI_ARSIZE,
    output wire [1:0]                    M_AXI_ARBURST,
    output wire                          M_AXI_ARLOCK,
    output wire [3:0]                    M_AXI_ARCACHE,
    output wire [                   2:0] M_AXI_ARPROT,
    output wire [3:0]                    M_AXI_ARQOS,
    output wire                          M_AXI_ARVALID,
    input  wire                          M_AXI_ARREADY,

    // AXI4-Full read data channel
    input  wire [ID_WIDTH-1:0]           M_AXI_RID,
    input  wire [C_M_AXI_DATA_WIDTH-1:0] M_AXI_RDATA,
    input  wire [                   1:0] M_AXI_RRESP,
    input  wire                          M_AXI_RLAST,
    input  wire                          M_AXI_RVALID,
    output wire                          M_AXI_RREADY
);

    localparam ADDR_FIFO_DEPTH = 2;  // 地址FIFO深度参数化
    localparam INST_FIFO_DEPTH = 2;  // 指令FIFO深度
    localparam REQ_ID_FIFO_DEPTH = 2;  // 请求批次FIFO深度
    localparam int INSTS_PER_AXI_BEAT = C_M_AXI_DATA_WIDTH / `INST_DATA_WIDTH;

    // 内部寄存器
    reg error_reg;  // 错误寄存器
    reg [ID_WIDTH-1:0] arid_reg;  // 本地批次标识

    // 地址FIFO实现 - 保存待处理的地址请求
    reg [`INST_ADDR_WIDTH-1:0] addr_fifo[ADDR_FIFO_DEPTH];  // 地址FIFO
    reg [$clog2(ADDR_FIFO_DEPTH)-1:0] addr_rd_ptr;  // 地址FIFO读指针
    reg [$clog2(ADDR_FIFO_DEPTH)-1:0] addr_wr_ptr;  // 地址FIFO写指针
    reg [$clog2(ADDR_FIFO_DEPTH):0] addr_fifo_count;  // 地址FIFO中数据数量
    wire addr_fifo_empty;  // 地址FIFO为空标志
    wire addr_fifo_full;  // 地址FIFO已满标志

    // 指令FIFO实现 - 用于在stall期间缓存收到的指令响应
    reg [`INST_DATA_WIDTH-1:0] inst_fifo_data[INST_FIFO_DEPTH];  // 指令数据FIFO
    reg [`INST_ADDR_WIDTH-1:0] inst_fifo_addr[INST_FIFO_DEPTH];  // 指令地址FIFO
    reg [`INST_ADDR_WIDTH-1:0] inst_fifo_direct_target[INST_FIFO_DEPTH];
    reg [$clog2(INST_FIFO_DEPTH)-1:0] inst_rd_ptr;  // 指令FIFO读指针
    reg [$clog2(INST_FIFO_DEPTH)-1:0] inst_wr_ptr;  // 指令FIFO写指针
    reg [$clog2(INST_FIFO_DEPTH):0] inst_fifo_count;  // 指令FIFO中数据数量
    wire inst_fifo_empty;  // 指令FIFO为空标志
    wire inst_fifo_full;  // 指令FIFO已满标志

    // 跳转地址修正到达时，fifo_cleanup_pending_q 立即让地址 FIFO 和指令 FIFO 对组合逻辑呈现为空
    // 下一拍再把空指针和空计数写入实际寄存器，避免较晚到达的跳转控制直接进入多组 FIFO 状态寄存器的组合输入
    reg fifo_cleanup_pending_q;
    wire [$clog2(ADDR_FIFO_DEPTH)-1:0] addr_rd_ptr_live;
    wire [$clog2(ADDR_FIFO_DEPTH)-1:0] addr_wr_ptr_live;
    wire [$clog2(ADDR_FIFO_DEPTH):0] addr_fifo_count_live;
    wire [$clog2(INST_FIFO_DEPTH)-1:0] inst_rd_ptr_live;
    wire [$clog2(INST_FIFO_DEPTH)-1:0] inst_wr_ptr_live;
    wire [$clog2(INST_FIFO_DEPTH):0] inst_fifo_count_live;

    // 请求批次FIFO - 跟踪尚未返回的请求批次
    reg [ID_WIDTH-1:0] req_id_fifo[REQ_ID_FIFO_DEPTH];  // 请求批次FIFO
    wire [ID_WIDTH-1:0] req_id_fifo_top;  // 请求批次FIFO顶部元素
    reg [$clog2(REQ_ID_FIFO_DEPTH)-1:0] req_id_rd_ptr;  // 请求批次FIFO读指针
    reg [$clog2(REQ_ID_FIFO_DEPTH)-1:0] req_id_wr_ptr;  // 请求批次FIFO写指针
    reg [$clog2(REQ_ID_FIFO_DEPTH):0] req_id_fifo_count;  // 请求批次FIFO中数据数量
    wire req_id_fifo_empty;  // 请求批次FIFO为空标志
    wire req_id_fifo_full;  // 请求批次FIFO已满标志

    // 控制信号
    wire push_addr_fifo;  // 推入数据到地址FIFO
    wire pop_addr_fifo;  // 从地址FIFO读取数据
    wire push_inst_fifo;  // 推入数据到指令FIFO
    wire pop_inst_fifo;  // 从指令FIFO读取数据
    wire push_req_id_fifo;  // 推入数据到请求批次FIFO
    wire pop_req_id_fifo;  // 从请求批次FIFO读取数据
    wire resp_accept;  // 接收到了AXI响应
    wire resp_batch_match;  // 响应批次是否与当前批次匹配
    wire [1:0] addr_fifo_op;  // 地址FIFO操作类型: {push, pop}
    wire [1:0] inst_fifo_op;  // 指令FIFO操作类型: {push, pop}
    wire [1:0] req_id_fifo_op;  // 请求批次FIFO操作类型: {push, pop}
    wire read_hsked;  // 读握手完成
    wire valid_resp;  // 有效响应信号
    wire inst_fifo_pop_room;
    wire inst_fifo_push_room;
    wire [`INST_ADDR_WIDTH-1:0] resp_addr_meta;
    wire [C_M_AXI_ADDR_WIDTH-1:0] resp_addr;
    wire [`INST_ADDR_WIDTH-1:0] selected_inst_addr_meta;
    wire [`INST_DATA_WIDTH-1:0] selected_inst_data;
    wire [`INST_ADDR_WIDTH-1:0] raw_branch_imm;
    wire [`INST_ADDR_WIDTH-1:0] raw_jal_imm;
    wire [`INST_ADDR_WIDTH-1:0] raw_direct_imm;
    wire [`INST_ADDR_WIDTH-1:0] raw_direct_target;
    wire ar_ready_for_req;
    wire axi_ar_req;
    wire [ID_WIDTH-1:0] live_arid;
    wire [ID_WIDTH-1:0] arid_push_value;
    wire [$clog2(ADDR_FIFO_DEPTH)-1:0] addr_push_ptr;

    function automatic [`INST_DATA_WIDTH-1:0] pick_inst_data;
        input [C_M_AXI_DATA_WIDTH-1:0] data;
        input [C_M_AXI_ADDR_WIDTH-1:0] addr;
        integer inst_index;
        begin
            inst_index = (INSTS_PER_AXI_BEAT > 1) ? ((addr / 4) % INSTS_PER_AXI_BEAT) : 0;
            pick_inst_data = data[inst_index*`INST_DATA_WIDTH+:`INST_DATA_WIDTH];
        end
    endfunction

    // 跳转地址修正后的地址和指令 FIFO 都表现为空下一拍再把空状态写回物理指针和计数寄存器，
    // 避免跳转控制直接进入多组 FIFO 寄存器的组合输入
    assign addr_rd_ptr_live = fifo_cleanup_pending_q ?
        {$clog2(ADDR_FIFO_DEPTH){1'b0}} : addr_rd_ptr;
    assign addr_wr_ptr_live = fifo_cleanup_pending_q ?
        {$clog2(ADDR_FIFO_DEPTH){1'b0}} : addr_wr_ptr;
    assign addr_fifo_count_live = fifo_cleanup_pending_q ?
        {($clog2(ADDR_FIFO_DEPTH)+1){1'b0}} :
        addr_fifo_count;
    assign inst_rd_ptr_live = fifo_cleanup_pending_q ?
        {$clog2(INST_FIFO_DEPTH){1'b0}} : inst_rd_ptr;
    assign inst_wr_ptr_live = fifo_cleanup_pending_q ?
        {$clog2(INST_FIFO_DEPTH){1'b0}} : inst_wr_ptr;
    assign inst_fifo_count_live = fifo_cleanup_pending_q ?
        {($clog2(INST_FIFO_DEPTH)+1){1'b0}} : inst_fifo_count;

    // FIFO状态信号
    assign addr_fifo_empty = (addr_fifo_count_live == 0);
    assign addr_fifo_full = (addr_fifo_count_live == ADDR_FIFO_DEPTH);

    // 指令FIFO状态信号
    assign inst_fifo_empty = (inst_fifo_count_live == 0);
    assign inst_fifo_full = (inst_fifo_count_live == INST_FIFO_DEPTH);

    // 请求批次FIFO状态信号
    assign req_id_fifo_empty = (req_id_fifo_count == 0);
    assign req_id_fifo_full = (req_id_fifo_count == REQ_ID_FIFO_DEPTH);
    assign req_id_fifo_top = req_id_fifo[req_id_rd_ptr];

    assign resp_accept = M_AXI_RVALID && M_AXI_RREADY;

    assign read_hsked = resp_accept && !M_AXI_RRESP[1];

    // 跳转地址修正有效时，live_arid 在当前周期使用比 arid_reg 大一的请求批次编号
    // 下一拍再把该编号写回 arid_reg，使旧响应被过滤
    // 这样跳转控制不直接进入 arid_reg 的时钟使能组合逻辑
    assign live_arid = arid_reg +
        {{(ID_WIDTH-1){1'b0}}, fifo_cleanup_pending_q};
    // A redirect invalidates every fetch belonging to the previous epoch.
    // AXI4 may still return those requests, so consume and retire the old ID
    // from req_id_fifo, but never let its data refill the just-cleared address
    // and instruction FIFOs.  Matching RID alone is insufficient here: an
    // older response still matches its descriptor after a branch redirect.
    assign resp_batch_match = !req_id_fifo_empty &&
                              (req_id_fifo_top == M_AXI_RID) &&
                              (M_AXI_RID == live_arid);

    // jump_flag_i is produced by decode from this response in the same cycle;
    // keep it out of the AXI ready/valid cone.  The following cleanup cycle
    // clears any just-buffered old-epoch instruction before it is consumed.
    assign valid_resp = read_hsked && resp_batch_match;
    // 固定宽度模式下，指令地址的位 0 恒为零，因此地址 FIFO 复用该位保存请求周期的 JALR 命中状态
    // 形成地址加法结果、AXI 地址和取指 PC 前，先将该位恢复为零
    assign resp_addr_meta = addr_fifo[addr_rd_ptr_live];
    assign resp_addr = {
        resp_addr_meta[C_M_AXI_ADDR_WIDTH-1:1],
        1'b0
    };
    assign selected_inst_data = pick_inst_data(M_AXI_RDATA, resp_addr);

    // AXI 响应到达后，模块直接从指令编码译码 PC 相对的分支立即数或 JAL 立即数，并计算直接目标地址
    // 每个指令 FIFO 槽只保存一个直接目标地址，以限制新增状态位宽；非直接控制指令不会读取该字段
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
    // JAL 与条件分支在指令位 3 上取值不同，其他操作码不会读取 direct_target 字段
    // 因此只需根据该位选择 JAL 或条件分支的立即数
    assign raw_direct_imm =
        selected_inst_data[3] ? raw_jal_imm : raw_branch_imm;
    assign raw_direct_target = resp_addr + raw_direct_imm;

    assign inst_fifo_pop_room = !inst_fifo_full || (!stall_axi_i && !inst_fifo_empty);
    assign inst_fifo_push_room = !inst_fifo_full;

    // PC stall 信号：指令 FIFO 可以边弹边取，只有队列已满或 AR 通道未完成握手时才阻止 PC 更新
    assign pc_stall_o = (M_AXI_ARVALID && !M_AXI_ARREADY) || addr_fifo_full ||
                        req_id_fifo_full || !inst_fifo_pop_room;
    assign meta_addr_push_o = push_addr_fifo;
    assign meta_addr_push_ptr_o = addr_push_ptr;
    assign meta_addr_rd_ptr_o = addr_rd_ptr_live;
    assign meta_inst_push_o = push_inst_fifo;
    assign meta_inst_wr_ptr_o = inst_wr_ptr_live;
    assign meta_inst_rd_ptr_o = inst_rd_ptr_live;
    assign meta_inst_fifo_empty_o = inst_fifo_empty;

    assign ar_ready_for_req =
        !stall_axi_i && !addr_fifo_full && !req_id_fifo_full &&
        inst_fifo_pop_room;
    assign axi_ar_req = ar_ready_for_req;
    assign push_addr_fifo = axi_ar_req && M_AXI_ARREADY && !addr_fifo_full;

    // 响应一旦匹配当前批次就弹出地址；缓存指令地址由inst FIFO保存
    assign pop_addr_fifo = valid_resp && !addr_fifo_empty;
    assign addr_push_ptr = addr_wr_ptr_live;

    // 地址FIFO操作类型
    assign addr_fifo_op = {push_addr_fifo, pop_addr_fifo};

    // 指令FIFO控制信号
    // 推入条件：响应无法直通给下游，或者前面已有缓存指令需要保持顺序
    assign push_inst_fifo = valid_resp && (stall_axi_i || !inst_fifo_empty) &&
                            inst_fifo_push_room;

    // 弹出条件：不处于stall状态且指令FIFO非空
    assign pop_inst_fifo = !stall_axi_i && !inst_fifo_empty;

    // 指令FIFO操作类型
    assign inst_fifo_op = {push_inst_fifo, pop_inst_fifo};

    assign push_req_id_fifo = axi_ar_req && M_AXI_ARREADY && !req_id_fifo_full;
    assign pop_req_id_fifo = resp_accept && !req_id_fifo_empty;

    // 请求批次FIFO操作类型
    assign req_id_fifo_op = {push_req_id_fifo, pop_req_id_fifo};

    // I/O连接
    // 读地址通道
    assign M_AXI_ARID = live_arid;
    assign M_AXI_ARADDR = pc_i;
    assign M_AXI_ARLEN = 8'd0;
    assign M_AXI_ARSIZE = $clog2(C_M_AXI_DATA_WIDTH / 8);
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK = 1'b0;
    assign M_AXI_ARCACHE = 4'b0000;
    assign M_AXI_ARPROT = 3'h0;
    assign M_AXI_ARQOS = 4'b0000;
    assign M_AXI_ARVALID = axi_ar_req;
    assign M_AXI_RREADY = inst_fifo_push_room;  // RREADY不吃flush/stall组合路径
    assign arid_push_value = live_arid;

    // 读响应错误检测
    wire read_resp_error;
    assign read_resp_error   = resp_accept & M_AXI_RRESP[1] & resp_batch_match;
    assign read_resp_error_o = error_reg;  // 输出错误状态

    always_ff @(posedge clk) begin
        if (push_inst_fifo) begin
            inst_fifo_data[inst_wr_ptr_live] <= selected_inst_data;
            inst_fifo_addr[inst_wr_ptr_live] <= resp_addr_meta;
            inst_fifo_direct_target[inst_wr_ptr_live] <= raw_direct_target;
        end

        if (push_addr_fifo) begin
            addr_fifo[addr_push_ptr] <= {
                M_AXI_ARADDR[`INST_ADDR_WIDTH-1:1],
                jalr_request_hit_i
            };
        end

        if (push_req_id_fifo) begin
            req_id_fifo[req_id_wr_ptr] <= arid_push_value;
        end
    end

    // FIFO管理和ARID控制逻辑
    always_ff @(posedge clk or negedge rst_n) begin
        if (rst_n == 1'b0) begin
            addr_rd_ptr     <= 0;
            addr_wr_ptr     <= 0;
            addr_fifo_count <= 0;
            inst_rd_ptr     <= 0;
            inst_wr_ptr     <= 0;
            inst_fifo_count <= 0;
            fifo_cleanup_pending_q <= 1'b0;
            req_id_rd_ptr   <= 0;
            req_id_wr_ptr   <= 0;
            req_id_fifo_count <= 0;
            error_reg       <= 1'b0;
            arid_reg        <= {ID_WIDTH{1'b0}};  // 初始化ARID
        end else begin
            // 当前拍的跳转地址修正只置位本地清理状态，live_arid 在本拍使用加一后的批次编号
            // 下一拍再把新编号写入 arid_reg，连续出现跳转地址修正时每拍只增加一个编号
            fifo_cleanup_pending_q <= jump_flag_i;
            if (fifo_cleanup_pending_q) begin
                arid_reg <= live_arid;
            end

            // 跳转修正拍优先于粘滞错误输出；该逻辑独立于批处理/FIFO 事务编号更新
            if (!jump_flag_i && read_resp_error) begin
                error_reg <= 1'b1;
            end

            // 清理状态生效时，即使本周期没有入队或出队，也要把空 FIFO 状态写入实际指针和计数寄存器
            case (inst_fifo_op)
                2'b10: begin  // 只推入
                    inst_rd_ptr <= (inst_fifo_count_live == 0) ?
                                   inst_wr_ptr_live : inst_rd_ptr_live;
                    inst_wr_ptr <= inst_wr_ptr_live + 1'd1;
                    inst_fifo_count <= inst_fifo_count_live + 1'd1;
                end
                2'b01: begin  // 只弹出
                    if (inst_fifo_count_live > 0) begin
                        inst_rd_ptr <= inst_rd_ptr_live + 1'd1;
                        inst_wr_ptr <= inst_wr_ptr_live;
                        inst_fifo_count <= inst_fifo_count_live - 1'd1;
                    end
                end
                2'b11: begin  // 同时推入和弹出
                    inst_wr_ptr <= inst_wr_ptr_live + 1'd1;
                    inst_rd_ptr <= inst_rd_ptr_live + 1'd1;
                    inst_fifo_count <= inst_fifo_count_live;
                end
                default: begin  // 2'b00: 无操作
                    if (fifo_cleanup_pending_q) begin
                        inst_rd_ptr <= inst_rd_ptr_live;
                        inst_wr_ptr <= inst_wr_ptr_live;
                        inst_fifo_count <= inst_fifo_count_live;
                    end
                end
            endcase

            // 地址 FIFO 使用相同的入队和出队规则，因此清理状态生效时仍能正确接收新的跳转目标或顺序地址，并匹配之后的 AXI 响应
            case (addr_fifo_op)
                2'b10: begin  // 只推入
                    addr_rd_ptr <= (addr_fifo_count_live == 0) ?
                                   addr_wr_ptr_live : addr_rd_ptr_live;
                    addr_wr_ptr <= addr_wr_ptr_live + 1'd1;
                    addr_fifo_count <= addr_fifo_count_live + 1'd1;
                end
                2'b01: begin  // 只弹出
                    if (addr_fifo_count_live > 0) begin
                        addr_rd_ptr <= addr_rd_ptr_live + 1'd1;
                        addr_wr_ptr <= addr_wr_ptr_live;
                        addr_fifo_count <= addr_fifo_count_live - 1'd1;
                    end
                end
                2'b11: begin  // 同时推入和弹出
                    addr_wr_ptr <= addr_wr_ptr_live + 1'd1;
                    addr_rd_ptr <= addr_rd_ptr_live + 1'd1;
                    addr_fifo_count <= addr_fifo_count_live;
                end
                default: begin  // 2'b00: 无操作
                    if (fifo_cleanup_pending_q) begin
                        addr_rd_ptr <= addr_rd_ptr_live;
                        addr_wr_ptr <= addr_wr_ptr_live;
                        addr_fifo_count <= addr_fifo_count_live;
                    end
                end
            endcase

            // 请求批次 FIFO 只按 AXI 地址请求和响应推进，不直接使用 jump_flag_i 清空
            case (req_id_fifo_op)
                2'b10: begin  // 只推入
                    req_id_wr_ptr <= req_id_wr_ptr + 1'd1;
                    req_id_fifo_count <= req_id_fifo_count + 1'd1;
                end
                2'b01: begin  // 只弹出
                    if (req_id_fifo_count > 0) begin
                        req_id_rd_ptr <= req_id_rd_ptr + 1'd1;
                        req_id_fifo_count <= req_id_fifo_count - 1'd1;
                    end
                end
                2'b11: begin  // 同时推入和弹出
                    req_id_wr_ptr <= req_id_wr_ptr + 1'd1;
                    req_id_rd_ptr <= req_id_rd_ptr + 1'd1;
                end
                default: begin  // 2'b00: 无操作
                    // 保持当前状态
                end
            endcase
        end
    end

    // 指令 FIFO 非空时输出队首指令，否则直接输出当前 AXI 响应中的指令数据
    assign inst_data_o = !inst_fifo_empty ? inst_fifo_data[inst_rd_ptr_live] : selected_inst_data;
    assign selected_inst_addr_meta = !inst_fifo_empty ?
        inst_fifo_addr[inst_rd_ptr_live] : resp_addr_meta;
    assign inst_addr_o = {
        selected_inst_addr_meta[`INST_ADDR_WIDTH-1:1],
        1'b0
    };
    assign jalr_hit_meta_o = selected_inst_addr_meta[0];
    assign direct_target_o = !inst_fifo_empty ?
        inst_fifo_direct_target[inst_rd_ptr_live] : raw_direct_target;
    assign inst_valid_o = !inst_fifo_empty || valid_resp;

endmodule
