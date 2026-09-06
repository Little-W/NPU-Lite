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

// 写回单元从多个执行单元的完成结果中选择一项，并写入通用寄存器或 CSR
// commit_id 用于识别仍有效的指令，已取消路径的结果不得改变架构状态
// 写回级只寄存结果来源编号，不在仲裁控制中重复比较各路宽数据
module wbu #(
    parameter int PIPELINE_STAGES = 5,
    parameter bit ENABLE_BPU_ENHANCED = 1'b0
) (
    input wire clk,
    input wire rst_n,

    // 发射侧分配信息，用于写回侧WAW最新值过滤
    input wire                        alloc_valid_i,
    input wire [ `REG_ADDR_WIDTH-1:0] alloc_waddr_i,
    input wire [`COMMIT_ID_WIDTH-1:0] alloc_commit_id_i,
    // 跳转地址修正可能在本模块的延迟写回编号表更新前取消最新分配
    input wire                        alloc_rollback_i,
    input wire [`COMMIT_ID_WIDTH-1:0] alloc_rollback_commit_id_i,
    // P5 的原始 CLINT 事件可能与刚捕获的分配在同一周期到达
    // 在该提交编号写入三份写回编号查询表前，只抑制这一项分配
    input wire                        alloc_prewrite_inhibit_i,
    input wire [`COMMIT_ID_WIDTH-1:0]
                                      alloc_prewrite_inhibit_commit_id_i,
    // P3 的固定传输编号有效位阻止已取消响应更新通用寄存器
    input wire [(1 << `COMMIT_ID_WIDTH)-1:0] stage3_arch_live_i,
    // P3 专用编号表查询接口只使用已选来源的传输编号
    // HDU 保存传输编号与目的寄存器的对应关系，完成项无需携带来源侧的五位地址
    input wire                         stage3_tag_valid_i,
    input wire [ `REG_ADDR_WIDTH-1:0]  stage3_tag_waddr_i,
    output wire                        stage3_tag_query_valid_o,
    output wire [`COMMIT_ID_WIDTH-1:0] stage3_tag_query_id_o,

    // 来自EXU的ALU数据
    input  wire [ `REG_DATA_WIDTH-1:0] alu_reg_wdata_i,
    input  wire                        alu_reg_we_i,
    input  wire [ `REG_ADDR_WIDTH-1:0] alu_reg_waddr_i,
    input  wire [`COMMIT_ID_WIDTH-1:0] alu_commit_id_i,  // ALU指令ID
    input  wire                        alu_ticket_valid_i,
    output wire                        alu_ready_o,      // ALU握手信号

    // 来自EXU的乘法数据
    input  wire [ `REG_DATA_WIDTH-1:0] mul_reg_wdata_i,
    input  wire                        mul_reg_we_i,
    input  wire [ `REG_ADDR_WIDTH-1:0] mul_reg_waddr_i,
    input  wire [`COMMIT_ID_WIDTH-1:0] mul_commit_id_i,  // 乘法指令ID
    input  wire                        mul_ticket_valid_i,
    output wire                        mul_ready_o,      // MUL握手信号

    // 来自EXU的除法数据
    input  wire [ `REG_DATA_WIDTH-1:0] div_reg_wdata_i,
    input  wire                        div_reg_we_i,
    input  wire [ `REG_ADDR_WIDTH-1:0] div_reg_waddr_i,
    input  wire [`COMMIT_ID_WIDTH-1:0] div_commit_id_i,  // 除法指令ID
    input  wire                        div_ticket_valid_i,
    output wire                        div_ready_o,      // DIV握手信号

    // 来自EXU的CSR数据
    input  wire [ `REG_DATA_WIDTH-1:0] csr_wdata_i,
    input  wire                        csr_we_i,
    input  wire [ `BUS_ADDR_WIDTH-1:0] csr_waddr_i,
    input  wire [`COMMIT_ID_WIDTH-1:0] csr_commit_id_i,  // CSR指令ID
    output wire                        csr_ready_o,      // CSR握手信号

    // CSR寄存器写数据输入
    input wire [`REG_DATA_WIDTH-1:0] csr_reg_wdata_i,
    input wire [`REG_ADDR_WIDTH-1:0] csr_reg_waddr_i,  // 保留寄存器写地址输入
    input wire                       csr_reg_we_i,     // csr写回使能输入
    input wire                       csr_ticket_valid_i,

    // 来自EXU的lsu/LSU数据
    input wire [ `REG_DATA_WIDTH-1:0] lsu_reg_wdata_i,
    input wire                        lsu_reg_we_i,
    input wire                        lsu_reg_hot_we_i,
    input wire [ `REG_ADDR_WIDTH-1:0] lsu_pending_reg_waddr_i,
    input wire [`COMMIT_ID_WIDTH-1:0] lsu_pending_commit_id_i,
    input wire                        lsu_pending_ticket_valid_i,
    input wire [ `REG_ADDR_WIDTH-1:0] lsu_hot_reg_waddr_i,
    input wire [`COMMIT_ID_WIDTH-1:0] lsu_hot_commit_id_i,
    input wire                        lsu_hot_ticket_valid_i,

    // 长指令完成信号（对接hazard_detection）
    output wire                        commit_valid_o,  // 指令完成有效信号
    output wire [`COMMIT_ID_WIDTH-1:0] commit_id_o,     // 完成指令ID

    // 寄存器写回接口
    output wire [`REG_DATA_WIDTH-1:0] reg_wdata_o,
    output wire                       reg_we_o,
    output wire [`REG_ADDR_WIDTH-1:0] reg_waddr_o,
    // 写回级输出已寄存的结果来源编号和各路候选写回数据
    // 发射级完成热缓存地址和标签查询后，写回级才使用该来源编号选择结果
    output wire [2:0]                 reg_wdata_src_sel_o,
    output wire [7:0][`REG_DATA_WIDTH-1:0] reg_wdata_candidates_o,

    // CSR寄存器写回接口
    output wire [`REG_DATA_WIDTH-1:0] csr_wdata_o,
    output wire                       csr_we_o,
    output wire [`BUS_ADDR_WIDTH-1:0] csr_waddr_o
);

    // P3 使用专用紧凑写回实现；更深流水使用缓冲和写回编号表处理多个执行单元的完成结果
    generate
        if (PIPELINE_STAGES == 3) begin : gen_three_stage_wbu
            // P3 没有独立的深写回队列，因此按固定优先级选择当前完成结果
            wire lsu_active = lsu_reg_we_i;
            wire mul_active = mul_reg_we_i;
            wire div_active = div_reg_we_i;
            wire csr_reg_active = csr_reg_we_i;
            wire alu_active = alu_reg_we_i;

            // 直接执行路径可能与较早 LSU/MUL 结果同拍产生 ALU 结果
            // 单项 ALU 暂存避免该常见冲突阻塞 EX，并使 P3 仅保存一组数据和传输编号
            // 目的寄存器仍只由 HDU 编号表保存，因此 RV32 暂存不需要冗余 rd 字段
            // 单项 ALU 暂存器吸收 ALU 与较早长操作同拍完成的冲突，目的寄存器由编号表查出
            logic [`REG_DATA_WIDTH-1:0] alu_skid_wdata_q;
            logic [`COMMIT_ID_WIDTH-1:0] alu_skid_commit_id_q;
            logic alu_skid_valid_q;
            wire alu_skid_empty = !alu_skid_valid_q;
            wire alu_skid_full = alu_skid_valid_q;
            wire alu_skid_push;
            wire alu_skid_pop;

            wire non_alu_active =
                lsu_active || mul_active || div_active || csr_reg_active;
            assign alu_skid_pop = !non_alu_active && !alu_skid_empty;
            wire alu_direct_select =
                alu_active && !non_alu_active && alu_skid_empty;
            assign alu_skid_push =
                // P3 暂存槽只接收发射时取得有效 HDU 传输编号的结果
                // 已取消指令或写 x0 的 ALU 结果仍遵循正常 ready 协议
                // 排空时，这些结果不会被误认为属于新请求的传输编号
                alu_active && alu_ticket_valid_i && !alu_direct_select &&
                (!alu_skid_full || alu_skid_pop);

            // 同拍排空和重新装入会在同一时钟沿替换暂存响应，维持每拍一项的写回排空率
            assign mul_ready_o = !lsu_active;
            assign div_ready_o = !lsu_active && !mul_active;
            assign csr_ready_o =
                !lsu_active && !mul_active && !div_active;
            assign alu_ready_o = !alu_skid_full || alu_skid_pop;

            // 写回数据和 commit_id 不复位，alu_skid_valid_q 是唯一决定其是否可用的状态
            // 若清零这 34 个数据触发器，会为 P3 增加不参与功能的复位控制逻辑
            // 暂存数据仅在新 ALU 结果入槽时写入，取出时不需要额外清零数据位
            always_ff @(posedge clk) begin
                if (alu_skid_push) begin
                    alu_skid_wdata_q <= alu_reg_wdata_i;
                    alu_skid_commit_id_q <= alu_commit_id_i;
                end
            end

            // 暂存有效位状态机在入槽、出槽和复位之间维护唯一未提交 ALU 结果
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    alu_skid_valid_q <= 1'b0;
                end else if (alu_skid_push) begin
                    alu_skid_valid_q <= 1'b1;
                end else if (alu_skid_pop) begin
                    alu_skid_valid_q <= 1'b0;
                end
            end

            // selected_* 是本拍唯一可提交项，数据、提交号和传输编号必须同步选择
            logic [`REG_DATA_WIDTH-1:0] selected_wdata;
            logic [`COMMIT_ID_WIDTH-1:0] selected_commit_id;
            logic selected_valid;
            logic selected_ticket_valid;

            // 访存结果优先于其他完成项，保证较早等待的外部读响应不会被饿死
            always_comb begin
                selected_wdata = `ZeroWord;
                selected_commit_id = {`COMMIT_ID_WIDTH{1'b0}};
                selected_valid = 1'b0;
                selected_ticket_valid = 1'b0;

                if (lsu_active) begin
                    selected_wdata = lsu_reg_wdata_i;
                    selected_commit_id = lsu_reg_hot_we_i ?
                        lsu_hot_commit_id_i : lsu_pending_commit_id_i;
                    selected_valid = 1'b1;
                    selected_ticket_valid = lsu_reg_hot_we_i ?
                        lsu_hot_ticket_valid_i :
                        lsu_pending_ticket_valid_i;
                end else if (mul_active) begin
                    selected_wdata = mul_reg_wdata_i;
                    selected_commit_id = mul_commit_id_i;
                    selected_valid = 1'b1;
                    selected_ticket_valid = mul_ticket_valid_i;
                end else if (div_active) begin
                    selected_wdata = div_reg_wdata_i;
                    selected_commit_id = div_commit_id_i;
                    selected_valid = 1'b1;
                    selected_ticket_valid = div_ticket_valid_i;
                end else if (csr_reg_active) begin
                    selected_wdata = csr_reg_wdata_i;
                    selected_commit_id = csr_commit_id_i;
                    selected_valid = 1'b1;
                    selected_ticket_valid = csr_ticket_valid_i;
                end else if (!alu_skid_empty) begin
                    selected_wdata = alu_skid_wdata_q;
                    selected_commit_id = alu_skid_commit_id_q;
                    selected_valid = 1'b1;
                    selected_ticket_valid = 1'b1;
                end else if (alu_active) begin
                    selected_wdata = alu_reg_wdata_i;
                    selected_commit_id = alu_commit_id_i;
                    selected_valid = 1'b1;
                    selected_ticket_valid = alu_ticket_valid_i;
                end
            end

            // ALU 结果可能与发射级分配在同一拍到达 WBU，此时 HDU 表尚未写入该分配
            // 此时使用分配端的目的寄存器地址，其他暂存响应仍按紧凑传输编号查询 HDU 表
            // 因此 P3 暂存槽无需保存执行单元一侧的目的寄存器地址
            wire selected_same_cycle_alloc =
                selected_valid && selected_ticket_valid && alloc_valid_i &&
                (alloc_commit_id_i == selected_commit_id);
            // selected_ticket_valid 表示该完成结果在发射时已获得传输编号
            // 该信号会排除从未分配的 rd=x0，也会排除已取消的请求
            // 下方逻辑继续检查暂存结果的传输编号与目的寄存器地址是否匹配
            wire selected_wb_eligible = selected_valid &&
                                        (selected_same_cycle_alloc ||
                                         selected_ticket_valid);
            wire selected_transport_valid = selected_same_cycle_alloc ||
                (selected_valid && selected_ticket_valid &&
                 stage3_tag_valid_i);
            wire [`REG_ADDR_WIDTH-1:0] selected_waddr =
                selected_same_cycle_alloc ? alloc_waddr_i :
                stage3_tag_waddr_i;

            assign stage3_tag_query_valid_o = selected_valid &&
                                              selected_ticket_valid &&
                                              !selected_same_cycle_alloc;
            assign stage3_tag_query_id_o = selected_commit_id;

            // P3 HDU 阻止所有有效 WAW，因此传输编号的架构有效性足以判断结果能否写回
            // 同拍已接收的分配可覆盖时钟沿后 arch_live 尚未更新的单周期结果
            // 已取消响应仍可报告完成并释放 HDU 保存的传输编号
            wire selected_stage3_live =
                selected_same_cycle_alloc ? 1'b1 :
                (selected_transport_valid &&
                 stage3_arch_live_i[selected_commit_id]);
            wire selected_publish = selected_valid && selected_wb_eligible &&
                                    selected_transport_valid;

            logic [`REG_DATA_WIDTH-1:0] reg_wdata_q;
            logic [`REG_ADDR_WIDTH-1:0] reg_waddr_q;
            logic [`COMMIT_ID_WIDTH-1:0] commit_id_q;
            logic reg_we_q;
            logic commit_valid_q;
            logic csr_we_q;
            logic [`REG_DATA_WIDTH-1:0] csr_wdata_q;
            logic [`BUS_ADDR_WIDTH-1:0] csr_waddr_q;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    reg_we_q <= 1'b0;
                    commit_valid_q <= 1'b0;
                    csr_we_q <= 1'b0;
                end else begin
                    reg_we_q <= selected_publish && selected_stage3_live;
                    // 只有发射时已分配 commit_id 的结果，才能向 HDU 报告完成
                    // flush 后的响应仍可释放 HDU 中的记录，但 arch_live 会禁止写入通用寄存器
                    commit_valid_q <= selected_publish;
                    // CSR 状态拥有独立架构写端口，可与长指令完成项并行更新
                    csr_we_q <= csr_we_i;
                end
            end

            // 写回数据、目的寄存器和提交编号一起寄存，下一拍寄存器文件只接收稳定的一条提交记录
            always_ff @(posedge clk) begin
                reg_wdata_q <= selected_wdata;
                reg_waddr_q <= selected_waddr;
                commit_id_q <= selected_commit_id;
                csr_wdata_q <= csr_wdata_i;
                csr_waddr_q <= csr_waddr_i;
            end

            assign reg_wdata_o = reg_wdata_q;
            assign reg_we_o = reg_we_q;
            assign reg_waddr_o = reg_waddr_q;
            assign commit_valid_o = commit_valid_q;
            assign commit_id_o = commit_id_q;
            assign reg_wdata_src_sel_o = 3'd1;
            assign reg_wdata_candidates_o[0] = `ZeroWord;
            assign reg_wdata_candidates_o[1] = reg_wdata_q;
            assign reg_wdata_candidates_o[2] = `ZeroWord;
            assign reg_wdata_candidates_o[3] = `ZeroWord;
            assign reg_wdata_candidates_o[4] = `ZeroWord;
            assign reg_wdata_candidates_o[5] = `ZeroWord;
            assign reg_wdata_candidates_o[6] = `ZeroWord;
            assign reg_wdata_candidates_o[7] = `ZeroWord;
            assign csr_wdata_o = csr_wdata_q;
            assign csr_we_o = csr_we_q;
            assign csr_waddr_o = csr_waddr_q;

        end else begin : gen_registered_wbu

    assign stage3_tag_query_valid_o = 1'b0;
    assign stage3_tag_query_id_o = {`COMMIT_ID_WIDTH{1'b0}};

    // 较深流水使用小型结果缓冲，吸收 ALU 与多周期单元同拍完成的冲突
    localparam int unsigned MUL_FIFO_DEPTH = 1;
    localparam int unsigned ALU_FIFO_DEPTH = 2;
    localparam int unsigned WB_REG_COUNT = (1 << `REG_ADDR_WIDTH);

    // 乘法缓冲深度为一，乘法器的 ready 协议保证不会覆盖未提交结果
    wire [`REG_DATA_WIDTH-1:0] mul_fifo_wdata;
    wire [`REG_ADDR_WIDTH-1:0] mul_fifo_waddr;
    wire [`COMMIT_ID_WIDTH-1:0] mul_fifo_commit_id;
    wire mul_fifo_push, mul_fifo_pop;
    wire mul_fifo_full, mul_fifo_empty;

    reg_wb_fifo #(.FIFO_DEPTH(MUL_FIFO_DEPTH)) mul_fifo_inst (
        .clk(clk),
        .rst_n(rst_n),
        .wdata_i(mul_reg_wdata_i),
        .waddr_i(mul_reg_waddr_i),
        .commit_id_i(mul_commit_id_i),
        .push(mul_fifo_push),
        .pop(mul_fifo_pop),
        .wdata_o(mul_fifo_wdata),
        .waddr_o(mul_fifo_waddr),
        .commit_id_o(mul_fifo_commit_id),
        .full(mul_fifo_full),
        .empty(mul_fifo_empty),
        .count()
    );

    // ALU 缓冲比乘法多一项，以处理连续单周期算术结果与访存响应竞争
    wire [`REG_DATA_WIDTH-1:0] alu_fifo_wdata;
    wire [`REG_ADDR_WIDTH-1:0] alu_fifo_waddr;
    wire [`COMMIT_ID_WIDTH-1:0] alu_fifo_commit_id;
    wire alu_fifo_push, alu_fifo_pop;
    wire alu_fifo_full, alu_fifo_empty;

    reg_wb_fifo #(.FIFO_DEPTH(ALU_FIFO_DEPTH)) alu_fifo_inst (
        .clk(clk),
        .rst_n(rst_n),
        .wdata_i(alu_reg_wdata_i),
        .waddr_i(alu_reg_waddr_i),
        .commit_id_i(alu_commit_id_i),
        .push(alu_fifo_push),
        .pop(alu_fifo_pop),
        .wdata_o(alu_fifo_wdata),
        .waddr_o(alu_fifo_waddr),
        .commit_id_o(alu_fifo_commit_id),
        .full(alu_fifo_full),
        .empty(alu_fifo_empty),
        .count()
    );

    // 写回仲裁优先级固定为 LSU、缓冲结果、直接结果，便于验证提交顺序
    // 优先级: LSU > MUL FIFO > ALU FIFO > ALU > MUL > DIV > CSR
    wire lsu_active = lsu_reg_we_i;
    wire mul_active = mul_reg_we_i;
    wire div_active = div_reg_we_i;
    wire csr_reg_active = csr_reg_we_i;
    wire alu_active = alu_reg_we_i;

    // 任一缓冲非空时，新的直接 ALU/MUL 结果必须排在已保存结果之后
    wire any_fifo_valid = !mul_fifo_empty || !alu_fifo_empty;

    // WBU 按通用寄存器地址记录最近一次分配的 commit_id
    // 完成结果只有在自身 commit_id 仍与该地址记录一致时，才能写入通用寄存器
    // 该结构替代按四个记分牌槽逐项比较的 WAW 过滤器，发射级分配不会驱动每个槽的有效触发器
    // 提交编号不会在未完成时复用，因此过期表项无需单独清除有效位
    // 该表不复位，由有效分配记录过滤未定义内容，可综合为小型分布式 RAM
    (* ram_style = "distributed" *)
    reg [`COMMIT_ID_WIDTH-1:0] wb_reg_owner [0:WB_REG_COUNT-1];

    // AXI RVALID 不决定这两张 LSU 查询表的读地址
    // 挂起的 LSU 完成项使用已保存的目的寄存器、commit_id 和有效位
    // 零延迟热缓存完成项使用当前热缓存命中的目的寄存器和 commit_id
    // 两张表并行查询，最后只在两个单比特匹配结果之间选择
    // 分开存储可避免 RVALID、目的寄存器、commit_id、LUTRAM 和比较器串成一条组合路径
    (* ram_style = "distributed" *)
    reg [`COMMIT_ID_WIDTH-1:0] wb_reg_owner_lsu_pending [0:WB_REG_COUNT-1];
    (* ram_style = "distributed" *)
    reg [`COMMIT_ID_WIDTH-1:0] wb_reg_owner_lsu_hot [0:WB_REG_COUNT-1];

    // 发射级较晚给出分配结果，WBU 先寄存分配有效位和写表字段
    // 这些寄存器不直接驱动三张写回编号表的写使能
    // 下一拍写表前，旁路逻辑已把该目的寄存器的最新 commit_id 提供给查询端口
    // 因此分配同拍完成的较早指令仍使用时钟沿前的记录，最新分配从下一拍开始生效
    // 连续分配时，本寄存器保存最近一次分配，RAM 保存更早一次分配
    // 跳转地址修正或异常会在写入前抑制对应的分配记录
    reg                        wb_alloc_valid_q;
    reg [ `REG_ADDR_WIDTH-1:0] wb_alloc_waddr_q;
    reg [`COMMIT_ID_WIDTH-1:0] wb_alloc_commit_id_q;
    wire wb_alloc_rollback_match =
        alloc_rollback_i &&
        (alloc_rollback_commit_id_i == wb_alloc_commit_id_q);
    wire wb_alloc_prewrite_inhibit_match;
        if ((PIPELINE_STAGES == 5) &&
            ENABLE_BPU_ENHANCED) begin : gen_p5_perf_prewrite_inhibit
            assign wb_alloc_prewrite_inhibit_match =
                alloc_prewrite_inhibit_i &&
                (alloc_prewrite_inhibit_commit_id_i ==
                 wb_alloc_commit_id_q);
        end else begin : gen_default_prewrite_inhibit
            assign wb_alloc_prewrite_inhibit_match = 1'b0;
        end
    // 跳转地址修正或预写抑制会撤销尚未写入写回编号表的分配有效位
    wire wb_alloc_live_q = wb_alloc_valid_q &&
                           !wb_alloc_rollback_match &&
                           !wb_alloc_prewrite_inhibit_match;

    // 写回编号查询先检查同拍和上一拍的分配寄存器，再读取分布式 RAM 中的 commit_id
    wire lsu_pending_owner_forward_now =
        (PIPELINE_STAGES == 3) && alloc_valid_i &&
        (alloc_waddr_i == lsu_pending_reg_waddr_i);
    wire lsu_pending_owner_forward =
        wb_alloc_live_q &&
        (wb_alloc_waddr_q == lsu_pending_reg_waddr_i);
    wire lsu_pending_owner_match =
        (lsu_pending_reg_waddr_i != `ZeroReg) &&
        (lsu_pending_owner_forward_now ?
            (alloc_commit_id_i == lsu_pending_commit_id_i) :
         lsu_pending_owner_forward ?
            (wb_alloc_commit_id_q == lsu_pending_commit_id_i) :
            (wb_reg_owner_lsu_pending[lsu_pending_reg_waddr_i] ==
             lsu_pending_commit_id_i));
    wire lsu_hot_owner_forward_now =
        (PIPELINE_STAGES == 3) && alloc_valid_i &&
        (alloc_waddr_i == lsu_hot_reg_waddr_i);
    wire lsu_hot_owner_forward =
        wb_alloc_live_q &&
        (wb_alloc_waddr_q == lsu_hot_reg_waddr_i);
    wire lsu_hot_owner_match =
        (lsu_hot_reg_waddr_i != `ZeroReg) &&
        (lsu_hot_owner_forward_now ?
            (alloc_commit_id_i == lsu_hot_commit_id_i) :
         lsu_hot_owner_forward ?
            (wb_alloc_commit_id_q == lsu_hot_commit_id_i) :
            (wb_reg_owner_lsu_hot[lsu_hot_reg_waddr_i] ==
             lsu_hot_commit_id_i));
    wire lsu_owner_match =
        lsu_reg_hot_we_i ? lsu_hot_owner_match : lsu_pending_owner_match;

    // FIFO 未满时，ready 为高，执行单元可以继续发送完成结果
    assign mul_ready_o = !mul_fifo_full;
    assign alu_ready_o = !alu_fifo_full;

    // 非 LSU 候选不等待 LSU 有效位即可完成选择，实际接收和出队仍保持 LSU 优先级
    // 候选数据、目的寄存器、commit_id 和写回编号查询与 LSU 路径并行完成
    // 这样避免 RVALID、非 LSU 选择和共享写回编号 RAM 串成一条长组合路径
    wire non_lsu_mul_fifo_sel = !mul_fifo_empty;
    wire non_lsu_alu_fifo_sel = mul_fifo_empty && !alu_fifo_empty;
    wire non_lsu_alu_sel = !any_fifo_valid && alu_active;
    wire non_lsu_mul_sel = !any_fifo_valid && !alu_active && mul_active;
    wire non_lsu_div_sel = !any_fifo_valid && !alu_active && !mul_active &&
                           div_active;
    wire non_lsu_csr_sel = !any_fifo_valid && !alu_active && !mul_active &&
                           !div_active && csr_reg_active;

    // LSU 仍具有最终仲裁优先级，限定使能不改变 FIFO 出队和各执行单元的 ready 行为
    wire mul_fifo_en = non_lsu_mul_fifo_sel && !lsu_active;
    wire alu_fifo_en = non_lsu_alu_fifo_sel && !lsu_active;
    wire alu_en = non_lsu_alu_sel && !lsu_active;
    wire mul_en = non_lsu_mul_sel && !lsu_active;
    wire div_en = non_lsu_div_sel && !lsu_active;
    wire csr_en = non_lsu_csr_sel && !lsu_active;

    assign div_ready_o = !div_active || div_en;
    assign csr_ready_o = !csr_reg_active || csr_en;

    // FIFO操作控制
    assign mul_fifo_push = mul_active && mul_ready_o && (lsu_active || alu_active || any_fifo_valid);
    assign mul_fifo_pop = mul_fifo_en;

    assign alu_fifo_push = alu_active && alu_ready_o && (lsu_active || any_fifo_valid);
    assign alu_fifo_pop = alu_fifo_en;

    // 来源编码与候选数据阵列一一对应，最终写回选择器只读取该三位编码
    localparam logic [2:0] WB_SRC_NONE     = 3'd0;
    localparam logic [2:0] WB_SRC_LSU      = 3'd1;
    localparam logic [2:0] WB_SRC_MUL_FIFO = 3'd2;
    localparam logic [2:0] WB_SRC_ALU_FIFO = 3'd3;
    localparam logic [2:0] WB_SRC_MUL      = 3'd4;
    localparam logic [2:0] WB_SRC_DIV      = 3'd5;
    localparam logic [2:0] WB_SRC_ALU      = 3'd6;
    localparam logic [2:0] WB_SRC_CSR      = 3'd7;

    // === 写地址/提交号/来源选择 ===
    logic [`REG_ADDR_WIDTH-1:0] reg_waddr_r;
    logic [`COMMIT_ID_WIDTH-1:0] commit_id_r;
    logic reg_we_r;
    logic commit_valid_sel;
    logic [2:0] wb_src_sel_r;
    logic [`REG_ADDR_WIDTH-1:0] non_lsu_reg_waddr;
    logic [`COMMIT_ID_WIDTH-1:0] non_lsu_commit_id;
    logic non_lsu_valid;
    logic [2:0] non_lsu_src_sel;
    wire commit_valid_r;

    // 非访存候选先独立计算，写回编号表 RAM 可以与 LSU 候选的查询并行进行
    always_comb begin
        non_lsu_reg_waddr = {`REG_ADDR_WIDTH{1'b0}};
        non_lsu_commit_id = {`COMMIT_ID_WIDTH{1'b0}};
        non_lsu_valid = 1'b0;
        non_lsu_src_sel = WB_SRC_NONE;

        if (non_lsu_mul_fifo_sel) begin
            non_lsu_reg_waddr = mul_fifo_waddr;
            non_lsu_commit_id = mul_fifo_commit_id;
            non_lsu_valid = 1'b1;
            non_lsu_src_sel = WB_SRC_MUL_FIFO;
        end else if (non_lsu_alu_fifo_sel) begin
            non_lsu_reg_waddr = alu_fifo_waddr;
            non_lsu_commit_id = alu_fifo_commit_id;
            non_lsu_valid = 1'b1;
            non_lsu_src_sel = WB_SRC_ALU_FIFO;
        end else if (non_lsu_alu_sel) begin
            non_lsu_reg_waddr = alu_reg_waddr_i;
            non_lsu_commit_id = alu_commit_id_i;
            non_lsu_valid = 1'b1;
            non_lsu_src_sel = WB_SRC_ALU;
        end else if (non_lsu_mul_sel) begin
            non_lsu_reg_waddr = mul_reg_waddr_i;
            non_lsu_commit_id = mul_commit_id_i;
            non_lsu_valid = 1'b1;
            non_lsu_src_sel = WB_SRC_MUL;
        end else if (non_lsu_div_sel) begin
            non_lsu_reg_waddr = div_reg_waddr_i;
            non_lsu_commit_id = div_commit_id_i;
            non_lsu_valid = 1'b1;
            non_lsu_src_sel = WB_SRC_DIV;
        end else if (non_lsu_csr_sel) begin
            non_lsu_reg_waddr = csr_reg_waddr_i;
            non_lsu_commit_id = csr_commit_id_i;
            non_lsu_valid = 1'b1;
            non_lsu_src_sel = WB_SRC_CSR;
        end
    end

    // 非访存完成项的写回编号判断与 LSU 判断并行进行，最后仲裁不再访问 RAM
    wire non_lsu_owner_forward_now =
        (PIPELINE_STAGES == 3) && alloc_valid_i &&
        (alloc_waddr_i == non_lsu_reg_waddr);
    wire non_lsu_owner_forward =
        wb_alloc_live_q && (wb_alloc_waddr_q == non_lsu_reg_waddr);
    wire non_lsu_owner_match =
        non_lsu_valid && (non_lsu_reg_waddr != `ZeroReg) &&
        (non_lsu_owner_forward_now ?
            (alloc_commit_id_i == non_lsu_commit_id) :
         non_lsu_owner_forward ?
            (wb_alloc_commit_id_q == non_lsu_commit_id) :
            (wb_reg_owner[non_lsu_reg_waddr] == non_lsu_commit_id));

    // 最终选择只在两个已完成的候选之间进行，避免将晚到的 LSU 有效位送入 RAM 地址
    always_comb begin
        // 此 always_comb 块是 LSU 与非 LSU 的唯一控制选择点，两侧的写回编号 RAM 读取和比较都已完成
        reg_waddr_r = non_lsu_reg_waddr;
        commit_id_r = non_lsu_commit_id;
        reg_we_r = non_lsu_owner_match;
        // x0 结果没有记分牌分配，不得把执行单元携带的空闲编号作为完成事件发布。
        // 非零目的寄存器即使因 WAW 被禁止写回，仍需发布完成事件以释放其旧分配。
        commit_valid_sel = non_lsu_valid &&
                           (non_lsu_reg_waddr != `ZeroReg);
        wb_src_sel_r = non_lsu_src_sel;

        if (lsu_active) begin
            reg_waddr_r = lsu_reg_hot_we_i ?
                          lsu_hot_reg_waddr_i : lsu_pending_reg_waddr_i;
            commit_id_r = lsu_reg_hot_we_i ?
                          lsu_hot_commit_id_i : lsu_pending_commit_id_i;
            reg_we_r = lsu_owner_match;
            commit_valid_sel = (reg_waddr_r != `ZeroReg);
            wb_src_sel_r = WB_SRC_LSU;
        end
    end

    assign commit_valid_r = commit_valid_sel;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wb_alloc_valid_q <= 1'b0;
        end else begin
    // 本块直接捕获分配有效位，不在此处加入完成有效位和 x0 比较
    // 完成匹配已限定目的寄存器非零，owner[0] 即使被写入也不会影响架构状态
            wb_alloc_valid_q <= alloc_valid_i;
        end
    end

    // wb_alloc_valid_q 决定下方两个字段何时可用，因此它们无需复位值
    // 有效位与字段分开保存可避免 Vivado 的混合置位复位告警，不改变时序或架构状态
    // 写回编号表使用已确认的分配有效状态写入，同一目的寄存器始终覆盖为最新提交编号
    always_ff @(posedge clk) begin
        if (rst_n) begin
            wb_alloc_waddr_q <= alloc_waddr_i;
            wb_alloc_commit_id_q <= alloc_commit_id_i;
        end
    end

    always_ff @(posedge clk) begin
        if (wb_alloc_live_q) begin
            wb_reg_owner[wb_alloc_waddr_q] <= wb_alloc_commit_id_q;
            wb_reg_owner_lsu_pending[wb_alloc_waddr_q] <=
                wb_alloc_commit_id_q;
            wb_reg_owner_lsu_hot[wb_alloc_waddr_q] <=
                wb_alloc_commit_id_q;
        end
    end


    // 写回输出再寄存一拍，使寄存器文件端口只接收稳定的地址、数据和写使能
    reg [2:0] wb_src_sel_ff;
    reg [`REG_DATA_WIDTH-1:0] lsu_wdata_ff;
    reg [`REG_DATA_WIDTH-1:0] mul_fifo_wdata_ff;
    reg [`REG_DATA_WIDTH-1:0] alu_fifo_wdata_ff;
    reg [`REG_DATA_WIDTH-1:0] mul_wdata_ff;
    reg [`REG_DATA_WIDTH-1:0] div_wdata_ff;
    reg [`REG_DATA_WIDTH-1:0] alu_wdata_ff;
    reg [`REG_DATA_WIDTH-1:0] csr_reg_wdata_ff;
    reg [`REG_ADDR_WIDTH-1:0] reg_waddr_ff;
    reg [`COMMIT_ID_WIDTH-1:0] commit_id_ff;
    reg reg_we_ff;
    reg commit_valid_ff;
    // wb_src_sel_ff 与各路写回数据在同一时钟沿寄存
    // 该选择器使用普通 RTL 描述，不增加额外流水级，由 Vivado 选择 LUT 或 MUXF 实现
    logic [`REG_DATA_WIDTH-1:0] reg_wdata_mux;

    // csr输出打一拍
    reg csr_we_ff;
    reg [`REG_DATA_WIDTH-1:0] csr_wdata_ff;
    reg [`BUS_ADDR_WIDTH-1:0] csr_waddr_ff;

    // 输出控制寄存器在同一时钟沿保存写使能、提交有效位和来源编号，避免数据选择器参与控制反馈
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            reg_we_ff       <= 1'b0;
            commit_valid_ff <= 1'b0;
            csr_we_ff       <= 1'b0;
            wb_src_sel_ff   <= WB_SRC_NONE;
        end else begin
            reg_we_ff       <= reg_we_r;
            commit_valid_ff <= commit_valid_r;
            csr_we_ff       <= csr_reg_active ? (csr_en && csr_we_i) : csr_we_i;
            wb_src_sel_ff   <= wb_src_sel_r;
        end
    end

    // P5 为 lsu_wdata_ff 增加异步复位，使复位期间的 LSU 写回数据明确为零
    // 只有 wb_src_sel_ff 选择 LSU 时，写回选择器才读取该寄存器，因此复位值不会写入 GPR
    // 该寄存器仍在原时钟沿采样 LSU 数据，不改变写回周期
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
        csr_waddr_ff      <= csr_waddr_i;
    end

    // 最后一级数据选择只读取已寄存的来源编号，各路候选数据不参与前级仲裁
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

    // 输出到寄存器文件的流水寄存器信号
    assign reg_we_o      = reg_we_ff;
    assign reg_wdata_o   = reg_wdata_mux;
    assign reg_waddr_o   = reg_waddr_ff;
    assign reg_wdata_src_sel_o = wb_src_sel_ff;
    assign reg_wdata_candidates_o[WB_SRC_NONE] = `ZeroWord;
    assign reg_wdata_candidates_o[WB_SRC_LSU] = lsu_wdata_ff;
    assign reg_wdata_candidates_o[WB_SRC_MUL_FIFO] = mul_fifo_wdata_ff;
    assign reg_wdata_candidates_o[WB_SRC_ALU_FIFO] = alu_fifo_wdata_ff;
    assign reg_wdata_candidates_o[WB_SRC_MUL] = mul_wdata_ff;
    assign reg_wdata_candidates_o[WB_SRC_DIV] = div_wdata_ff;
    assign reg_wdata_candidates_o[WB_SRC_ALU] = alu_wdata_ff;
    assign reg_wdata_candidates_o[WB_SRC_CSR] = csr_reg_wdata_ff;

    // CSR寄存器写回信号打一拍输出
    assign csr_we_o      = csr_we_ff;
    assign csr_wdata_o   = csr_wdata_ff;
    assign csr_waddr_o   = csr_waddr_ff;

    // 长指令完成的流水寄存器输出信号
    assign commit_valid_o = commit_valid_ff;
    assign commit_id_o    = commit_id_ff;

        end
    endgenerate

endmodule
