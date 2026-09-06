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

// 冒险检测单元 - 乱序发射记分牌
// 记分牌保存尚未提交的目的寄存器和提交编号，为当前指令选择可靠旁路来源
// 编号区分同名目的寄存器的先后次序，防止较早结果影响较新的数据相关性判断
// 本模块仅存储控制信息，不缓存完整结果，以较小面积支持发射 stall 决策
module hdu #(
    parameter int PIPELINE_STAGES = 5,
    parameter bit ENABLE_BPU_ENHANCED = 1'b0,
    // 独立记分牌可以在结果有效脉冲后保存结果数据和对应的提交编号
    // 集成核心把每次 LSU 完成寄存到 WBU，并在下一周期通过提交接口提供相同数据
    parameter bit LSU_BYPASS_COMMITS_NEXT_CYCLE = 1'b0
) (
    input wire clk,
    input wire rst_n,

    // 查询指令信息
    input wire                          rd_we_valid,  // 本拍尝试写入记分牌
    // 当本拍指令被异常或取消事件废弃时，阻止记分牌改变状态
    // 查询逻辑仍可按照原有输入计算，但无效指令不会留下目的寄存器占用信息
    input wire                          alloc_cancel_i,
    // 下一条指令的译码地址只在 ID 级推进时采样
    // 当前周期的冒险判断使用下方已寄存的依赖编号
    input wire                          id_payload_advance_i,
    input wire [   `REG_ADDR_WIDTH-1:0] next_rs1_addr_i,
    input wire [   `REG_ADDR_WIDTH-1:0] next_rs2_addr_i,
    // 如果 ID 处于 stall 时较早的等待指令完成分配，这些对齐的相等位会把结果来源更新为新分配的提交编号
    input wire                          held_rs1_alloc_match_i,
    input wire                          held_rs2_alloc_match_i,
    input wire [   `REG_ADDR_WIDTH-1:0] rd_addr,
    input wire [   `REG_ADDR_WIDTH-1:0] rs1_addr_i,
    input wire [   `REG_ADDR_WIDTH-1:0] rs2_addr_i,
    input wire                          rd_we,
    input wire                          rs1_re,
    input wire                          rs2_re,
    input wire [`EX_INFO_BUS_WIDTH-1:0] ex_info_bus,
    input wire                          inst_valid_i,
    input wire                          is_mem_inst_i,
    input wire                          is_mem_store_i,
    input wire                          bjp_cond_compare_i,
    input wire                          full_barrier_i,
    input wire [(1 << `COMMIT_ID_WIDTH)-1:0] agu_forward_valid_i,
    input wire                          lsu_load_bypass_i,
    input wire                          lsu_load_bypass_commit_now_i,
    input wire [`COMMIT_ID_WIDTH-1:0]   lsu_load_bypass_id_i,
    input wire                          mul_bypass_i,
    input wire [`COMMIT_ID_WIDTH-1:0]   mul_bypass_id_i,

    // 实际发射/分配指令信息
    input wire [   `REG_ADDR_WIDTH-1:0] alloc_rd_addr_i,
    input wire                          alloc_rd_we_i,
    input wire [`EX_INFO_BUS_WIDTH-1:0] alloc_ex_info_bus_i,

    // 长指令完成信号
    input wire                        commit_valid_i,
    input wire [`COMMIT_ID_WIDTH-1:0] commit_id_i,

    // 控制信号
    input wire flush_pop_i,

    output wire [`COMMIT_ID_WIDTH-1:0] commit_id_o,
    output wire long_inst_atom_lock_o,
    output wire non_alu_busy_o,
    output wire [`BYPASS_SRC_WIDTH-1:0] bypass_src_op1_o,
    output wire [`BYPASS_SRC_WIDTH-1:0] bypass_src_op2_o,
    output wire bypass_bank_op1_o,
    output wire bypass_bank_op2_o,
    output wire alu_result_bank_o,

    // 乱序发射队列使用的显式相关信息
    output wire waw_hazard_o,
    output wire waw_blocked_o,
    output wire fifo_full_o,
    output wire struct_hazard_o,
    output wire barrier_hazard_o,
    output wire raw_hazard_o,
    output wire hazard_blocked_o,
    output wire rs1_dep_blocked_o,
    output wire rs2_dep_blocked_o,
    output wire agu_forward_op1_o,
    output wire agu_forward_candidate_op1_o,
    output wire rs1_dep_valid_o,
    output wire [`COMMIT_ID_WIDTH-1:0] rs1_dep_id_o,
    output wire rs1_dep_has_older_o,
    output wire rs2_dep_valid_o,
    output wire [`COMMIT_ID_WIDTH-1:0] rs2_dep_id_o,
    output wire rs2_dep_has_older_o,

    // 供 WBU 使用的 P3 传输编号和架构有效状态，带寄存配置保持原有接口行为
    output wire [(1 << `COMMIT_ID_WIDTH)-1:0] stage3_arch_live_o,
    // P3 写回查询根据选中的传输编号读取目的寄存器地址
    // 该接口只传递传输编号、有效状态和目的寄存器地址，带寄存配置继续使用结果来源携带的写地址
    input wire                         stage3_tag_query_valid_i,
    input wire [`COMMIT_ID_WIDTH-1:0]  stage3_tag_query_id_i,
    output wire                        stage3_tag_valid_o,
    output wire [`REG_ADDR_WIDTH-1:0]  stage3_tag_waddr_o
);

    localparam int FIFO_DEPTH = 4;
    localparam int REG_COUNT = (1 << `REG_ADDR_WIDTH);

    // 每个槽位保存一条未完成写回的最小信息，目的寄存器和提交号用于相关性查询
    reg [FIFO_DEPTH-1:0] fifo_valid;
    reg [`REG_ADDR_WIDTH-1:0] fifo_rd_addr [0:FIFO_DEPTH-1];
    // 分配后只保存 AGU 转发所需的 ALU 类别和 WAW 阻塞类别。
    // CSR/BJP/OTHER 不再建立顺序屏障状态，完整屏障仍由 fifo_valid 覆盖。
    reg [FIFO_DEPTH-1:0] fifo_is_alu;
    reg [FIFO_DEPTH-1:0] fifo_waw_block;

    // 四项 CAM 记分牌记录尚未完成的写回操作
    // 两张 LUTRAM 分别记录每个源寄存器最近分配的 commit_id，使两个源操作数能够并行查询
    // fifo_valid 和后续地址比较会排除已完成或已取消的旧记录
    (* ram_style = "distributed" *)
    // 每个源寄存器各有一份最近分配表，使两个源操作数可并行查询
    reg [`COMMIT_ID_WIDTH-1:0] latest_owner_rs1 [0:REG_COUNT-1];
    (* ram_style = "distributed" *)
    reg [`COMMIT_ID_WIDTH-1:0] latest_owner_rs2 [0:REG_COUNT-1];

    // 当前指令完成 RAW 和 WAW 检查后，HDU 才确认本次分配
    // HDU 将分配有效位、目的寄存器和 commit_id 寄存一拍，不直接驱动三张 LUTRAM 的写使能
    // 写表前，这些寄存器向两个查询端口提供最新 commit_id
    // 新分配在下一拍写入源寄存器查询表，从而缩短发射级的控制扇出
    reg                        owner_alloc_valid_q;
    reg [ `REG_ADDR_WIDTH-1:0] owner_alloc_addr_q;
    reg [`COMMIT_ID_WIDTH-1:0] owner_alloc_id_q;

    // 依赖 commit_id 与 ID 级输出对齐
    // HDU 将依赖有效位与 commit_id 分开保存
    // 完成或回滚只清除有效位，commit_id 仅在 ID 级推进或命中新增分配时更新
    reg [`COMMIT_ID_WIDTH-1:0] rs1_dep_id_q;
    reg [`COMMIT_ID_WIDTH-1:0] rs2_dep_id_q;
    reg                        rs1_dep_live_q;
    reg                        rs2_dep_live_q;

    reg       prev_fifo_push_valid;
    reg [`COMMIT_ID_WIDTH-1:0] prev_fifo_push_id;

    reg                          alu_alloc_bank;
    reg [FIFO_DEPTH-1:0]         alu_bank_owner_oh [0:1];
    reg [FIFO_DEPTH-1:0]         lsu_bank_owner_oh;
    reg [FIFO_DEPTH-1:0]         mul_bank_owner_oh;

    reg [FIFO_DEPTH-1:0] fifo_valid_n;
    reg [`REG_ADDR_WIDTH-1:0] fifo_rd_addr_n [0:FIFO_DEPTH-1];
    reg [FIFO_DEPTH-1:0] fifo_is_alu_n;
    reg [FIFO_DEPTH-1:0] fifo_waw_block_n;
    reg prev_fifo_push_valid_n;
    reg [`COMMIT_ID_WIDTH-1:0] prev_fifo_push_id_n;
    reg alu_alloc_bank_n;
    reg [FIFO_DEPTH-1:0] alu_bank_owner_oh_n [0:1];
    reg [FIFO_DEPTH-1:0] lsu_bank_owner_oh_n;
    reg [FIFO_DEPTH-1:0] mul_bank_owner_oh_n;

    integer owner_init_i;

    function automatic [FIFO_DEPTH-1:0] id_to_onehot(
        input [`COMMIT_ID_WIDTH-1:0] id
    );
        begin
            id_to_onehot = {{(FIFO_DEPTH-1){1'b0}}, 1'b1} << id;
        end
    endfunction

    function automatic [`COMMIT_ID_WIDTH-1:0] onehot_to_id(
        input [FIFO_DEPTH-1:0] value
    );
        begin
            // rs*_dep_oh_q 复位为零，每次更新只执行独热分配或清除
            // 两个或门即可表达该状态关系，不需要为不可达的多位有效状态保留优先级逻辑
            // 零值始终由 rs*_raw_base 屏蔽，依赖编号明确输出零
            onehot_to_id = {value[2] | value[3],
                            value[1] | value[3]};
        end
    endfunction
    initial begin
    // 最近分配表在仿真启动时置零，硬件实现依靠有效槽位过滤未定义表项
        for (owner_init_i = 0; owner_init_i < REG_COUNT;
             owner_init_i = owner_init_i + 1) begin
            latest_owner_rs1[owner_init_i] = {`COMMIT_ID_WIDTH{1'b0}};
            latest_owner_rs2[owner_init_i] = {`COMMIT_ID_WIDTH{1'b0}};
        end
    end

    // flush 与最近一次入队同时出现时，必须撤销该槽位，不能留下错误的寄存器依赖
    wire rollback_last_push = flush_pop_i && prev_fifo_push_valid;

    wire [FIFO_DEPTH-1:0] slot_free;
    genvar slot_i;
    // 空闲槽位按位并行计算，分配器可以在当前周期得到剩余记分牌容量
    generate
        for (slot_i = 0; slot_i < FIFO_DEPTH; slot_i = slot_i + 1) begin : free_slot_gen
            assign slot_free[slot_i] = !fifo_valid[slot_i];
        end
    endgenerate

    wire fifo_full_now = ~(|slot_free);
    // fifo_valid 与 fifo_full_r 在同一时钟沿保存 &fifo_valid_n，因此每个周期后的 fifo_full_r 都是四位有效状态的准确归约
    // 直接使用本地占用状态，使较晚的当前指令冒险判断远离另一个时序端点
    assign fifo_full_o = fifo_full_now;
    assign commit_id_o =
        slot_free[0] ? `COMMIT_ID_WIDTH'd0 :
        slot_free[1] ? `COMMIT_ID_WIDTH'd1 :
        slot_free[2] ? `COMMIT_ID_WIDTH'd2 :
        slot_free[3] ? `COMMIT_ID_WIDTH'd3 : `COMMIT_ID_WIDTH'd0;

    wire is_alu_inst = (ex_info_bus == `EX_INFO_ALU);
    wire is_mul_inst = (ex_info_bus == `EX_INFO_MUL);

    // owner_alloc_q 保存已确认但尚未写入 LUTRAM 的分配结果
    // 下一条指令可直接比较该寄存器，取得依赖 commit_id 和有效位
    // 因此无需额外的地址旁路寄存器
    // 当前时钟沿接收的分配会叠加到下一条 ID 级指令的查询结果中
    // 跳转地址修正会删除对应分配，后续查询不得再次看到已取消的 commit_id
    wire owner_alloc_rollback_match =
        rollback_last_push && (prev_fifo_push_id == owner_alloc_id_q);
    wire owner_alloc_live_q =
        owner_alloc_valid_q && !owner_alloc_rollback_match;
    wire next_rs1_owner_forward = owner_alloc_live_q &&
        (owner_alloc_addr_q == next_rs1_addr_i);
    wire next_rs2_owner_forward = owner_alloc_live_q &&
        (owner_alloc_addr_q == next_rs2_addr_i);
    wire [`COMMIT_ID_WIDTH-1:0] next_rs1_base_id =
        next_rs1_owner_forward ? owner_alloc_id_q :
        latest_owner_rs1[next_rs1_addr_i];
    wire [`COMMIT_ID_WIDTH-1:0] next_rs2_base_id =
        next_rs2_owner_forward ? owner_alloc_id_q :
        latest_owner_rs2[next_rs2_addr_i];

    wire next_rs1_base_live = fifo_valid[next_rs1_base_id] &&
        !(commit_valid_i && (commit_id_i == next_rs1_base_id)) &&
        !(rollback_last_push && (prev_fifo_push_id == next_rs1_base_id)) &&
        (fifo_rd_addr[next_rs1_base_id] == next_rs1_addr_i);
    wire next_rs2_base_live = fifo_valid[next_rs2_base_id] &&
        !(commit_valid_i && (commit_id_i == next_rs2_base_id)) &&
        !(rollback_last_push && (prev_fifo_push_id == next_rs2_base_id)) &&
        (fifo_rd_addr[next_rs2_base_id] == next_rs2_addr_i);

    wire alloc_valid = rd_we_valid && !alloc_cancel_i;
    wire sidecar_alloc_valid = alloc_valid && alloc_rd_we_i;
    wire [FIFO_DEPTH-1:0] alloc_slot_oh = id_to_onehot(commit_id_o);
    wire next_rs1_alloc_match = sidecar_alloc_valid &&
        (alloc_rd_addr_i == next_rs1_addr_i);
    wire next_rs2_alloc_match = sidecar_alloc_valid &&
        (alloc_rd_addr_i == next_rs2_addr_i);
    wire [`COMMIT_ID_WIDTH-1:0] next_rs1_dep_id =
        next_rs1_alloc_match ? commit_id_o : next_rs1_base_id;
    wire [`COMMIT_ID_WIDTH-1:0] next_rs2_dep_id =
        next_rs2_alloc_match ? commit_id_o : next_rs2_base_id;
    wire next_rs1_dep_live = next_rs1_alloc_match || next_rs1_base_live;
    wire next_rs2_dep_live = next_rs2_alloc_match || next_rs2_base_live;

    wire [FIFO_DEPTH-1:0] commit_oh = commit_valid_i ?
        id_to_onehot(commit_id_i) : {FIFO_DEPTH{1'b0}};
    wire [FIFO_DEPTH-1:0] rollback_oh = rollback_last_push ?
        id_to_onehot(prev_fifo_push_id) : {FIFO_DEPTH{1'b0}};
    // 普通 AXI 和 DTCM 结果已经与当前 WBU 对齐；热缓存结果只参与本拍操作数旁路
    wire lsu_bypass_commit_same = lsu_load_bypass_commit_now_i &&
        commit_valid_i && (lsu_load_bypass_id_i == commit_id_i);
    // 执行结果只能使用当前有效表项或当拍新建表项的编号。
    // 分配有效位已经由 IDU 的 reg_we 统一限定；因此 fifo_valid 本身就是
    // 唯一的已分配所有权依据，不必再把目的寄存器地址接入该热缓存旁路路径。
    wire lsu_bypass_has_owner =
        fifo_valid[lsu_load_bypass_id_i] ||
        (sidecar_alloc_valid &&
         (commit_id_o == lsu_load_bypass_id_i));
    // MUL/Zbc 的旁路有效位已在结果产生端排除 x0，且 P4/P5 结果不可能与其
    // 记分牌分配同拍返回；P3 使用独立的紧凑 HDU。因此寄存的槽有效位就是唯一所有权依据。
    // 避免把本拍分配和目的地址重新汇入四个 owner 状态 D 输入。
    wire mul_bypass_has_owner = fifo_valid[mul_bypass_id_i];
    // 提交编号始终从宽依赖查询中移除
    // 只有已寄存的普通 AXI 或 DTCM
    // 结果与当前 WBU 同编号时，才在各源操作数的本地 LSU 就绪判断中恢复可见性
    wire [FIFO_DEPTH-1:0] held_commit_kill_oh = commit_oh;
    // 移除 ID 级译码寄存器后，next_rs*_addr_i 是当前指令地址，而非上一拍保存的地址
    // 该配置直接查询写回关系表，owner_alloc_q 提供前一时钟沿接收的结果来源，并避开当前指令分配以防止自相关
    wire [FIFO_DEPTH-1:0] direct_rs1_dep_oh =
        next_rs1_base_live ? id_to_onehot(next_rs1_base_id) :
        {FIFO_DEPTH{1'b0}};
    wire [FIFO_DEPTH-1:0] direct_rs2_dep_oh =
        next_rs2_base_live ? id_to_onehot(next_rs2_base_id) :
        {FIFO_DEPTH{1'b0}};
    wire rs1_dep_visible_live;
    wire rs2_dep_visible_live;
    wire [FIFO_DEPTH-1:0] registered_rs1_dep_oh =
        rs1_dep_visible_live ? id_to_onehot(rs1_dep_id_q) :
        {FIFO_DEPTH{1'b0}};
    wire [FIFO_DEPTH-1:0] registered_rs2_dep_oh =
        rs2_dep_visible_live ? id_to_onehot(rs2_dep_id_q) :
        {FIFO_DEPTH{1'b0}};
    wire [FIFO_DEPTH-1:0] rs1_query_oh =
        (PIPELINE_STAGES == 4) ? direct_rs1_dep_oh :
        registered_rs1_dep_oh;
    wire [FIFO_DEPTH-1:0] rs2_query_oh =
        (PIPELINE_STAGES == 4) ? direct_rs2_dep_oh :
        registered_rs2_dep_oh;
    wire [FIFO_DEPTH-1:0] rs1_live_oh =
        rs1_query_oh & ~held_commit_kill_oh;
    wire [FIFO_DEPTH-1:0] rs2_live_oh =
        rs2_query_oh & ~held_commit_kill_oh;
    // 这两个单比特信号只恢复与当前 WBU 相同编号的 LSU 结果
    // 它们不改变独热依赖状态，因此 ALU、MUL 和所有未匹配的提交仍使用原有掩码
    wire rs1_lsu_commit_visible = lsu_bypass_commit_same &&
                                  (|(rs1_query_oh & commit_oh));
    wire rs2_lsu_commit_visible = lsu_bypass_commit_same &&
                                  (|(rs2_query_oh & commit_oh));
    // 带寄存配置已经保存编码后的编号，可直接用于 LSU、MUL 比较和数据选择
    // 不必把独热查询重新译码为相同的两位，直连 P4 配置保持原有独热编码器
    wire [`COMMIT_ID_WIDTH-1:0] rs1_latest_id =
        (PIPELINE_STAGES == 4) ? onehot_to_id(direct_rs1_dep_oh) :
        rs1_dep_id_q;
    wire [`COMMIT_ID_WIDTH-1:0] rs2_latest_id =
        (PIPELINE_STAGES == 4) ? onehot_to_id(direct_rs2_dep_oh) :
        rs2_dep_id_q;
    // 当前周期提交保持立即可见，与异步查询的结果一致
    // 回滚状态只在时钟沿变化，并由下方依赖编号和有效位更新反映
    wire rs1_latest_live = (|rs1_live_oh) || rs1_lsu_commit_visible;
    wire rs2_latest_live = (|rs2_live_oh) || rs2_lsu_commit_visible;

    // 译码保证 x0 的读写使能为低，避免在冒险组合逻辑中重复建立相同的五位非零比较
    wire rs1_raw_base = rs1_re && rs1_latest_live;
    wire rs2_raw_base = rs2_re && rs2_latest_live;

    wire [FIFO_DEPTH-1:0] alu_owner_oh =
        alu_bank_owner_oh[0] | alu_bank_owner_oh[1];
    wire rs1_alu_bank_bypass = rs1_raw_base &&
                               (|(rs1_live_oh & alu_owner_oh));
    wire rs2_alu_bank_bypass = rs2_raw_base &&
                               (|(rs2_live_oh & alu_owner_oh));
    // 依赖编号用于附带输出、FIFO 数据选择和两个临时外部旁路编号
    // 本块不将每个外部编号译为四位后重建两组四路交集
    // 依赖状态继续以独热位保存，因此无需重复比较写回编号
    wire rs1_lsu_live_bypass = rs1_raw_base && lsu_load_bypass_i &&
                               (rs1_latest_id == lsu_load_bypass_id_i);
    wire rs2_lsu_live_bypass = rs2_raw_base && lsu_load_bypass_i &&
                               (rs2_latest_id == lsu_load_bypass_id_i);
    wire rs1_lsu_bank_bypass = rs1_lsu_live_bypass ||
                               (rs1_raw_base &&
                                (|(rs1_live_oh & lsu_bank_owner_oh)));
    wire rs2_lsu_bank_bypass = rs2_lsu_live_bypass ||
                               (rs2_raw_base &&
                                (|(rs2_live_oh & lsu_bank_owner_oh)));
    wire rs1_mul_live_bypass = rs1_raw_base && mul_bypass_i &&
                               (rs1_latest_id == mul_bypass_id_i);
    wire rs2_mul_live_bypass = rs2_raw_base && mul_bypass_i &&
                               (rs2_latest_id == mul_bypass_id_i);
    wire rs1_mul_bank_bypass = rs1_mul_live_bypass ||
                               (rs1_raw_base &&
                                (|(rs1_live_oh & mul_bank_owner_oh)));
    wire rs2_mul_bank_bypass = rs2_mul_live_bypass ||
                               (rs2_raw_base &&
                                (|(rs2_live_oh & mul_bank_owner_oh)));
    // 当前周期的 AGU 释放只服务固定延迟 ALU 结果来源，LSU 地址序列使用等待槽保存的 AGU 转发
    // 结果来源类别和依赖编号在转发地址有效前已经稳定，单独导出该选择
    // 发射模块可以提前选择匹配的并行热缓存查询，真正的发射就绪仍由有效位确认
    wire rs1_agu_forward_candidate =
        is_mem_inst_i && rs1_re && rs1_raw_base &&
        fifo_is_alu[rs1_latest_id];
    wire rs1_agu_forward = rs1_agu_forward_candidate &&
                           agu_forward_valid_i[rs1_latest_id];

    assign rs1_dep_valid_o = rs1_raw_base;
    assign rs2_dep_valid_o = rs2_raw_base;
    assign rs1_dep_id_o    = rs1_raw_base ? rs1_latest_id :
                             {`COMMIT_ID_WIDTH{1'b0}};
    assign rs2_dep_id_o    = rs2_raw_base ? rs2_latest_id :
                             {`COMMIT_ID_WIDTH{1'b0}};

    // 发射模块关闭 BJP 的早期 ALU 旁路，因此该遗留扫描不参与功能使用
    assign rs1_dep_has_older_o = 1'b0;
    assign rs2_dep_has_older_o = 1'b0;

    // WAW 只阻塞位于 DIV、CSR 或 BJP 之后的目的寄存器
    // 这些寄存器已有有效写回来源时不会被替换，因为相同条件会阻止新的分配
    // 因此四个槽可并行覆盖全部 WAW 情况，无需增加第三张 LUTRAM 及其地址、commit_id 和有效位
    wire [FIFO_DEPTH-1:0] rd_waw_block_vec;
    genvar waw_i;
    // WAW 扫描逐槽比较当前目的寄存器，任何仍有效且地址相同的条目都会阻止新分配
    generate
        for (waw_i = 0; waw_i < FIFO_DEPTH; waw_i = waw_i + 1) begin : waw_scan_gen
            assign rd_waw_block_vec[waw_i] =
                rd_we &&
                fifo_valid[waw_i] &&
                !(commit_valid_i && (commit_id_i == waw_i)) &&
                (fifo_rd_addr[waw_i] == rd_addr) &&
                fifo_waw_block[waw_i];
        end
    endgenerate
    assign waw_hazard_o = |rd_waw_block_vec;

    // JALR 目标送入取指地址路径，因此其 RAW 依赖不使用 EXU 旁路；条件分支仍使用 ALU 比较旁路
    wire alu_src_op1 = (is_alu_inst || is_mul_inst || bjp_cond_compare_i) &&
                       rs1_alu_bank_bypass;
    wire alu_src_op2 = (is_alu_inst || is_mul_inst ||
                        bjp_cond_compare_i || is_mem_store_i) &&
                       rs2_alu_bank_bypass;
    wire lsu_src_op1 = (is_alu_inst || is_mul_inst || bjp_cond_compare_i) &&
                       rs1_lsu_bank_bypass;
    wire lsu_src_op2 = (is_alu_inst || bjp_cond_compare_i ||
                        is_mul_inst || is_mem_store_i) &&
                       rs2_lsu_bank_bypass;
    // A same-cycle MUL result has not reached mul_bank0 yet.  Stores must
    // wait for the registered bank value; ALU and MUL consumers retain their
    // ordinary same-cycle bypass.
    wire mul_src_op1 = (is_alu_inst || is_mul_inst) && rs1_mul_bank_bypass;
    wire mul_src_op2 = (is_alu_inst || is_mul_inst) &&
                       rs2_mul_bank_bypass;

    wire rs1_exu_bypass_ready = alu_src_op1 || lsu_src_op1 || mul_src_op1;
    wire rs2_exu_bypass_ready = alu_src_op2 || lsu_src_op2 || mul_src_op2;
    // PIPELINE_STAGES=3 时 hdu_select 选择 hdu_stage3_compact，故该带寄存实现仅服务四级及以上配置
    wire rs1_dep_ready = rs1_exu_bypass_ready || rs1_agu_forward;
    wire rs2_dep_ready = rs2_exu_bypass_ready;

    assign rs1_dep_blocked_o = rs1_raw_base && !rs1_dep_ready;
    assign rs2_dep_blocked_o = rs2_raw_base && !rs2_dep_ready;
    assign raw_hazard_o = inst_valid_i && (rs1_dep_blocked_o ||
                                           rs2_dep_blocked_o);
    assign agu_forward_op1_o = rs1_agu_forward;
    assign agu_forward_candidate_op1_o = rs1_agu_forward_candidate;

    wire alu_bank_op1 = rs1_alu_bank_bypass &&
                        (|(rs1_live_oh & alu_bank_owner_oh[1]));
    wire alu_bank_op2 = rs2_alu_bank_bypass &&
                        (|(rs2_live_oh & alu_bank_owner_oh[1]));
    assign bypass_src_op1_o = {
        lsu_src_op1 || mul_src_op1,
        !lsu_src_op1 && (mul_src_op1 || alu_src_op1)
    };
    assign bypass_src_op2_o = {
        lsu_src_op2 || mul_src_op2,
        !lsu_src_op2 && (mul_src_op2 || alu_src_op2)
    };
    assign bypass_bank_op1_o =
        (lsu_src_op1 || mul_src_op1) ? 1'b0 :
        alu_bank_op1;
    assign bypass_bank_op2_o =
        (lsu_src_op2 || mul_src_op2) ? 1'b0 :
        alu_bank_op2;
    assign alu_result_bank_o = alu_alloc_bank;

    wire alloc_is_alu = (alloc_ex_info_bus_i == `EX_INFO_ALU);
    wire alloc_waw_block = alloc_ex_info_bus_i[1] ||
                           (alloc_ex_info_bus_i == `EX_INFO_BJP);

    wire alloc_alu_raw = alloc_valid &&
                         !fifo_full_now &&
                         ((alloc_ex_info_bus_i == `EX_INFO_ALU) ||
                         (alloc_ex_info_bus_i == `EX_INFO_BJP)) &&
                         alloc_rd_we_i;

    integer state_i;
    integer seq_i;

    // 组合下一状态同时处理提交、回滚、分配和旁路写回来源更新
    always_comb begin
        fifo_valid_n = fifo_valid;
        fifo_is_alu_n = fifo_is_alu;
        fifo_waw_block_n = fifo_waw_block;
        prev_fifo_push_valid_n = prev_fifo_push_valid;
        prev_fifo_push_id_n = prev_fifo_push_id;
        alu_alloc_bank_n = alu_alloc_bank;
        alu_bank_owner_oh_n[0] = alu_bank_owner_oh[0];
        alu_bank_owner_oh_n[1] = alu_bank_owner_oh[1];
        lsu_bank_owner_oh_n = lsu_bank_owner_oh;
        mul_bank_owner_oh_n = mul_bank_owner_oh;

        for (state_i = 0; state_i < FIFO_DEPTH; state_i = state_i + 1) begin
            fifo_rd_addr_n[state_i] = fifo_rd_addr[state_i];
        end

        if (commit_valid_i) begin
            fifo_valid_n[commit_id_i] = 1'b0;
            alu_bank_owner_oh_n[0] = alu_bank_owner_oh_n[0] & ~commit_oh;
            alu_bank_owner_oh_n[1] = alu_bank_owner_oh_n[1] & ~commit_oh;
            lsu_bank_owner_oh_n = lsu_bank_owner_oh_n & ~commit_oh;
            mul_bank_owner_oh_n = mul_bank_owner_oh_n & ~commit_oh;
            if (prev_fifo_push_valid && (prev_fifo_push_id == commit_id_i)) begin
                prev_fifo_push_valid_n = 1'b0;
            end
        end

        if (rollback_last_push) begin
            fifo_valid_n[prev_fifo_push_id] = 1'b0;
            alu_bank_owner_oh_n[0] = alu_bank_owner_oh_n[0] & ~rollback_oh;
            alu_bank_owner_oh_n[1] = alu_bank_owner_oh_n[1] & ~rollback_oh;
            lsu_bank_owner_oh_n = lsu_bank_owner_oh_n & ~rollback_oh;
            mul_bank_owner_oh_n = mul_bank_owner_oh_n & ~rollback_oh;
            prev_fifo_push_valid_n = 1'b0;
        end

        // 本块写入目的寄存器和执行类别时，不使用当前指令的接收组合逻辑
        // FIFO 未满时，commit_id_o 指向空槽，因此可提前写入这些字段
        // fifo_valid 只在分配被接收后使字段生效，未接收的字段不会参与相关性判断
        if (!fifo_full_now) begin
            // 无条件保存原始目的寄存器地址；无写入和 x0 分配不会使 fifo_valid 置位，
            // 因此不会更新 latest_owner 或参与任何依赖查询。
            // 不需要为不可见的地址数据增加额外规范化逻辑，以免在所有 FIFO 地址位前加入较晚写使能和刷新选择
            fifo_rd_addr_n[commit_id_o] = alloc_rd_addr_i;
            fifo_is_alu_n[commit_id_o] = alloc_is_alu;
            // WAW 只需保存 fifo_rd_we 附带的阻塞状态
            // 将 WAW 阻塞条件合入保存的类别位，可以移除四个目的寄存器地址触发器和一项扫描输入，不改变 RAW 写回来源和地址定义
            fifo_waw_block_n[commit_id_o] =
                alloc_rd_we_i && alloc_waw_block;
        end

        if (alloc_valid) begin
            fifo_valid_n[commit_id_o] = 1'b1;
            alu_bank_owner_oh_n[0] = alu_bank_owner_oh_n[0] & ~alloc_slot_oh;
            alu_bank_owner_oh_n[1] = alu_bank_owner_oh_n[1] & ~alloc_slot_oh;
            lsu_bank_owner_oh_n = lsu_bank_owner_oh_n & ~alloc_slot_oh;
            mul_bank_owner_oh_n = mul_bank_owner_oh_n & ~alloc_slot_oh;
            prev_fifo_push_valid_n = 1'b1;
            prev_fifo_push_id_n = commit_id_o;
        end

        if (alloc_alu_raw) begin
            alu_bank_owner_oh_n[alu_alloc_bank] = alloc_slot_oh;
            alu_alloc_bank_n = ~alu_alloc_bank;
        end

        // 集成核心中的 WBU 无条件接收 LSU 完成，完成周期的接收端直接使用 lsu_load_bypass_i
        // 下一周期由寄存的 WBU 提交接口提供相同数据，因此第三份一周期 LSU 写回副本不能更早提供操作数
        // 该副本会把完成有效状态反馈到宽记分牌；独立或替代写回接口关闭时，保留原有写回来源跟踪即可
        if (!LSU_BYPASS_COMMITS_NEXT_CYCLE &&
            lsu_load_bypass_i &&
            lsu_bypass_has_owner &&
            !(commit_valid_i && (commit_id_i == lsu_load_bypass_id_i))) begin
            lsu_bank_owner_oh_n = id_to_onehot(lsu_load_bypass_id_i);
        end

        if (mul_bypass_i && mul_bypass_has_owner &&
            !(commit_valid_i && (commit_id_i == mul_bypass_id_i))) begin
            mul_bank_owner_oh_n = id_to_onehot(mul_bypass_id_i);
        end

    end

    // 有效位和写回来源信息在同一时钟沿更新，避免下游看到与提交编号不匹配的数据
    // 主记分牌寄存器在同一时钟沿接收组合下一状态，提交和回滚不会留下过期槽位
    always_ff @(posedge clk or negedge rst_n) begin
        if (~rst_n) begin
            fifo_valid <= {FIFO_DEPTH{1'b0}};
            prev_fifo_push_valid <= 1'b0;
            alu_bank_owner_oh[0] <= {FIFO_DEPTH{1'b0}};
            alu_bank_owner_oh[1] <= {FIFO_DEPTH{1'b0}};
            lsu_bank_owner_oh <= {FIFO_DEPTH{1'b0}};
            mul_bank_owner_oh <= {FIFO_DEPTH{1'b0}};
            alu_alloc_bank <= 1'b0;
        end else begin
            fifo_valid <= fifo_valid_n;
            prev_fifo_push_valid <= prev_fifo_push_valid_n;
            alu_bank_owner_oh[0] <= alu_bank_owner_oh_n[0];
            alu_bank_owner_oh[1] <= alu_bank_owner_oh_n[1];
            lsu_bank_owner_oh <= lsu_bank_owner_oh_n;
            mul_bank_owner_oh <= mul_bank_owner_oh_n;
            alu_alloc_bank <= alu_alloc_bank_n;
        end
    end

    // 最近分配有效状态先在本地寄存，再写入两个源寄存器查询表以降低分配信号扇出
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            owner_alloc_valid_q <= 1'b0;
        end else begin
            // IDU 的 reg_we 是唯一的 x0 过滤边界；有效分配均有架构目的寄存器。
            // owner_valid 只捕获分配有效位，避免把地址零比较器重新引入该时序端点。
            owner_alloc_valid_q <= alloc_valid && alloc_rd_we_i;
        end
    end

    // owner_alloc_valid_q 为低时转发数据不会被使用
    // 只复位有效位即可达到相同功能，并避免地址和提交编号寄存器同时推断置位与复位
    // 写回关系表只在分配有效时更新；x0 已由 IDU 的 reg_we 排除。
    always_ff @(posedge clk) begin
        if (rst_n) begin
            owner_alloc_addr_q <= alloc_rd_addr_i;
            owner_alloc_id_q <= commit_id_o;
        end
    end

    // 约束是：有效时，每个依赖编号和有效位表示可见 ID 指令之前唯一的最新未完成结果来源
    // ID 推进时重新加载两字段，ID 保持时退休只清除有效状态，匹配分配安装新编号并优先于当前周期的清除
    // 该更新方式与独热编码的依赖编号和有效位定义一致
    wire rs1_dep_retire =
        (commit_valid_i && (commit_id_i == rs1_dep_id_q)) ||
        (rollback_last_push && (prev_fifo_push_id == rs1_dep_id_q));
    wire rs2_dep_retire =
        (commit_valid_i && (commit_id_i == rs2_dep_id_q)) ||
        (rollback_last_push && (prev_fifo_push_id == rs2_dep_id_q));

    // P5 增强预测模式使用单独寄存的结果来源状态，其余配置保持原有的直接依赖判断
    generate
        if ((PIPELINE_STAGES == 5) &&
            ENABLE_BPU_ENHANCED) begin : gen_p5_perf_sticky_retire
            // 完成和回滚先置位退休标记，不直接进入依赖有效位的组合逻辑
            // 退休标记会一直保留，直到 ID 级更新依赖 commit_id 或接收新的分配
            reg rs1_dep_retire_q;
            reg rs2_dep_retire_q;

            assign rs1_dep_visible_live =
                rs1_dep_live_q && !rs1_dep_retire_q;
            assign rs2_dep_visible_live =
                rs2_dep_live_q && !rs2_dep_retire_q;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    rs1_dep_id_q <= {`COMMIT_ID_WIDTH{1'b0}};
                    rs2_dep_id_q <= {`COMMIT_ID_WIDTH{1'b0}};
                    rs1_dep_live_q <= 1'b0;
                    rs2_dep_live_q <= 1'b0;
                    rs1_dep_retire_q <= 1'b0;
                    rs2_dep_retire_q <= 1'b0;
                end else if (id_payload_advance_i) begin
                    rs1_dep_id_q <= next_rs1_dep_id;
                    rs2_dep_id_q <= next_rs2_dep_id;
                    rs1_dep_live_q <= next_rs1_dep_live;
                    rs2_dep_live_q <= next_rs2_dep_live;
                    rs1_dep_retire_q <= 1'b0;
                    rs2_dep_retire_q <= 1'b0;
                end else begin
                    if (sidecar_alloc_valid && held_rs1_alloc_match_i) begin
                        rs1_dep_id_q <= commit_id_o;
                        rs1_dep_live_q <= 1'b1;
                        rs1_dep_retire_q <= 1'b0;
                    end else begin
                        rs1_dep_retire_q <=
                            rs1_dep_retire_q || rs1_dep_retire;
                    end
                    if (sidecar_alloc_valid && held_rs2_alloc_match_i) begin
                        rs2_dep_id_q <= commit_id_o;
                        rs2_dep_live_q <= 1'b1;
                        rs2_dep_retire_q <= 1'b0;
                    end else begin
                        rs2_dep_retire_q <=
                            rs2_dep_retire_q || rs2_dep_retire;
                    end
                end
            end
        end else begin : gen_default_dependency_sidecars
            assign rs1_dep_visible_live = rs1_dep_live_q;
            assign rs2_dep_visible_live = rs2_dep_live_q;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    rs1_dep_id_q <= {`COMMIT_ID_WIDTH{1'b0}};
                    rs2_dep_id_q <= {`COMMIT_ID_WIDTH{1'b0}};
                    rs1_dep_live_q <= 1'b0;
                    rs2_dep_live_q <= 1'b0;
                end else if (id_payload_advance_i) begin
                    rs1_dep_id_q <= next_rs1_dep_id;
                    rs2_dep_id_q <= next_rs2_dep_id;
                    rs1_dep_live_q <= next_rs1_dep_live;
                    rs2_dep_live_q <= next_rs2_dep_live;
                end else begin
                    if (rs1_dep_retire) begin
                        rs1_dep_live_q <= 1'b0;
                    end
                    if (rs2_dep_retire) begin
                        rs2_dep_live_q <= 1'b0;
                    end

                    // 当前指令已经接收后总会释放 ID，因此 ID 保持时的分配只能来自较早的等待指令
                    // 该指令已经寄存的相等位会在这里生效
                    if (sidecar_alloc_valid && held_rs1_alloc_match_i) begin
                        rs1_dep_id_q <= commit_id_o;
                        rs1_dep_live_q <= 1'b1;
                    end
                    if (sidecar_alloc_valid && held_rs2_alloc_match_i) begin
                        rs2_dep_id_q <= commit_id_o;
                        rs2_dep_live_q <= 1'b1;
                    end
                end
            end
        end
    endgenerate

    // 每个槽位的执行类别与 WAW 状态随新分配推进，供旁路和冲突检查使用
    always_ff @(posedge clk) begin
        prev_fifo_push_id <= prev_fifo_push_id_n;
        fifo_is_alu <= fifo_is_alu_n;
        fifo_waw_block <= fifo_waw_block_n;
        for (seq_i = 0; seq_i < FIFO_DEPTH; seq_i = seq_i + 1) begin
            fifo_rd_addr[seq_i] <= fifo_rd_addr_n[seq_i];
        end
    end

    // 使用普通时序块，因为上方分布式写回关系存储器还包含仿真初始化
    // 虽然 initial 只建立上电内容，always_ff 仍不允许另一个过程写入同一存储器
    always @(posedge clk) begin
        if (owner_alloc_live_q) begin
            latest_owner_rs1[owner_alloc_addr_q] <= owner_alloc_id_q;
            latest_owner_rs2[owner_alloc_addr_q] <= owner_alloc_id_q;
        end
    end

    wire scoreboard_busy = |fifo_valid;

    assign long_inst_atom_lock_o = scoreboard_busy;
    assign non_alu_busy_o = 1'b0;
    assign waw_blocked_o = inst_valid_i && waw_hazard_o;
    assign struct_hazard_o = inst_valid_i && rd_we && fifo_full_o;
    assign barrier_hazard_o =
        inst_valid_i && full_barrier_i && scoreboard_busy;
    assign hazard_blocked_o = raw_hazard_o || waw_blocked_o ||
                              struct_hazard_o || barrier_hazard_o;
    assign stage3_arch_live_o = {(1 << `COMMIT_ID_WIDTH){1'b0}};
    assign stage3_tag_valid_o = 1'b0;
    assign stage3_tag_waddr_o = `ZeroReg;

endmodule

// 配置选择器保留在本源文件中，使封装 IP 文件列表无需额外包含 RTL 成员
// 带寄存配置使用上方完整旁路感知记分牌，直连三级配置使用下方紧凑写回关系记分牌
// 选择器根据两源寄存器依赖编号和可用结果类型生成旁路编码
module hdu_select #(
    parameter int PIPELINE_STAGES = 5,
    parameter bit ENABLE_BPU_ENHANCED = 1'b0,
    parameter bit LSU_BYPASS_COMMITS_NEXT_CYCLE = 1'b0
) (
    input wire clk,
    input wire rst_n,
    input wire rd_we_valid,
    input wire alloc_cancel_i,
    input wire id_payload_advance_i,
    input wire [   `REG_ADDR_WIDTH-1:0] next_rs1_addr_i,
    input wire [   `REG_ADDR_WIDTH-1:0] next_rs2_addr_i,
    input wire held_rs1_alloc_match_i,
    input wire held_rs2_alloc_match_i,
    input wire [   `REG_ADDR_WIDTH-1:0] rd_addr,
    input wire [   `REG_ADDR_WIDTH-1:0] rs1_addr_i,
    input wire [   `REG_ADDR_WIDTH-1:0] rs2_addr_i,
    input wire rd_we,
    input wire rs1_re,
    input wire rs2_re,
    input wire [`EX_INFO_BUS_WIDTH-1:0] ex_info_bus,
    input wire inst_valid_i,
    input wire is_mem_inst_i,
    input wire is_mem_store_i,
    input wire bjp_cond_compare_i,
    input wire full_barrier_i,
    input wire [(1 << `COMMIT_ID_WIDTH)-1:0] agu_forward_valid_i,
    input wire lsu_load_bypass_i,
    input wire lsu_load_bypass_commit_now_i,
    input wire [`COMMIT_ID_WIDTH-1:0] lsu_load_bypass_id_i,
    input wire mul_bypass_i,
    input wire [`COMMIT_ID_WIDTH-1:0] mul_bypass_id_i,
    input wire [   `REG_ADDR_WIDTH-1:0] alloc_rd_addr_i,
    input wire alloc_rd_we_i,
    input wire [`EX_INFO_BUS_WIDTH-1:0] alloc_ex_info_bus_i,
    input wire commit_valid_i,
    input wire [`COMMIT_ID_WIDTH-1:0] commit_id_i,
    input wire commit_reg_we_i,
    input wire [   `REG_ADDR_WIDTH-1:0] commit_reg_waddr_i,
    input wire flush_pop_i,
    output wire [`COMMIT_ID_WIDTH-1:0] commit_id_o,
    output wire long_inst_atom_lock_o,
    output wire non_alu_busy_o,
    output wire [`BYPASS_SRC_WIDTH-1:0] bypass_src_op1_o,
    output wire [`BYPASS_SRC_WIDTH-1:0] bypass_src_op2_o,
    output wire bypass_bank_op1_o,
    output wire bypass_bank_op2_o,
    output wire alu_result_bank_o,
    output wire waw_hazard_o,
    output wire waw_blocked_o,
    output wire fifo_full_o,
    output wire struct_hazard_o,
    output wire barrier_hazard_o,
    output wire raw_hazard_o,
    output wire hazard_blocked_o,
    output wire rs1_dep_blocked_o,
    output wire rs2_dep_blocked_o,
    output wire agu_forward_op1_o,
    output wire agu_forward_candidate_op1_o,
    output wire rs1_dep_valid_o,
    output wire [`COMMIT_ID_WIDTH-1:0] rs1_dep_id_o,
    output wire rs1_dep_has_older_o,
    output wire rs2_dep_valid_o,
    output wire [`COMMIT_ID_WIDTH-1:0] rs2_dep_id_o,
    output wire rs2_dep_has_older_o,
    output wire [(1 << `COMMIT_ID_WIDTH)-1:0] stage3_arch_live_o,
    input wire                         stage3_tag_query_valid_i,
    input wire [`COMMIT_ID_WIDTH-1:0]  stage3_tag_query_id_i,
    output wire                        stage3_tag_valid_o,
    output wire [`REG_ADDR_WIDTH-1:0]  stage3_tag_waddr_o
);
    // P3 使用紧凑选择规则，其他流水配置可保留完整旁路来源编码
    generate
        if (PIPELINE_STAGES == 3) begin : gen_three_stage
            hdu_stage3_compact u_hdu (.*);
        end else begin : gen_registered
            hdu #(
                .PIPELINE_STAGES(PIPELINE_STAGES),
                .ENABLE_BPU_ENHANCED(ENABLE_BPU_ENHANCED),
                .LSU_BYPASS_COMMITS_NEXT_CYCLE(
                    LSU_BYPASS_COMMITS_NEXT_CYCLE)
            ) u_hdu (.*);
        end
    endgenerate
endmodule

// 直连 IF/EX/WB 配置使用四个传输编号，编号在 WBU 报告响应前保持占用，架构有效状态独立保存
// 刷新后的响应可以安全清空而不更新 GPR，P3 没有通用旁路网络，RAW 与 WAW 使用四项寄存器 CAM 而不是写回关系 RAM
// P3 紧凑冒险单元以小型 CAM 保存未完成目的寄存器和固定传输编号
module hdu_stage3_compact (
    input wire clk,
    input wire rst_n,
    input wire rd_we_valid,
    input wire alloc_cancel_i,
    input wire id_payload_advance_i,
    input wire [   `REG_ADDR_WIDTH-1:0] next_rs1_addr_i,
    input wire [   `REG_ADDR_WIDTH-1:0] next_rs2_addr_i,
    input wire held_rs1_alloc_match_i,
    input wire held_rs2_alloc_match_i,
    input wire [   `REG_ADDR_WIDTH-1:0] rd_addr,
    input wire [   `REG_ADDR_WIDTH-1:0] rs1_addr_i,
    input wire [   `REG_ADDR_WIDTH-1:0] rs2_addr_i,
    input wire rd_we,
    input wire rs1_re,
    input wire rs2_re,
    input wire [`EX_INFO_BUS_WIDTH-1:0] ex_info_bus,
    input wire inst_valid_i,
    input wire is_mem_inst_i,
    input wire is_mem_store_i,
    input wire bjp_cond_compare_i,
    input wire full_barrier_i,
    input wire [(1 << `COMMIT_ID_WIDTH)-1:0] agu_forward_valid_i,
    input wire lsu_load_bypass_i,
    input wire [`COMMIT_ID_WIDTH-1:0] lsu_load_bypass_id_i,
    input wire mul_bypass_i,
    input wire [`COMMIT_ID_WIDTH-1:0] mul_bypass_id_i,
    input wire [   `REG_ADDR_WIDTH-1:0] alloc_rd_addr_i,
    input wire alloc_rd_we_i,
    input wire [`EX_INFO_BUS_WIDTH-1:0] alloc_ex_info_bus_i,
    input wire commit_valid_i,
    input wire [`COMMIT_ID_WIDTH-1:0] commit_id_i,
    input wire commit_reg_we_i,
    input wire [   `REG_ADDR_WIDTH-1:0] commit_reg_waddr_i,
    input wire flush_pop_i,
    output wire [`COMMIT_ID_WIDTH-1:0] commit_id_o,
    output wire long_inst_atom_lock_o,
    output wire non_alu_busy_o,
    output wire [`BYPASS_SRC_WIDTH-1:0] bypass_src_op1_o,
    output wire [`BYPASS_SRC_WIDTH-1:0] bypass_src_op2_o,
    output wire bypass_bank_op1_o,
    output wire bypass_bank_op2_o,
    output wire alu_result_bank_o,
    output wire waw_hazard_o,
    output wire waw_blocked_o,
    output wire fifo_full_o,
    output wire struct_hazard_o,
    output wire barrier_hazard_o,
    output wire raw_hazard_o,
    output wire hazard_blocked_o,
    output wire rs1_dep_blocked_o,
    output wire rs2_dep_blocked_o,
    output wire agu_forward_op1_o,
    output wire agu_forward_candidate_op1_o,
    output wire rs1_dep_valid_o,
    output wire [`COMMIT_ID_WIDTH-1:0] rs1_dep_id_o,
    output wire rs1_dep_has_older_o,
    output wire rs2_dep_valid_o,
    output wire [`COMMIT_ID_WIDTH-1:0] rs2_dep_id_o,
    output wire rs2_dep_has_older_o,
    output wire [(1 << `COMMIT_ID_WIDTH)-1:0] stage3_arch_live_o,
    input wire                         stage3_tag_query_valid_i,
    input wire [`COMMIT_ID_WIDTH-1:0]  stage3_tag_query_id_i,
    output wire                        stage3_tag_valid_o,
    output wire [`REG_ADDR_WIDTH-1:0]  stage3_tag_waddr_o
);
    localparam int FIFO_DEPTH = (1 << `COMMIT_ID_WIDTH);
    reg [FIFO_DEPTH-1:0] slot_valid;
    reg [`REG_ADDR_WIDTH-1:0] slot_rd_addr [0:FIFO_DEPTH-1];
    reg [FIFO_DEPTH-1:0] arch_live;

    wire [FIFO_DEPTH-1:0] free_slots = ~slot_valid;
    assign fifo_full_o = ~(|free_slots);
    assign commit_id_o =
        free_slots[0] ? `COMMIT_ID_WIDTH'd0 :
        free_slots[1] ? `COMMIT_ID_WIDTH'd1 :
        free_slots[2] ? `COMMIT_ID_WIDTH'd2 :
        free_slots[3] ? `COMMIT_ID_WIDTH'd3 :
                        `COMMIT_ID_WIDTH'd0;

    // 传输编号在完成并清空对应槽位前不能复用，WBU 从同一编号表读取架构目的寄存器地址
    // 因而在此比较第二份结果来源携带地址既冗余，又会让全部五位地址进入完成组合逻辑
    // 被取消编号仍保持有效至该匹配将其清空，架构有效状态在下方独立保存
    wire commit_slot_match =
        commit_valid_i && slot_valid[commit_id_i];
    wire [FIFO_DEPTH-1:0] commit_slot_oh = commit_slot_match ?
        ({{(FIFO_DEPTH-1){1'b0}}, 1'b1} << commit_id_i) :
        {FIFO_DEPTH{1'b0}};

    // 完成结果在当前周期对 GPR 读端口可见，因此只从 RAW 和 WAW 查询中移除该完成编号
    // 下方 WBU 有效状态输出不能使用该掩码值：WBU 仍须在此沿写入完成的有效结果
    wire [FIFO_DEPTH-1:0] query_live_slots =
        arch_live & ~commit_slot_oh & {FIFO_DEPTH{!flush_pop_i}};
    wire [FIFO_DEPTH-1:0] rs1_cam_match;
    wire [FIFO_DEPTH-1:0] rs2_cam_match;
    wire [FIFO_DEPTH-1:0] rd_cam_match;
    genvar cam_slot;
    // CAM 每槽并行比较两源寄存器，避免读取端使用可变索引的宽表结构
    generate
        for (cam_slot = 0; cam_slot < FIFO_DEPTH;
             cam_slot = cam_slot + 1) begin : gen_destination_cam
            assign rs1_cam_match[cam_slot] =
                query_live_slots[cam_slot] && rs1_re &&
                (slot_rd_addr[cam_slot] == rs1_addr_i);
            assign rs2_cam_match[cam_slot] =
                query_live_slots[cam_slot] && rs2_re &&
                (slot_rd_addr[cam_slot] == rs2_addr_i);
            assign rd_cam_match[cam_slot] =
                query_live_slots[cam_slot] && rd_we &&
                (slot_rd_addr[cam_slot] == rd_addr);
        end
    endgenerate

    wire rs1_raw = |rs1_cam_match;
    wire rs2_raw = |rs2_cam_match;

    assign rs1_dep_valid_o = rs1_raw;
    assign rs2_dep_valid_o = rs2_raw;
    // 完整 WAW 阻塞使每个有效目的寄存器唯一；保留静态优先级编码器作为 CAM 结果的防御性规范化
    assign rs1_dep_id_o = !rs1_raw ? {`COMMIT_ID_WIDTH{1'b0}} :
                          rs1_cam_match[0] ? `COMMIT_ID_WIDTH'd0 :
                          rs1_cam_match[1] ? `COMMIT_ID_WIDTH'd1 :
                          rs1_cam_match[2] ? `COMMIT_ID_WIDTH'd2 :
                          rs1_cam_match[3] ? `COMMIT_ID_WIDTH'd3 :
                                              {`COMMIT_ID_WIDTH{1'b0}};
    assign rs2_dep_id_o = !rs2_raw ? {`COMMIT_ID_WIDTH{1'b0}} :
                          rs2_cam_match[0] ? `COMMIT_ID_WIDTH'd0 :
                          rs2_cam_match[1] ? `COMMIT_ID_WIDTH'd1 :
                          rs2_cam_match[2] ? `COMMIT_ID_WIDTH'd2 :
                          rs2_cam_match[3] ? `COMMIT_ID_WIDTH'd3 :
                                              {`COMMIT_ID_WIDTH{1'b0}};
    assign rs1_dep_blocked_o = rs1_raw;
    assign rs2_dep_blocked_o = rs2_raw;
    assign rs1_dep_has_older_o = 1'b0;
    assign rs2_dep_has_older_o = 1'b0;
    assign raw_hazard_o =
        inst_valid_i && (rs1_dep_blocked_o || rs2_dep_blocked_o);

    // 三级配置不会把当前依赖直接回送 EXU
    // 等待槽由已寄存写回或结果来源的显式旁路脉冲唤醒，因此当前 EXU 旁路选择器全部为常量
    assign bypass_src_op1_o = {`BYPASS_SRC_WIDTH{1'b0}};
    assign bypass_src_op2_o = {`BYPASS_SRC_WIDTH{1'b0}};
    assign bypass_bank_op1_o = 1'b0;
    assign bypass_bank_op2_o = 1'b0;

    assign agu_forward_candidate_op1_o = 1'b0;
    assign agu_forward_op1_o = 1'b0;

    assign waw_hazard_o = |rd_cam_match;
    assign waw_blocked_o = inst_valid_i && waw_hazard_o;

    wire scoreboard_busy = |slot_valid;

    assign long_inst_atom_lock_o = scoreboard_busy;
    assign non_alu_busy_o = 1'b0;
    assign struct_hazard_o = inst_valid_i && rd_we && fifo_full_o;
    assign barrier_hazard_o =
        inst_valid_i && full_barrier_i && scoreboard_busy;
    assign hazard_blocked_o =
        raw_hazard_o || waw_blocked_o ||
        struct_hazard_o || barrier_hazard_o;

    wire alloc_valid = rd_we_valid && !alloc_cancel_i;
    // IDU 的 rs*_re、rd_we 和分配有效位已统一过滤 x0；HDU 不重复比较地址零值。
    wire alloc_fire = alloc_valid && alloc_rd_we_i && !fifo_full_o;

    // P3 等待 WBU 写回，不选择 EXU 旁路结果数据
    assign alu_result_bank_o = 1'b0;
    // 该表用于传输编号查询，不用于架构有效状态查询
    // flush 清除 arch_live，但保留 slot_valid，直到观察到被取消响应并清空编号
    // 对读取进行有效控制，可以保护从未分配槽中的未初始化数据位
    wire stage3_tag_lookup_hit =
        stage3_tag_query_valid_i && slot_valid[stage3_tag_query_id_i];
    assign stage3_tag_valid_o = stage3_tag_lookup_hit;
    assign stage3_tag_waddr_o = stage3_tag_lookup_hit ?
        slot_rd_addr[stage3_tag_query_id_i] : `ZeroReg;
    // stage3_arch_live_o 不得屏蔽当前周期完成结果，WBU 需要用该状态决定结果是否可以写入通用寄存器
    assign stage3_arch_live_o =
        arch_live & {FIFO_DEPTH{!flush_pop_i}};

    // CAM 状态机处理分配、提交和 flush；传输编号释放后，槽位才能被后续指令复用
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            slot_valid <= {FIFO_DEPTH{1'b0}};
            arch_live <= {FIFO_DEPTH{1'b0}};
        end else begin
            if (commit_slot_match) begin
                slot_valid[commit_id_i] <= 1'b0;
                arch_live[commit_id_i] <= 1'b0;
            end

            if (alloc_fire) begin
                slot_valid[commit_id_o] <= 1'b1;
                arch_live[commit_id_o] <= 1'b1;
                slot_rd_addr[commit_id_o] <= alloc_rd_addr_i;
            end

            // flush 不会释放传输编号，因为对应响应仍会到达 WBU，必须在编号退休后才能复用
            // flush 只清除架构有效状态，从而抑制 RAW、WAW 和 GPR 写入
            if (flush_pop_i)
                arch_live <= {FIFO_DEPTH{1'b0}};
        end
    end

endmodule
