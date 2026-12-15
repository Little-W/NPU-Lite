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
// 模块名称: hdu
// 功能描述: 冒险检测单元（4 槽乱序发射记分牌，服务 P4/P5 流水线配置）
//           记分牌维护未完成写回的目的寄存器与提交编号（commit_id），为当前
//           指令判断 RAW/WAW/结构/屏障冒险，并选择 ALU/LSU/MUL 旁路来源与 bank。
// ============================================================================
module hdu #(
    parameter int PIPELINE_STAGES               = 5,     // 流水线级数（4 或 5）
    parameter bit ENABLE_BPU_ENHANCED           = 1'b0,  // 增强分支预测开关
    // 集成核心把每次 LSU 完成寄存到 WBU，并在下一周期通过提交接口提供相同数据
    parameter bit LSU_BYPASS_COMMITS_NEXT_CYCLE = 1'b0
) (
    input  logic                               clk,
    input  logic                               rst_n,

    // 查询指令与发射控制信息
    input  logic                               rd_we_valid,                 // 本拍尝试写入记分牌
    input  logic                               alloc_cancel_i,              // 本拍指令被取消/异常废弃
    input  logic                               id_payload_advance_i,        // ID 级推进信号
    input  logic [   `REG_ADDR_WIDTH-1:0]      next_rs1_addr_i,             // 下一条指令 rs1 地址
    input  logic [   `REG_ADDR_WIDTH-1:0]      next_rs2_addr_i,             // 下一条指令 rs2 地址
    input  logic                               held_rs1_alloc_match_i,      // ID 停顿时等待指令分配命中 rs1
    input  logic                               held_rs2_alloc_match_i,      // ID 停顿时等待指令分配命中 rs2
    input  logic [   `REG_ADDR_WIDTH-1:0]      rd_addr,                     // 当前指令目的寄存器地址
    input  logic [   `REG_ADDR_WIDTH-1:0]      rs1_addr_i,                  // 当前指令源寄存器 1 地址
    input  logic [   `REG_ADDR_WIDTH-1:0]      rs2_addr_i,                  // 当前指令源寄存器 2 地址
    input  logic                               rd_we,                       // 当前指令写寄存器使能
    input  logic                               rs1_re,                      // 当前指令读 rs1 使能
    input  logic                               rs2_re,                      // 当前指令读 rs2 使能
    input  logic [`EX_INFO_BUS_WIDTH-1:0]      ex_info_bus,                 // 当前指令执行单元类别
    input  logic                               inst_valid_i,                // 当前指令有效标志
    input  logic                               is_mem_inst_i,               // 当前指令为访存指令
    input  logic                               is_mem_store_i,              // 当前指令为存储指令
    input  logic                               bjp_cond_compare_i,          // 当前指令为条件分支比较
    input  logic                               full_barrier_i,              // 当前指令需要全记分牌屏障
    input  logic [(1 << `COMMIT_ID_WIDTH)-1:0] agu_forward_valid_i,         // AGU 早期结果有效位向量
    input  logic                               lsu_load_bypass_i,           // LSU 实时旁路有效
    input  logic                               lsu_load_bypass_commit_now_i,// LSU 旁路与本拍 WBU 提交对齐
    input  logic [  `COMMIT_ID_WIDTH-1:0]      lsu_load_bypass_id_i,        // LSU 实时旁路提交编号
    input  logic                               mul_bypass_i,                // MUL 实时旁路有效
    input  logic [  `COMMIT_ID_WIDTH-1:0]      mul_bypass_id_i,             // MUL 实时旁路提交编号

    // 实际发射/分配指令信息
    input  logic [   `REG_ADDR_WIDTH-1:0]      alloc_rd_addr_i,             // 分配目的寄存器地址
    input  logic                               alloc_rd_we_i,               // 分配写使能
    input  logic [`EX_INFO_BUS_WIDTH-1:0]      alloc_ex_info_bus_i,         // 分配执行单元类别

    // 长指令完成提交信号
    input  logic                               commit_valid_i,              // 提交有效
    input  logic [  `COMMIT_ID_WIDTH-1:0]      commit_id_i,                 // 提交编号

    // 流水线冲刷回滚信号
    input  logic                               flush_pop_i,                 // 冲刷并撤销最近一次分配

    // 分配与旁路输出
    output logic [  `COMMIT_ID_WIDTH-1:0]      commit_id_o,                 // 新分配的提交编号
    output logic                               long_inst_atom_lock_o,       // 记分牌忙锁（供 CLINT/原子判断）
    output logic                               non_alu_busy_o,              // 保留输出（恒 0）
    output logic [ `BYPASS_SRC_WIDTH-1:0]      bypass_src_op1_o,            // 操作数 1 旁路来源编码
    output logic [ `BYPASS_SRC_WIDTH-1:0]      bypass_src_op2_o,            // 操作数 2 旁路来源编码
    output logic                               bypass_bank_op1_o,           // 操作数 1 ALU 旁路 bank 选择
    output logic                               bypass_bank_op2_o,           // 操作数 2 ALU 旁路 bank 选择
    output logic                               alu_result_bank_o,           // 本拍 ALU 分配结果 bank

    // 冒险与依赖状态输出
    output logic                               waw_hazard_o,                // WAW 冒险原始标志
    output logic                               waw_blocked_o,               // WAW 冒险阻塞标志
    output logic                               fifo_full_o,                 // 记分牌槽位满标志
    output logic                               struct_hazard_o,             // 结构冒险阻塞标志
    output logic                               barrier_hazard_o,            // 屏障冒险阻塞标志
    output logic                               raw_hazard_o,                // RAW 冒险阻塞标志
    output logic                               hazard_blocked_o,            // 任意冒险汇总阻塞标志
    output logic                               rs1_dep_blocked_o,           // rs1 依赖未就绪阻塞
    output logic                               rs2_dep_blocked_o,           // rs2 依赖未就绪阻塞
    output logic                               agu_forward_op1_o,           // rs1 使用 AGU 转发
    output logic                               agu_forward_candidate_op1_o, // rs1 具备 AGU 转发候选条件
    output logic                               rs1_dep_valid_o,             // rs1 存在未提交依赖
    output logic [  `COMMIT_ID_WIDTH-1:0]      rs1_dep_id_o,                // rs1 依赖提交编号
    output logic                               rs1_dep_has_older_o,         // 保留输出（恒 0）
    output logic                               rs2_dep_valid_o,             // rs2 存在未提交依赖
    output logic [  `COMMIT_ID_WIDTH-1:0]      rs2_dep_id_o,                // rs2 依赖提交编号
    output logic                               rs2_dep_has_older_o,         // 保留输出（恒 0）

    // P3 专用接口（本模块仅服务 P4/P5，恒为常量）
    output logic [(1 << `COMMIT_ID_WIDTH)-1:0] stage3_arch_live_o,
    input  logic                               stage3_tag_query_valid_i,
    input  logic [  `COMMIT_ID_WIDTH-1:0]      stage3_tag_query_id_i,
    output logic                               stage3_tag_valid_o,
    output logic [   `REG_ADDR_WIDTH-1:0]      stage3_tag_waddr_o
);

    localparam int FIFO_DEPTH = 4;
    localparam int REG_COUNT  = (1 << `REG_ADDR_WIDTH);

    // ------------------------------------------------------------------------
    // 1. 4 槽记分牌状态寄存器与分布式最近分配表
    // ------------------------------------------------------------------------
    logic [FIFO_DEPTH-1:0]      fifo_valid;
    logic [`REG_ADDR_WIDTH-1:0] fifo_rd_addr [0:FIFO_DEPTH-1];
    // 分配后只保存 WAW 阻塞类别（AGU 转发已统一支持 ALU 与 LSU 结果）
    logic [FIFO_DEPTH-1:0]      fifo_waw_block;
    // 预合并各槽位有效位与 WAW 阻塞属性，缩短 rd_addr 比较链前级输入宽度
    logic [FIFO_DEPTH-1:0]      fifo_waw_active_q;

    // 两张分布式 LUTRAM 分别记录每个源寄存器最近分配的 commit_id，支持双源并行查询
    logic [`COMMIT_ID_WIDTH-1:0] latest_owner_rs1 [0:REG_COUNT-1];
    logic [`COMMIT_ID_WIDTH-1:0] latest_owner_rs2 [0:REG_COUNT-1];

    // 延迟一拍写 LUTRAM 的分配旁路寄存器，缩短发射级控制扇出
    logic                        owner_alloc_valid_q;
    logic [ `REG_ADDR_WIDTH-1:0] owner_alloc_addr_q;
    logic [`COMMIT_ID_WIDTH-1:0] owner_alloc_id_q;

    // 与 ID 级输出对齐的依赖寄存器（有效位与编号分离保存）
    logic [`COMMIT_ID_WIDTH-1:0] rs1_dep_id_q;
    logic [`COMMIT_ID_WIDTH-1:0] rs2_dep_id_q;
    logic                        rs1_dep_live_q;
    logic                        rs2_dep_live_q;

    // 最近一次入队槽位记录，用于 flush_pop_i 回滚
    logic                        prev_fifo_push_valid;
    logic [`COMMIT_ID_WIDTH-1:0] prev_fifo_push_id;

    // 旁路 bank 独热归属向量
    logic                        alu_alloc_bank;
    logic [FIFO_DEPTH-1:0]       alu_bank_owner_oh [0:1];
    logic [FIFO_DEPTH-1:0]       lsu_bank_owner_oh;
    logic [FIFO_DEPTH-1:0]       mul_bank_owner_oh;

    // 组合次态信号
    logic [FIFO_DEPTH-1:0]       fifo_valid_n;
    logic [ `REG_ADDR_WIDTH-1:0] fifo_rd_addr_n [0:FIFO_DEPTH-1];
    logic [FIFO_DEPTH-1:0]       fifo_waw_block_n;
    logic [FIFO_DEPTH-1:0]       fifo_waw_active_n;
    logic                        prev_fifo_push_valid_n;
    logic [`COMMIT_ID_WIDTH-1:0] prev_fifo_push_id_n;
    logic                        alu_alloc_bank_n;
    logic [FIFO_DEPTH-1:0]       alu_bank_owner_oh_n [0:1];
    logic [FIFO_DEPTH-1:0]       lsu_bank_owner_oh_n;
    logic [FIFO_DEPTH-1:0]       mul_bank_owner_oh_n;

    function automatic logic [FIFO_DEPTH-1:0] id_to_onehot(
        input logic [`COMMIT_ID_WIDTH-1:0] id
    );
        begin
            id_to_onehot = {{(FIFO_DEPTH-1){1'b0}}, 1'b1} << id;
        end
    endfunction

    function automatic logic [`COMMIT_ID_WIDTH-1:0] onehot_to_id(
        input logic [FIFO_DEPTH-1:0] value
    );
        begin
            // 独热输入直接用两路或门编码为 2 位 commit_id
            onehot_to_id = {value[2] | value[3], value[1] | value[3]};
        end
    endfunction

    // 仿真上电清零 LUTRAM；硬件依靠 fifo_valid 过滤未定义表项
    initial begin
        for (int owner_init_i = 0; owner_init_i < REG_COUNT; owner_init_i = owner_init_i + 1) begin
            latest_owner_rs1[owner_init_i] = {`COMMIT_ID_WIDTH{1'b0}};
            latest_owner_rs2[owner_init_i] = {`COMMIT_ID_WIDTH{1'b0}};
        end
    end

    // ------------------------------------------------------------------------
    // 2. 空闲槽位分配、提交/回滚独热掩码
    // ------------------------------------------------------------------------
    logic rollback_last_push;
    assign rollback_last_push = flush_pop_i && prev_fifo_push_valid;

    logic [FIFO_DEPTH-1:0] slot_free;
    assign slot_free = ~fifo_valid;

    logic fifo_full_now;
    assign fifo_full_now = ~(|slot_free);
    assign fifo_full_o   = fifo_full_now;
    assign commit_id_o   =
        slot_free[0] ? `COMMIT_ID_WIDTH'd0 :
        slot_free[1] ? `COMMIT_ID_WIDTH'd1 :
        slot_free[2] ? `COMMIT_ID_WIDTH'd2 :
        slot_free[3] ? `COMMIT_ID_WIDTH'd3 : `COMMIT_ID_WIDTH'd0;

    logic is_alu_inst;
    logic is_mul_inst;
    assign is_alu_inst = (ex_info_bus == `EX_INFO_ALU);
    assign is_mul_inst = (ex_info_bus == `EX_INFO_MUL);

    logic [FIFO_DEPTH-1:0] commit_oh;
    logic [FIFO_DEPTH-1:0] rollback_oh;
    logic [FIFO_DEPTH-1:0] retire_oh;
    logic [FIFO_DEPTH-1:0] fifo_valid_post_retire;
    assign commit_oh              = commit_valid_i ? id_to_onehot(commit_id_i) : {FIFO_DEPTH{1'b0}};
    assign rollback_oh            = rollback_last_push ? id_to_onehot(prev_fifo_push_id) : {FIFO_DEPTH{1'b0}};
    assign retire_oh              = commit_oh | rollback_oh;
    assign fifo_valid_post_retire = fifo_valid & ~retire_oh;

    // ------------------------------------------------------------------------
    // 3. 下一条指令依赖预查询（LUTRAM + owner_alloc_q 旁路 + 同拍分配叠加）
    // ------------------------------------------------------------------------
    logic owner_alloc_rollback_match;
    logic owner_alloc_live_q;
    logic next_rs1_owner_forward;
    logic next_rs2_owner_forward;
    logic [`COMMIT_ID_WIDTH-1:0] next_rs1_base_id;
    logic [`COMMIT_ID_WIDTH-1:0] next_rs2_base_id;

    assign owner_alloc_rollback_match = rollback_last_push && (prev_fifo_push_id == owner_alloc_id_q);
    assign owner_alloc_live_q         = owner_alloc_valid_q && !owner_alloc_rollback_match;
    assign next_rs1_owner_forward     = owner_alloc_live_q && (owner_alloc_addr_q == next_rs1_addr_i);
    assign next_rs2_owner_forward     = owner_alloc_live_q && (owner_alloc_addr_q == next_rs2_addr_i);
    assign next_rs1_base_id           = next_rs1_owner_forward ? owner_alloc_id_q : latest_owner_rs1[next_rs1_addr_i];
    assign next_rs2_base_id           = next_rs2_owner_forward ? owner_alloc_id_q : latest_owner_rs2[next_rs2_addr_i];

    // 使用统一掩码后的 fifo_valid_post_retire 判断基底槽位是否仍存活
    logic next_rs1_base_live;
    logic next_rs2_base_live;
    assign next_rs1_base_live = fifo_valid_post_retire[next_rs1_base_id] &&
                                (fifo_rd_addr[next_rs1_base_id] == next_rs1_addr_i);
    assign next_rs2_base_live = fifo_valid_post_retire[next_rs2_base_id] &&
                                (fifo_rd_addr[next_rs2_base_id] == next_rs2_addr_i);

    logic alloc_valid;
    logic sidecar_alloc_valid;
    logic [FIFO_DEPTH-1:0] alloc_slot_oh;
    logic next_rs1_alloc_match;
    logic next_rs2_alloc_match;
    logic [`COMMIT_ID_WIDTH-1:0] next_rs1_dep_id;
    logic [`COMMIT_ID_WIDTH-1:0] next_rs2_dep_id;
    logic next_rs1_dep_live;
    logic next_rs2_dep_live;

    assign alloc_valid          = rd_we_valid && !alloc_cancel_i;
    assign sidecar_alloc_valid  = alloc_valid && alloc_rd_we_i;
    assign alloc_slot_oh        = id_to_onehot(commit_id_o);
    assign next_rs1_alloc_match = sidecar_alloc_valid && (alloc_rd_addr_i == next_rs1_addr_i);
    assign next_rs2_alloc_match = sidecar_alloc_valid && (alloc_rd_addr_i == next_rs2_addr_i);
    assign next_rs1_dep_id      = next_rs1_alloc_match ? commit_id_o : next_rs1_base_id;
    assign next_rs2_dep_id      = next_rs2_alloc_match ? commit_id_o : next_rs2_base_id;
    assign next_rs1_dep_live    = next_rs1_alloc_match || next_rs1_base_live;
    assign next_rs2_dep_live    = next_rs2_alloc_match || next_rs2_base_live;

    // ------------------------------------------------------------------------
    // 4. 当前指令依赖解析与旁路就绪判定
    // ------------------------------------------------------------------------
    logic lsu_bypass_commit_same;
    logic lsu_bypass_has_owner;
    logic mul_bypass_has_owner;
    assign lsu_bypass_commit_same = lsu_load_bypass_commit_now_i && commit_valid_i &&
                                    (lsu_load_bypass_id_i == commit_id_i);
    assign lsu_bypass_has_owner   = fifo_valid[lsu_load_bypass_id_i] ||
                                    (sidecar_alloc_valid && (commit_id_o == lsu_load_bypass_id_i));
    assign mul_bypass_has_owner   = fifo_valid[mul_bypass_id_i];

    logic [FIFO_DEPTH-1:0] held_commit_kill_oh;
    assign held_commit_kill_oh = commit_oh;

    logic [FIFO_DEPTH-1:0] direct_rs1_dep_oh;
    logic [FIFO_DEPTH-1:0] direct_rs2_dep_oh;
    assign direct_rs1_dep_oh = next_rs1_base_live ? id_to_onehot(next_rs1_base_id) : {FIFO_DEPTH{1'b0}};
    assign direct_rs2_dep_oh = next_rs2_base_live ? id_to_onehot(next_rs2_base_id) : {FIFO_DEPTH{1'b0}};

    logic rs1_dep_visible_live;
    logic rs2_dep_visible_live;
    logic [`COMMIT_ID_WIDTH-1:0] rs1_eff_dep_id;
    logic [`COMMIT_ID_WIDTH-1:0] rs2_eff_dep_id;
    logic [FIFO_DEPTH-1:0] registered_rs1_dep_oh;
    logic [FIFO_DEPTH-1:0] registered_rs2_dep_oh;
    assign registered_rs1_dep_oh = rs1_dep_visible_live ? id_to_onehot(rs1_eff_dep_id) : {FIFO_DEPTH{1'b0}};
    assign registered_rs2_dep_oh = rs2_dep_visible_live ? id_to_onehot(rs2_eff_dep_id) : {FIFO_DEPTH{1'b0}};

    // P4 直连查询，P5 使用寄存后的依赖编号；直接基于 2-bit ID 比较提交命中，
    // 避免经 commit_oh -> live_oh -> bypass_src 多级往返拉长 WBU 提交到停顿控制的链路
    logic rs1_query_live;
    logic rs2_query_live;
    assign rs1_query_live = (PIPELINE_STAGES == 4) ? next_rs1_base_live : rs1_dep_visible_live;
    assign rs2_query_live = (PIPELINE_STAGES == 4) ? next_rs2_base_live : rs2_dep_visible_live;

    logic [`COMMIT_ID_WIDTH-1:0] rs1_latest_id;
    logic [`COMMIT_ID_WIDTH-1:0] rs2_latest_id;
    assign rs1_latest_id = (PIPELINE_STAGES == 4) ? next_rs1_base_id : rs1_eff_dep_id;
    assign rs2_latest_id = (PIPELINE_STAGES == 4) ? next_rs2_base_id : rs2_eff_dep_id;

    logic rs1_commit_hit_raw;
    logic rs2_commit_hit_raw;
    assign rs1_commit_hit_raw = commit_valid_i && (rs1_latest_id == commit_id_i);
    assign rs2_commit_hit_raw = commit_valid_i && (rs2_latest_id == commit_id_i);

    logic rs1_still_live;
    logic rs2_still_live;
    assign rs1_still_live = rs1_query_live && !rs1_commit_hit_raw;
    assign rs2_still_live = rs2_query_live && !rs2_commit_hit_raw;

    logic rs1_commit_hit;
    logic rs2_commit_hit;
    assign rs1_commit_hit = rs1_query_live && rs1_commit_hit_raw;
    assign rs2_commit_hit = rs2_query_live && rs2_commit_hit_raw;

    logic [FIFO_DEPTH-1:0] rs1_live_oh;
    logic [FIFO_DEPTH-1:0] rs2_live_oh;
    assign rs1_live_oh = ((PIPELINE_STAGES == 4) ? direct_rs1_dep_oh : registered_rs1_dep_oh) &
                         ~held_commit_kill_oh;
    assign rs2_live_oh = ((PIPELINE_STAGES == 4) ? direct_rs2_dep_oh : registered_rs2_dep_oh) &
                         ~held_commit_kill_oh;

    // 与当前 WBU 同编号的 LSU 结果保留本拍旁路可见性
    logic rs1_lsu_commit_visible;
    logic rs2_lsu_commit_visible;
    assign rs1_lsu_commit_visible = lsu_bypass_commit_same && rs1_commit_hit;
    assign rs2_lsu_commit_visible = lsu_bypass_commit_same && rs2_commit_hit;

    logic rs1_latest_live;
    logic rs2_latest_live;
    assign rs1_latest_live = rs1_still_live || rs1_lsu_commit_visible;
    assign rs2_latest_live = rs2_still_live || rs2_lsu_commit_visible;

    // 译码已保证 x0 的 rs*_re 为低，无需重复零比较
    logic rs1_raw_base;
    logic rs2_raw_base;
    assign rs1_raw_base = rs1_re && rs1_latest_live;
    assign rs2_raw_base = rs2_re && rs2_latest_live;

    logic [FIFO_DEPTH-1:0] alu_owner_oh;
    assign alu_owner_oh = alu_bank_owner_oh[0] | alu_bank_owner_oh[1];

    logic rs1_alu_owner_hit;
    logic rs2_alu_owner_hit;
    logic rs1_lsu_owner_hit;
    logic rs2_lsu_owner_hit;
    logic rs1_mul_owner_hit;
    logic rs2_mul_owner_hit;
    assign rs1_alu_owner_hit = alu_owner_oh[rs1_latest_id];
    assign rs2_alu_owner_hit = alu_owner_oh[rs2_latest_id];
    assign rs1_lsu_owner_hit = lsu_bank_owner_oh[rs1_latest_id];
    assign rs2_lsu_owner_hit = lsu_bank_owner_oh[rs2_latest_id];
    assign rs1_mul_owner_hit = mul_bank_owner_oh[rs1_latest_id];
    assign rs2_mul_owner_hit = mul_bank_owner_oh[rs2_latest_id];

    // rs*_still_live 已排除本拍 WBU 提交，不依赖 lsu_bypass_commit_same
    logic rs1_alu_bank_bypass;
    logic rs2_alu_bank_bypass;
    assign rs1_alu_bank_bypass = rs1_re && rs1_still_live && rs1_alu_owner_hit;
    assign rs2_alu_bank_bypass = rs2_re && rs2_still_live && rs2_alu_owner_hit;

    logic rs1_lsu_live_match;
    logic rs2_lsu_live_match;
    assign rs1_lsu_live_match = lsu_load_bypass_i && (rs1_latest_id == lsu_load_bypass_id_i);
    assign rs2_lsu_live_match = lsu_load_bypass_i && (rs2_latest_id == lsu_load_bypass_id_i);

    logic rs1_lsu_bank_bypass;
    logic rs2_lsu_bank_bypass;
    assign rs1_lsu_bank_bypass =
        rs1_re && (rs1_lsu_commit_visible ||
                   (rs1_still_live && (rs1_lsu_live_match || rs1_lsu_owner_hit)));
    assign rs2_lsu_bank_bypass =
        rs2_re && (rs2_lsu_commit_visible ||
                   (rs2_still_live && (rs2_lsu_live_match || rs2_lsu_owner_hit)));

    logic rs1_mul_live_match;
    logic rs2_mul_live_match;
    logic rs1_mul_bank_bypass;
    logic rs2_mul_bank_bypass;
    assign rs1_mul_live_match  = mul_bypass_i && (rs1_latest_id == mul_bypass_id_i);
    assign rs2_mul_live_match  = mul_bypass_i && (rs2_latest_id == mul_bypass_id_i);
    assign rs1_mul_bank_bypass = rs1_re && rs1_still_live && (rs1_mul_live_match || rs1_mul_owner_hit);
    assign rs2_mul_bank_bypass = rs2_re && rs2_still_live && (rs2_mul_live_match || rs2_mul_owner_hit);

    // AGU 早期结果转发判定（统一服务已就绪的 ALU/LSU 结果作为访存基址）
    logic rs1_agu_forward_candidate;
    logic rs1_agu_forward;
    assign rs1_agu_forward_candidate = is_mem_inst_i && rs1_re && rs1_still_live;
    assign rs1_agu_forward           = rs1_agu_forward_candidate && agu_forward_valid_i[rs1_latest_id];

    assign rs1_dep_valid_o     = rs1_raw_base;
    assign rs2_dep_valid_o     = rs2_raw_base;
    // 依赖编号直接输出寄存后的最新提交编号，由各消费端通过 rs*_dep_valid_o 或
    // agu_forward_candidate_op1_o 门控，避免 lsu_bypass_commit_same 串入 AGU 基址选择
    assign rs1_dep_id_o        = rs1_latest_id;
    assign rs2_dep_id_o        = rs2_latest_id;
    assign rs1_dep_has_older_o = 1'b0;
    assign rs2_dep_has_older_o = 1'b0;

    // ------------------------------------------------------------------------
    // 5. WAW 扫描（4 槽两级均衡比较树，commit_oh 与 rd_we 分别在 2/3 级合流）
    // ------------------------------------------------------------------------
    logic [FIFO_DEPTH-1:0] rd_waw_lo_eq;
    logic [FIFO_DEPTH-1:0] rd_waw_hi_eq;
    logic                  rd_waw_pair01;
    logic                  rd_waw_pair23;
    logic                  rd_waw_any_hit;
    always_comb begin
        for (int waw_i = 0; waw_i < FIFO_DEPTH; waw_i = waw_i + 1) begin
            rd_waw_lo_eq[waw_i] = (fifo_rd_addr[waw_i][2:0] == rd_addr[2:0]);
            rd_waw_hi_eq[waw_i] = fifo_waw_active_q[waw_i] && !commit_oh[waw_i] &&
                                  (fifo_rd_addr[waw_i][`REG_ADDR_WIDTH-1:3] == rd_addr[`REG_ADDR_WIDTH-1:3]);
        end
    end
    assign rd_waw_pair01  = (rd_waw_lo_eq[0] && rd_waw_hi_eq[0]) ||
                            (rd_waw_lo_eq[1] && rd_waw_hi_eq[1]);
    assign rd_waw_pair23  = (rd_waw_lo_eq[2] && rd_waw_hi_eq[2]) ||
                            (rd_waw_lo_eq[3] && rd_waw_hi_eq[3]);
    assign rd_waw_any_hit = rd_waw_pair01 || rd_waw_pair23;
    assign waw_hazard_o   = rd_we && rd_waw_any_hit;

    // ------------------------------------------------------------------------
    // 6. 旁路选择编码与 RAW 阻塞汇总
    // ------------------------------------------------------------------------
    logic rs1_can_lsu_bypass;
    logic rs2_can_lsu_bypass;
    assign rs1_can_lsu_bypass = is_alu_inst || is_mul_inst || bjp_cond_compare_i;
    assign rs2_can_lsu_bypass = is_alu_inst || is_mul_inst || bjp_cond_compare_i || is_mem_store_i;

    logic alu_src_op1, alu_src_op2;
    logic lsu_src_op1, lsu_src_op2;
    logic mul_src_op1, mul_src_op2;
    assign alu_src_op1 = rs1_can_lsu_bypass && rs1_alu_bank_bypass;
    assign alu_src_op2 = rs2_can_lsu_bypass && rs2_alu_bank_bypass;
    assign lsu_src_op1 = rs1_can_lsu_bypass && rs1_lsu_bank_bypass;
    assign lsu_src_op2 = rs2_can_lsu_bypass && rs2_lsu_bank_bypass;
    assign mul_src_op1 = (is_alu_inst || is_mul_inst) && rs1_mul_bank_bypass;
    assign mul_src_op2 = (is_alu_inst || is_mul_inst) && rs2_mul_bank_bypass;

    // 独立于 commit_valid_i/commit_id_i 与 mul_bypass 并行计算存活槽的就绪条件，
    // 晚到的 mul_bypass 在 dep_blocked_o 末级注入，缩短乘法旁路到发射仲裁的组合深度
    logic is_alu_or_mul;
    assign is_alu_or_mul = is_alu_inst || is_mul_inst;

    logic rs1_mul_bypass_hit;
    logic rs2_mul_bypass_hit;
    assign rs1_mul_bypass_hit = is_alu_or_mul && rs1_mul_live_match;
    assign rs2_mul_bypass_hit = is_alu_or_mul && rs2_mul_live_match;

    logic rs1_ready_if_live_no_mul;
    logic rs2_ready_if_live_no_mul;
    assign rs1_ready_if_live_no_mul =
        (rs1_can_lsu_bypass && (rs1_alu_owner_hit || rs1_lsu_owner_hit || rs1_lsu_live_match)) ||
        (is_alu_or_mul && rs1_mul_owner_hit) ||
        (is_mem_inst_i && agu_forward_valid_i[rs1_latest_id]);
    assign rs2_ready_if_live_no_mul =
        (rs2_can_lsu_bypass && (rs2_alu_owner_hit || rs2_lsu_owner_hit || rs2_lsu_live_match)) ||
        (is_alu_or_mul && rs2_mul_owner_hit);

    logic rs1_dep_blocked_no_mul;
    logic rs2_dep_blocked_no_mul;
    assign rs1_dep_blocked_no_mul =
        rs1_re && rs1_query_live &&
        (rs1_commit_hit_raw ? (!rs1_can_lsu_bypass && lsu_bypass_commit_same)
                            : !rs1_ready_if_live_no_mul);
    assign rs2_dep_blocked_no_mul =
        rs2_re && rs2_query_live &&
        (rs2_commit_hit_raw ? (!rs2_can_lsu_bypass && lsu_bypass_commit_same)
                            : !rs2_ready_if_live_no_mul);

    assign rs1_dep_blocked_o =
        rs1_dep_blocked_no_mul && (rs1_commit_hit_raw || !rs1_mul_bypass_hit);
    assign rs2_dep_blocked_o =
        rs2_dep_blocked_no_mul && (rs2_commit_hit_raw || !rs2_mul_bypass_hit);
    assign raw_hazard_o                = inst_valid_i && (rs1_dep_blocked_o || rs2_dep_blocked_o);
    assign agu_forward_op1_o           = rs1_agu_forward;
    assign agu_forward_candidate_op1_o = rs1_agu_forward_candidate;

    logic alu_bank_op1;
    logic alu_bank_op2;
    assign alu_bank_op1 = rs1_alu_bank_bypass && (|(rs1_live_oh & alu_bank_owner_oh[1]));
    assign alu_bank_op2 = rs2_alu_bank_bypass && (|(rs2_live_oh & alu_bank_owner_oh[1]));

    assign bypass_src_op1_o  = {lsu_src_op1 || mul_src_op1, !lsu_src_op1 && (mul_src_op1 || alu_src_op1)};
    assign bypass_src_op2_o  = {lsu_src_op2 || mul_src_op2, !lsu_src_op2 && (mul_src_op2 || alu_src_op2)};
    assign bypass_bank_op1_o = (lsu_src_op1 || mul_src_op1) ? 1'b0 : alu_bank_op1;
    assign bypass_bank_op2_o = (lsu_src_op2 || mul_src_op2) ? 1'b0 : alu_bank_op2;
    assign alu_result_bank_o = alu_alloc_bank;

    // ------------------------------------------------------------------------
    // 7. 记分牌次态组合逻辑（统一 clear_bank_oh 掩码与 4 槽显式循环）
    // ------------------------------------------------------------------------
    logic alloc_waw_block;
    logic alloc_alu_raw;
    assign alloc_waw_block = alloc_ex_info_bus_i[1] || (alloc_ex_info_bus_i == `EX_INFO_BJP);
    assign alloc_alu_raw   = alloc_valid && !fifo_full_now &&
                             ((alloc_ex_info_bus_i == `EX_INFO_ALU) || (alloc_ex_info_bus_i == `EX_INFO_BJP)) &&
                             alloc_rd_we_i;

    logic [FIFO_DEPTH-1:0] alloc_set_oh;
    logic [FIFO_DEPTH-1:0] clear_bank_oh;
    assign alloc_set_oh  = alloc_valid ? alloc_slot_oh : {FIFO_DEPTH{1'b0}};
    assign clear_bank_oh = retire_oh | alloc_set_oh;

    always_comb begin
        // 槽位有效位：先清除提交与回滚槽，再置位新分配槽
        fifo_valid_n = fifo_valid_post_retire | alloc_set_oh;

        // 4 槽目的寄存器与属性字段：未满时对选中空槽提前写入，减少晚到控制依赖
        for (int state_i = 0; state_i < FIFO_DEPTH; state_i = state_i + 1) begin
            if (!fifo_full_now && alloc_slot_oh[state_i]) begin
                fifo_rd_addr_n[state_i]   = alloc_rd_addr_i;
                fifo_waw_block_n[state_i] = alloc_rd_we_i && alloc_waw_block;
            end else begin
                fifo_rd_addr_n[state_i]   = fifo_rd_addr[state_i];
                fifo_waw_block_n[state_i] = fifo_waw_block[state_i];
            end
        end

        fifo_waw_active_n = fifo_valid_n & fifo_waw_block_n;

        // 最近入队记录更新（顺序优先级：分配 > 回滚 > 提交清除 > 保持）
        prev_fifo_push_valid_n = prev_fifo_push_valid;
        prev_fifo_push_id_n    = prev_fifo_push_id;
        if (commit_valid_i && prev_fifo_push_valid && (prev_fifo_push_id == commit_id_i)) begin
            prev_fifo_push_valid_n = 1'b0;
        end
        if (rollback_last_push) begin
            prev_fifo_push_valid_n = 1'b0;
        end
        if (alloc_valid) begin
            prev_fifo_push_valid_n = 1'b1;
            prev_fifo_push_id_n    = commit_id_o;
        end

        // 各旁路 bank 归属向量：统一用 clear_bank_oh 清除旧条目，再按新分配/旁路置位
        alu_bank_owner_oh_n[0] = alu_bank_owner_oh[0] & ~clear_bank_oh;
        alu_bank_owner_oh_n[1] = alu_bank_owner_oh[1] & ~clear_bank_oh;
        lsu_bank_owner_oh_n    = lsu_bank_owner_oh & ~clear_bank_oh;
        mul_bank_owner_oh_n    = mul_bank_owner_oh & ~clear_bank_oh;
        alu_alloc_bank_n       = alu_alloc_bank;

        if (alloc_alu_raw) begin
            alu_bank_owner_oh_n[alu_alloc_bank] = alloc_slot_oh;
            alu_alloc_bank_n                    = ~alu_alloc_bank;
        end

        if (!LSU_BYPASS_COMMITS_NEXT_CYCLE &&
            lsu_load_bypass_i &&
            lsu_bypass_has_owner &&
            !commit_oh[lsu_load_bypass_id_i]) begin
            lsu_bank_owner_oh_n = id_to_onehot(lsu_load_bypass_id_i);
        end

        if (mul_bypass_i && mul_bypass_has_owner && !commit_oh[mul_bypass_id_i]) begin
            mul_bank_owner_oh_n = id_to_onehot(mul_bypass_id_i);
        end
    end

    // ------------------------------------------------------------------------
    // 8. 时序打拍寄存器更新
    // ------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fifo_valid           <= {FIFO_DEPTH{1'b0}};
            fifo_waw_active_q    <= {FIFO_DEPTH{1'b0}};
            prev_fifo_push_valid <= 1'b0;
            alu_bank_owner_oh[0] <= {FIFO_DEPTH{1'b0}};
            alu_bank_owner_oh[1] <= {FIFO_DEPTH{1'b0}};
            lsu_bank_owner_oh    <= {FIFO_DEPTH{1'b0}};
            mul_bank_owner_oh    <= {FIFO_DEPTH{1'b0}};
            alu_alloc_bank       <= 1'b0;
        end else begin
            fifo_valid           <= fifo_valid_n;
            fifo_waw_active_q    <= fifo_waw_active_n;
            prev_fifo_push_valid <= prev_fifo_push_valid_n;
            alu_bank_owner_oh[0] <= alu_bank_owner_oh_n[0];
            alu_bank_owner_oh[1] <= alu_bank_owner_oh_n[1];
            lsu_bank_owner_oh    <= lsu_bank_owner_oh_n;
            mul_bank_owner_oh    <= mul_bank_owner_oh_n;
            alu_alloc_bank       <= alu_alloc_bank_n;
        end
    end

    // 延迟写表有效位寄存
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            owner_alloc_valid_q <= 1'b0;
        end else begin
            owner_alloc_valid_q <= alloc_valid && alloc_rd_we_i;
        end
    end

    // 延迟写表地址与编号（仅由 owner_alloc_valid_q 门控有效，不复位）
    always_ff @(posedge clk) begin
        if (alloc_valid && alloc_rd_we_i) begin
            owner_alloc_addr_q <= alloc_rd_addr_i;
            owner_alloc_id_q   <= commit_id_o;
        end
    end

    // ID 级依赖退休判定（复用 retire_oh 掩码）
    logic rs1_dep_retire;
    logic rs2_dep_retire;
    assign rs1_dep_retire = retire_oh[rs1_eff_dep_id];
    assign rs2_dep_retire = retire_oh[rs2_eff_dep_id];

    // P5 增强预测模式使用粘滞退休标记，其余配置直接清除依赖有效位
    generate
        if (PIPELINE_STAGES == 5) begin : gen_p5_perf_sticky_retire
            logic                        rs1_dep_retire_q;
            logic                        rs2_dep_retire_q;
            logic                        rs1_held_override_q;
            logic                        rs2_held_override_q;
            logic [`COMMIT_ID_WIDTH-1:0] rs1_held_override_id_q;
            logic [`COMMIT_ID_WIDTH-1:0] rs2_held_override_id_q;
            logic                        rs1_held_alloc_hit;
            logic                        rs2_held_alloc_hit;

            assign rs1_held_alloc_hit   = sidecar_alloc_valid && held_rs1_alloc_match_i;
            assign rs2_held_alloc_hit   = sidecar_alloc_valid && held_rs2_alloc_match_i;
            assign rs1_eff_dep_id       = rs1_held_override_q ? rs1_held_override_id_q : rs1_dep_id_q;
            assign rs2_eff_dep_id       = rs2_held_override_q ? rs2_held_override_id_q : rs2_dep_id_q;
            assign rs1_dep_visible_live = (rs1_held_override_q || rs1_dep_live_q) && !rs1_dep_retire_q;
            assign rs2_dep_visible_live = (rs2_held_override_q || rs2_dep_live_q) && !rs2_dep_retire_q;

            // 主依赖寄存器仅以 id_payload_advance_i 为时钟使能，消除多条件 CE 逻辑级
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    rs1_dep_id_q   <= {`COMMIT_ID_WIDTH{1'b0}};
                    rs2_dep_id_q   <= {`COMMIT_ID_WIDTH{1'b0}};
                    rs1_dep_live_q <= 1'b0;
                    rs2_dep_live_q <= 1'b0;
                end else if (id_payload_advance_i) begin
                    rs1_dep_id_q   <= next_rs1_dep_id;
                    rs2_dep_id_q   <= next_rs2_dep_id;
                    rs1_dep_live_q <= next_rs1_dep_live;
                    rs2_dep_live_q <= next_rs2_dep_live;
                end
            end

            // 停顿期间的同拍分配覆盖编号仅依赖 rs*_held_alloc_hit，完全脱离 id_payload_advance_i
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    rs1_held_override_id_q <= {`COMMIT_ID_WIDTH{1'b0}};
                    rs2_held_override_id_q <= {`COMMIT_ID_WIDTH{1'b0}};
                end else begin
                    if (rs1_held_alloc_hit) begin
                        rs1_held_override_id_q <= commit_id_o;
                    end
                    if (rs2_held_alloc_hit) begin
                        rs2_held_override_id_q <= commit_id_o;
                    end
                end
            end

            // 覆盖标志与粘滞退休标志无 CE 门控，id_payload_advance_i 仅经单级 LUT 驱动 D 端
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    rs1_held_override_q <= 1'b0;
                    rs2_held_override_q <= 1'b0;
                    rs1_dep_retire_q    <= 1'b0;
                    rs2_dep_retire_q    <= 1'b0;
                end else begin
                    rs1_held_override_q <= !id_payload_advance_i && (rs1_held_override_q || rs1_held_alloc_hit);
                    rs2_held_override_q <= !id_payload_advance_i && (rs2_held_override_q || rs2_held_alloc_hit);
                    rs1_dep_retire_q    <= !id_payload_advance_i && !rs1_held_alloc_hit && (rs1_dep_retire_q || rs1_dep_retire);
                    rs2_dep_retire_q    <= !id_payload_advance_i && !rs2_held_alloc_hit && (rs2_dep_retire_q || rs2_dep_retire);
                end
            end
        end else begin : gen_default_dependency_sidecars
            assign rs1_eff_dep_id       = rs1_dep_id_q;
            assign rs2_eff_dep_id       = rs2_dep_id_q;
            assign rs1_dep_visible_live = rs1_dep_live_q;
            assign rs2_dep_visible_live = rs2_dep_live_q;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    rs1_dep_id_q   <= {`COMMIT_ID_WIDTH{1'b0}};
                    rs2_dep_id_q   <= {`COMMIT_ID_WIDTH{1'b0}};
                    rs1_dep_live_q <= 1'b0;
                    rs2_dep_live_q <= 1'b0;
                end else if (id_payload_advance_i) begin
                    rs1_dep_id_q   <= next_rs1_dep_id;
                    rs2_dep_id_q   <= next_rs2_dep_id;
                    rs1_dep_live_q <= next_rs1_dep_live;
                    rs2_dep_live_q <= next_rs2_dep_live;
                end else begin
                    if (rs1_dep_retire) begin
                        rs1_dep_live_q <= 1'b0;
                    end
                    if (rs2_dep_retire) begin
                        rs2_dep_live_q <= 1'b0;
                    end
                    if (sidecar_alloc_valid && held_rs1_alloc_match_i) begin
                        rs1_dep_id_q   <= commit_id_o;
                        rs1_dep_live_q <= 1'b1;
                    end
                    if (sidecar_alloc_valid && held_rs2_alloc_match_i) begin
                        rs2_dep_id_q   <= commit_id_o;
                        rs2_dep_live_q <= 1'b1;
                    end
                end
            end
        end
    endgenerate

    // 4 槽数据与属性寄存器（由 fifo_valid 门控，不复位）
    always_ff @(posedge clk) begin
        prev_fifo_push_id <= prev_fifo_push_id_n;
        fifo_waw_block    <= fifo_waw_block_n;
        for (int seq_i = 0; seq_i < FIFO_DEPTH; seq_i = seq_i + 1) begin
            fifo_rd_addr[seq_i] <= fifo_rd_addr_n[seq_i];
        end
    end

    // 分布式最近分配表更新（不复位，由有效标志门控读取，便于综合推断分布式 RAM）
    always @(posedge clk) begin
        if (owner_alloc_live_q) begin
            latest_owner_rs1[owner_alloc_addr_q] <= owner_alloc_id_q;
            latest_owner_rs2[owner_alloc_addr_q] <= owner_alloc_id_q;
        end
    end

    // ------------------------------------------------------------------------
    // 9. 汇总冒险输出与 P3 兼容常量输出
    // ------------------------------------------------------------------------
    logic scoreboard_busy;
    assign scoreboard_busy       = |fifo_valid;
    assign long_inst_atom_lock_o = scoreboard_busy;
    assign non_alu_busy_o        = 1'b0;
    assign waw_blocked_o         = inst_valid_i && rd_we && rd_waw_any_hit;
    assign struct_hazard_o       = inst_valid_i && rd_we && fifo_full_o;
    assign barrier_hazard_o      = inst_valid_i && full_barrier_i && scoreboard_busy;
    assign hazard_blocked_o      = raw_hazard_o || waw_blocked_o || struct_hazard_o || barrier_hazard_o;
    assign stage3_arch_live_o    = {(1 << `COMMIT_ID_WIDTH){1'b0}};
    assign stage3_tag_valid_o    = 1'b0;
    assign stage3_tag_waddr_o    = `ZeroReg;

endmodule

// ============================================================================
// 模块名称: hdu_select
// 功能描述: HDU 配置选择封装模块，按 PIPELINE_STAGES 隔离 P3 紧凑记分牌
//           与 P4/P5 完整旁路感知记分牌
// ============================================================================
module hdu_select #(
    parameter int PIPELINE_STAGES               = 5,
    parameter bit ENABLE_BPU_ENHANCED           = 1'b0,
    parameter bit LSU_BYPASS_COMMITS_NEXT_CYCLE = 1'b0
) (
    input  logic                               clk,
    input  logic                               rst_n,
    input  logic                               rd_we_valid,
    input  logic                               alloc_cancel_i,
    input  logic                               id_payload_advance_i,
    input  logic [   `REG_ADDR_WIDTH-1:0]      next_rs1_addr_i,
    input  logic [   `REG_ADDR_WIDTH-1:0]      next_rs2_addr_i,
    input  logic                               held_rs1_alloc_match_i,
    input  logic                               held_rs2_alloc_match_i,
    input  logic [   `REG_ADDR_WIDTH-1:0]      rd_addr,
    input  logic [   `REG_ADDR_WIDTH-1:0]      rs1_addr_i,
    input  logic [   `REG_ADDR_WIDTH-1:0]      rs2_addr_i,
    input  logic                               rd_we,
    input  logic                               rs1_re,
    input  logic                               rs2_re,
    input  logic [`EX_INFO_BUS_WIDTH-1:0]      ex_info_bus,
    input  logic                               inst_valid_i,
    input  logic                               is_mem_inst_i,
    input  logic                               is_mem_store_i,
    input  logic                               bjp_cond_compare_i,
    input  logic                               full_barrier_i,
    input  logic [(1 << `COMMIT_ID_WIDTH)-1:0] agu_forward_valid_i,
    input  logic                               lsu_load_bypass_i,
    input  logic                               lsu_load_bypass_commit_now_i,
    input  logic [  `COMMIT_ID_WIDTH-1:0]      lsu_load_bypass_id_i,
    input  logic                               mul_bypass_i,
    input  logic [  `COMMIT_ID_WIDTH-1:0]      mul_bypass_id_i,
    input  logic [   `REG_ADDR_WIDTH-1:0]      alloc_rd_addr_i,
    input  logic                               alloc_rd_we_i,
    input  logic [`EX_INFO_BUS_WIDTH-1:0]      alloc_ex_info_bus_i,
    input  logic                               commit_valid_i,
    input  logic [  `COMMIT_ID_WIDTH-1:0]      commit_id_i,
    input  logic                               commit_reg_we_i,
    input  logic [   `REG_ADDR_WIDTH-1:0]      commit_reg_waddr_i,
    input  logic                               flush_pop_i,
    output logic [  `COMMIT_ID_WIDTH-1:0]      commit_id_o,
    output logic                               long_inst_atom_lock_o,
    output logic                               non_alu_busy_o,
    output logic [ `BYPASS_SRC_WIDTH-1:0]      bypass_src_op1_o,
    output logic [ `BYPASS_SRC_WIDTH-1:0]      bypass_src_op2_o,
    output logic                               bypass_bank_op1_o,
    output logic                               bypass_bank_op2_o,
    output logic                               alu_result_bank_o,
    output logic                               waw_hazard_o,
    output logic                               waw_blocked_o,
    output logic                               fifo_full_o,
    output logic                               struct_hazard_o,
    output logic                               barrier_hazard_o,
    output logic                               raw_hazard_o,
    output logic                               hazard_blocked_o,
    output logic                               rs1_dep_blocked_o,
    output logic                               rs2_dep_blocked_o,
    output logic                               agu_forward_op1_o,
    output logic                               agu_forward_candidate_op1_o,
    output logic                               rs1_dep_valid_o,
    output logic [  `COMMIT_ID_WIDTH-1:0]      rs1_dep_id_o,
    output logic                               rs1_dep_has_older_o,
    output logic                               rs2_dep_valid_o,
    output logic [  `COMMIT_ID_WIDTH-1:0]      rs2_dep_id_o,
    output logic                               rs2_dep_has_older_o,
    output logic [(1 << `COMMIT_ID_WIDTH)-1:0] stage3_arch_live_o,
    input  logic                               stage3_tag_query_valid_i,
    input  logic [  `COMMIT_ID_WIDTH-1:0]      stage3_tag_query_id_i,
    output logic                               stage3_tag_valid_o,
    output logic [   `REG_ADDR_WIDTH-1:0]      stage3_tag_waddr_o
);
    generate
        if (PIPELINE_STAGES == 3) begin : gen_three_stage
            hdu_stage3_compact u_hdu (.*);
        end else begin : gen_registered
            hdu #(
                .PIPELINE_STAGES              (PIPELINE_STAGES),
                .ENABLE_BPU_ENHANCED          (ENABLE_BPU_ENHANCED),
                .LSU_BYPASS_COMMITS_NEXT_CYCLE(LSU_BYPASS_COMMITS_NEXT_CYCLE)
            ) u_hdu (.*);
        end
    endgenerate
endmodule

// ============================================================================
// 模块名称: hdu_stage3_compact
// 功能描述: P3 直连 3 级流水线紧凑冒险检测单元（4 槽 CAM + 架构有效位分离）
// ============================================================================
module hdu_stage3_compact (
    input  logic                               clk,
    input  logic                               rst_n,
    input  logic                               rd_we_valid,
    input  logic                               alloc_cancel_i,
    input  logic                               id_payload_advance_i,
    input  logic [   `REG_ADDR_WIDTH-1:0]      next_rs1_addr_i,
    input  logic [   `REG_ADDR_WIDTH-1:0]      next_rs2_addr_i,
    input  logic                               held_rs1_alloc_match_i,
    input  logic                               held_rs2_alloc_match_i,
    input  logic [   `REG_ADDR_WIDTH-1:0]      rd_addr,
    input  logic [   `REG_ADDR_WIDTH-1:0]      rs1_addr_i,
    input  logic [   `REG_ADDR_WIDTH-1:0]      rs2_addr_i,
    input  logic                               rd_we,
    input  logic                               rs1_re,
    input  logic                               rs2_re,
    input  logic [`EX_INFO_BUS_WIDTH-1:0]      ex_info_bus,
    input  logic                               inst_valid_i,
    input  logic                               is_mem_inst_i,
    input  logic                               is_mem_store_i,
    input  logic                               bjp_cond_compare_i,
    input  logic                               full_barrier_i,
    input  logic [(1 << `COMMIT_ID_WIDTH)-1:0] agu_forward_valid_i,
    input  logic                               lsu_load_bypass_i,
    input  logic [  `COMMIT_ID_WIDTH-1:0]      lsu_load_bypass_id_i,
    input  logic                               mul_bypass_i,
    input  logic [  `COMMIT_ID_WIDTH-1:0]      mul_bypass_id_i,
    input  logic [   `REG_ADDR_WIDTH-1:0]      alloc_rd_addr_i,
    input  logic                               alloc_rd_we_i,
    input  logic [`EX_INFO_BUS_WIDTH-1:0]      alloc_ex_info_bus_i,
    input  logic                               commit_valid_i,
    input  logic [  `COMMIT_ID_WIDTH-1:0]      commit_id_i,
    input  logic                               commit_reg_we_i,
    input  logic [   `REG_ADDR_WIDTH-1:0]      commit_reg_waddr_i,
    input  logic                               flush_pop_i,
    output logic [  `COMMIT_ID_WIDTH-1:0]      commit_id_o,
    output logic                               long_inst_atom_lock_o,
    output logic                               non_alu_busy_o,
    output logic [ `BYPASS_SRC_WIDTH-1:0]      bypass_src_op1_o,
    output logic [ `BYPASS_SRC_WIDTH-1:0]      bypass_src_op2_o,
    output logic                               bypass_bank_op1_o,
    output logic                               bypass_bank_op2_o,
    output logic                               alu_result_bank_o,
    output logic                               waw_hazard_o,
    output logic                               waw_blocked_o,
    output logic                               fifo_full_o,
    output logic                               struct_hazard_o,
    output logic                               barrier_hazard_o,
    output logic                               raw_hazard_o,
    output logic                               hazard_blocked_o,
    output logic                               rs1_dep_blocked_o,
    output logic                               rs2_dep_blocked_o,
    output logic                               agu_forward_op1_o,
    output logic                               agu_forward_candidate_op1_o,
    output logic                               rs1_dep_valid_o,
    output logic [  `COMMIT_ID_WIDTH-1:0]      rs1_dep_id_o,
    output logic                               rs1_dep_has_older_o,
    output logic                               rs2_dep_valid_o,
    output logic [  `COMMIT_ID_WIDTH-1:0]      rs2_dep_id_o,
    output logic                               rs2_dep_has_older_o,
    output logic [(1 << `COMMIT_ID_WIDTH)-1:0] stage3_arch_live_o,
    input  logic                               stage3_tag_query_valid_i,
    input  logic [  `COMMIT_ID_WIDTH-1:0]      stage3_tag_query_id_i,
    output logic                               stage3_tag_valid_o,
    output logic [   `REG_ADDR_WIDTH-1:0]      stage3_tag_waddr_o
);
    localparam int FIFO_DEPTH = (1 << `COMMIT_ID_WIDTH);

    logic [FIFO_DEPTH-1:0]      slot_valid;
    logic [`REG_ADDR_WIDTH-1:0] slot_rd_addr [0:FIFO_DEPTH-1];
    logic [FIFO_DEPTH-1:0]      arch_live;

    logic [FIFO_DEPTH-1:0] free_slots;
    assign free_slots  = ~slot_valid;
    assign fifo_full_o = ~(|free_slots);
    assign commit_id_o =
        free_slots[0] ? `COMMIT_ID_WIDTH'd0 :
        free_slots[1] ? `COMMIT_ID_WIDTH'd1 :
        free_slots[2] ? `COMMIT_ID_WIDTH'd2 :
        free_slots[3] ? `COMMIT_ID_WIDTH'd3 : `COMMIT_ID_WIDTH'd0;

    // 提交槽位独热掩码
    logic commit_slot_match;
    logic [FIFO_DEPTH-1:0] commit_slot_oh;
    assign commit_slot_match = commit_valid_i && slot_valid[commit_id_i];
    assign commit_slot_oh    = commit_slot_match ?
                               ({{(FIFO_DEPTH-1){1'b0}}, 1'b1} << commit_id_i) :
                               {FIFO_DEPTH{1'b0}};

    // 4 槽并行 CAM 匹配（排除本拍已提交槽与 flush 冲刷状态）
    logic [FIFO_DEPTH-1:0] query_live_slots;
    logic [FIFO_DEPTH-1:0] rs1_cam_match;
    logic [FIFO_DEPTH-1:0] rs2_cam_match;
    logic [FIFO_DEPTH-1:0] rd_cam_match;
    assign query_live_slots = arch_live & ~commit_slot_oh & {FIFO_DEPTH{!flush_pop_i}};

    always_comb begin
        for (int cam_slot = 0; cam_slot < FIFO_DEPTH; cam_slot = cam_slot + 1) begin
            rs1_cam_match[cam_slot] = query_live_slots[cam_slot] && rs1_re && (slot_rd_addr[cam_slot] == rs1_addr_i);
            rs2_cam_match[cam_slot] = query_live_slots[cam_slot] && rs2_re && (slot_rd_addr[cam_slot] == rs2_addr_i);
            rd_cam_match[cam_slot]  = query_live_slots[cam_slot] && rd_we  && (slot_rd_addr[cam_slot] == rd_addr);
        end
    end

    logic rs1_raw;
    logic rs2_raw;
    assign rs1_raw         = |rs1_cam_match;
    assign rs2_raw         = |rs2_cam_match;
    assign rs1_dep_valid_o = rs1_raw;
    assign rs2_dep_valid_o = rs2_raw;

    assign rs1_dep_id_o = !rs1_raw         ? {`COMMIT_ID_WIDTH{1'b0}} :
                          rs1_cam_match[0] ? `COMMIT_ID_WIDTH'd0 :
                          rs1_cam_match[1] ? `COMMIT_ID_WIDTH'd1 :
                          rs1_cam_match[2] ? `COMMIT_ID_WIDTH'd2 :
                          rs1_cam_match[3] ? `COMMIT_ID_WIDTH'd3 : {`COMMIT_ID_WIDTH{1'b0}};
    assign rs2_dep_id_o = !rs2_raw         ? {`COMMIT_ID_WIDTH{1'b0}} :
                          rs2_cam_match[0] ? `COMMIT_ID_WIDTH'd0 :
                          rs2_cam_match[1] ? `COMMIT_ID_WIDTH'd1 :
                          rs2_cam_match[2] ? `COMMIT_ID_WIDTH'd2 :
                          rs2_cam_match[3] ? `COMMIT_ID_WIDTH'd3 : {`COMMIT_ID_WIDTH{1'b0}};

    assign rs1_dep_blocked_o           = rs1_raw;
    assign rs2_dep_blocked_o           = rs2_raw;
    assign rs1_dep_has_older_o         = 1'b0;
    assign rs2_dep_has_older_o         = 1'b0;
    assign raw_hazard_o                = inst_valid_i && (rs1_dep_blocked_o || rs2_dep_blocked_o);
    assign bypass_src_op1_o            = {`BYPASS_SRC_WIDTH{1'b0}};
    assign bypass_src_op2_o            = {`BYPASS_SRC_WIDTH{1'b0}};
    assign bypass_bank_op1_o           = 1'b0;
    assign bypass_bank_op2_o           = 1'b0;
    assign agu_forward_candidate_op1_o = 1'b0;
    assign agu_forward_op1_o           = 1'b0;
    assign waw_hazard_o                = |rd_cam_match;
    assign waw_blocked_o               = inst_valid_i && waw_hazard_o;

    logic scoreboard_busy;
    assign scoreboard_busy       = |slot_valid;
    assign long_inst_atom_lock_o = scoreboard_busy;
    assign non_alu_busy_o        = 1'b0;
    assign struct_hazard_o       = inst_valid_i && rd_we && fifo_full_o;
    assign barrier_hazard_o      = inst_valid_i && full_barrier_i && scoreboard_busy;
    assign hazard_blocked_o      = raw_hazard_o || waw_blocked_o || struct_hazard_o || barrier_hazard_o;

    logic alloc_valid;
    logic alloc_fire;
    logic [FIFO_DEPTH-1:0] alloc_slot_oh;
    assign alloc_valid   = rd_we_valid && !alloc_cancel_i;
    assign alloc_fire    = alloc_valid && alloc_rd_we_i && !fifo_full_o;
    assign alloc_slot_oh = {{(FIFO_DEPTH-1){1'b0}}, 1'b1} << commit_id_o;

    // P3 写回编号查询输出
    assign alu_result_bank_o = 1'b0;
    logic stage3_tag_lookup_hit;
    assign stage3_tag_lookup_hit = stage3_tag_query_valid_i && slot_valid[stage3_tag_query_id_i];
    assign stage3_tag_valid_o    = stage3_tag_lookup_hit;
    assign stage3_tag_waddr_o    = stage3_tag_lookup_hit ? slot_rd_addr[stage3_tag_query_id_i] : `ZeroReg;
    assign stage3_arch_live_o    = arch_live & {FIFO_DEPTH{!flush_pop_i}};

    // CAM 状态机更新：flush 仅清 arch_live，不提前释放 slot_valid
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            slot_valid <= {FIFO_DEPTH{1'b0}};
            arch_live  <= {FIFO_DEPTH{1'b0}};
        end else begin
            slot_valid <= (slot_valid & ~commit_slot_oh) | (alloc_fire ? alloc_slot_oh : {FIFO_DEPTH{1'b0}});
            if (flush_pop_i) begin
                arch_live <= {FIFO_DEPTH{1'b0}};
            end else begin
                arch_live <= (arch_live & ~commit_slot_oh) | (alloc_fire ? alloc_slot_oh : {FIFO_DEPTH{1'b0}});
            end
        end
    end

    // 4 槽目的寄存器地址独立无复位打拍
    always_ff @(posedge clk) begin
        for (int s_i = 0; s_i < FIFO_DEPTH; s_i = s_i + 1) begin
            if (alloc_fire && alloc_slot_oh[s_i]) begin
                slot_rd_addr[s_i] <= alloc_rd_addr_i;
            end
        end
    end

endmodule
