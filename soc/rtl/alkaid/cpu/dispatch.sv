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

// 指令分发模块 - 将译码结果分发到各功能单元
// 发射级同时管理提交编号、旁路选择和可选访存热缓存表
// 相关性判断在指令进入执行级前完成，避免各执行单元重复比较寄存器编号
// 热缓存表只保存地址、字节掩码、提交编号和有效位等窄字段，关闭时不引入额外状态
// 热缓存命中控制不经过宽访存数据总线
module dispatch #(
    parameter int PIPELINE_STAGES         = 5,
    parameter bit ENABLE_RV64            = 1'b0,
    parameter bit ENABLE_ZBA             = 1'b0,
    parameter bit ENABLE_ZBB             = 1'b0,
    parameter bit ENABLE_ZBS             = 1'b0,
    parameter bit ENABLE_ZBC             = 1'b0,
    parameter bit ENABLE_C               = 1'b0,
    parameter bit ENABLE_A               = 1'b0,
    parameter bit ENABLE_MISALIGNED_DATA = 1'b0,
    parameter bit ENABLE_LSU_HOT_CACHE   = 1'b0,
    parameter int LSU_HOT_CACHE_DEPTH    = 2,
    parameter int LSU_HOT_CACHE_WAYS     = 1,
    parameter bit ENABLE_BPU_ENHANCED    = 1'b0
) (
    input wire                     clk,
    input wire                     rst_n,
    input wire [`CU_BUS_WIDTH-1:0] stall_flag_i, // 流水线 stall 标志

    // 指令有效信号输入
    input wire inst_valid_i,
    // 非法指令信号输入
    input wire illegal_inst_i,

    // 输入译码信息总线和立即数
    input wire [  `DECINFO_WIDTH-1:0] dec_info_bus_i,
    input wire [ `REG_DATA_WIDTH-1:0] dec_imm_i,
    input wire [`INST_ADDR_WIDTH-1:0] dec_pc_i,
    input wire [`INST_DATA_WIDTH-1:0] inst_i,
    input wire                        inst_len_2_i,
    input wire [ `REG_DATA_WIDTH-1:0] rs1_rdata_i,
    // GPR 原始读值尚未经过 x0 处理和当前周期写回选择
    // 热缓存表会并行检查该值以及 WBU 各路候选写回数据
    input wire [ `REG_DATA_WIDTH-1:0] rs1_raw_rdata_i,
    input wire [ `REG_DATA_WIDTH-1:0] rs2_rdata_i,
    input wire                        pred_taken_i,
    input wire                        is_pred_branch_i,
    input wire                        is_pred_jalr_i,
    input wire [`INST_ADDR_WIDTH-1:0] pred_target_i,

    // 寄存器写入信息 - 用于HDU检测冒险
    input wire [   `REG_ADDR_WIDTH-1:0] reg_waddr_i,
    input wire [   `REG_ADDR_WIDTH-1:0] reg1_raddr_i,
    input wire [   `REG_ADDR_WIDTH-1:0] reg2_raddr_i,
    input wire [   `REG_ADDR_WIDTH-1:0] next_reg_waddr_i,
    input wire [   `REG_ADDR_WIDTH-1:0] next_reg1_raddr_i,
    input wire [   `REG_ADDR_WIDTH-1:0] next_reg2_raddr_i,
    input wire                          reg_we_i,
    // rs1和rs2寄存器是否需要访问
    input wire                          rs1_re_i,
    input wire                          rs2_re_i,
    // 从IDU接收额外的CSR信号
    input wire                          csr_we_i,
    input wire [`EX_INFO_BUS_WIDTH-1:0] ex_info_bus_i,

    // CLINT中断断言 - 用于HDU回滚弹出
    input wire int_assert_i,
    // P5 性能配置在此输入位置寄存原始 CLINT 事件
    // 原始事件只阻止新的发射，并抑制对应的 WBU 延迟写回编号写入；宽数据清理由 int_assert_i 统一处理
    input wire retire_issue_hold_i,
    input wire retire_raw_event_i,
    // P3 在同拍完成发射与 EXU 动作；同步异常可能取消正常写回，因此不能分配传输编号
    input wire stage3_sync_trap_i,

    // 写回阶段提交信号 - 用于HDU
    input wire                        commit_valid_i,
    input wire [`COMMIT_ID_WIDTH-1:0] commit_id_i,
    input wire                        commit_reg_we_i,
    input wire [   `REG_ADDR_WIDTH-1:0] commit_reg_waddr_i,
    input wire [   `REG_DATA_WIDTH-1:0] commit_reg_wdata_i,
    input wire [2:0]                  commit_reg_wdata_src_sel_i,
    input wire [7:0][`REG_DATA_WIDTH-1:0]
                                      commit_reg_wdata_candidates_i,

    // P3 专用 WBU 编号表查询：完成项给出紧凑传输编号，HDU 返回分配时保存的目的寄存器地址
    input wire                         stage3_tag_query_valid_i,
    input wire [`COMMIT_ID_WIDTH-1:0]  stage3_tag_query_id_i,

    // EXU 本地旁路释放 commit_id，操作数数据保留在 EXU 的旁路数据总线中
    // 这样跨模块接口只需传递窄控制字段
    input wire                        exu_alu_bypass_valid_i,
    input wire [`COMMIT_ID_WIDTH-1:0] exu_alu_bypass_commit_id_i,
    input wire                        exu_alu_bypass_bank_i,
    input wire [ `REG_DATA_WIDTH-1:0] exu_alu_bypass_data_i,
    input wire                        exu_alu_agu_forward_valid_i,
    input wire [`BUS_ADDR_WIDTH-1:0]  exu_alu_agu_forward_data_i,
    input wire                        exu_lsu_bypass_valid_i,
    input wire                        exu_lsu_bypass_hot_valid_i,
    input wire                        exu_lsu_dtcm_bypass_lookahead_valid_i,
    input wire [`COMMIT_ID_WIDTH-1:0] exu_lsu_dtcm_bypass_lookahead_commit_id_i,
    input wire [`COMMIT_ID_WIDTH-1:0] exu_lsu_bypass_commit_id_i,
    input wire [`BUS_ADDR_WIDTH-1:0]  exu_lsu_bypass_data_i,
    input wire [ `REG_DATA_WIDTH-1:0] exu_lsu_bypass_bank_data_i,
    input wire                        lsu_dtcm_early_ready_i,
    input wire                        lsu_hot_cache_ready_i,
    input wire                        lsu_hot_cache_meta_valid_i,
    input wire [`BUS_ADDR_WIDTH-1:0]  lsu_hot_cache_meta_addr_i,
    input wire                        lsu_hot_cache_meta_way_i,
    input wire                        lsu_hot_cache_meta_clear_i,
    input wire                        lsu_hot_cache_meta_live_store_valid_i,
    input wire [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
                                      lsu_hot_cache_meta_live_store_beat_i,
    input wire                        lsu_hot_cache_meta_queued_store_valid_i,
    input wire [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
                                      lsu_hot_cache_meta_queued_store_beat_i,
    input wire                        lsu_hot_cache_meta_split_store_valid_i,
    input wire [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
                                      lsu_hot_cache_meta_split_store_beat_i,
    input wire                        lsu_hot_cache_meta_fill_valid_i,
    input wire [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
                                      lsu_hot_cache_meta_fill_beat_i,
    // A pre-handshake store notice only cancels a same-index lookup.  It is
    // intentionally not a directory/data update event.
    input wire                        lsu_hot_cache_meta_store_pending_valid_i,
    input wire [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
                                      lsu_hot_cache_meta_store_pending_beat_i,
    input wire                        lsu_hot_cache_meta_full_clear_i,
    input wire                        lsu_hot_cache_meta_fill_preflight_i,
    input wire                        exu_mul_bypass_valid_i,
    input wire [`COMMIT_ID_WIDTH-1:0] exu_mul_bypass_commit_id_i,
    // HDU输出信号
    output wire                        hazard_stall_o,
    output wire                        long_inst_atom_lock_o,
    output wire [`COMMIT_ID_WIDTH-1:0] commit_id_o,
    output wire                        wb_alloc_valid_o,
    output wire [ `REG_ADDR_WIDTH-1:0] wb_alloc_waddr_o,
    output wire [`COMMIT_ID_WIDTH-1:0] wb_alloc_commit_id_o,
    // 跳转修正在 WBU 写回编号表使用前撤销最近一次延迟分配，防止错误占用写回编号
    output wire                        wb_alloc_rollback_o,
    output wire [`COMMIT_ID_WIDTH-1:0] wb_alloc_rollback_commit_id_o,
    output wire                        wb_alloc_prewrite_inhibit_o,
    output wire [`COMMIT_ID_WIDTH-1:0]
                                      wb_alloc_prewrite_inhibit_commit_id_o,
    output wire [(1 << `COMMIT_ID_WIDTH)-1:0] stage3_arch_live_o,
    output wire                         stage3_tag_valid_o,
    output wire [ `REG_ADDR_WIDTH-1:0]  stage3_tag_waddr_o,
    output wire [`INST_ADDR_WIDTH-1:0] pipe_inst_addr_o,
    output wire [`INST_DATA_WIDTH-1:0] pipe_inst_o,
    output wire                        pipe_inst_len_2_o,
    // 指令有效信号输出
    output wire                        pipe_inst_valid_o,
    // 当前执行载荷的架构结果分配标签；P3 也用它确认直连 WBU 结果。
    // 刷新后仅凭可复用的提交编号无法确认该结果仍属于当前指令。
    output wire                        pipe_stage3_ticket_valid_o,
    // 向其他模块输出的额外信号
    output wire                        pipe_reg_we_o,
    output wire [ `REG_ADDR_WIDTH-1:0] pipe_reg_waddr_o,
    output wire                        pipe_csr_we_o,
    // 寄存rs1/rs2数据
    output wire [ `REG_DATA_WIDTH-1:0] pipe_rs1_rdata_o,

    // 发射至 ALU 的存储相关控制
    output wire                     req_alu_o,
    output wire [ `REG_DATA_WIDTH-1:0] alu_op1_o,
    output wire [ `REG_DATA_WIDTH-1:0] alu_op2_o,
    output wire [`ALU_OP_WIDTH-1:0] alu_op_info_o,
    output wire [`ALU_RESULT_SEL_WIDTH-1:0] alu_result_sel_o,

    // 发射至分支单元的控制字段
    output wire        req_bjp_o,
    output wire        bjp_op_jal_o,
    output wire        bjp_op_beq_o,
    output wire        bjp_op_bne_o,
    output wire        bjp_op_blt_o,
    output wire        bjp_op_bltu_o,
    output wire        bjp_op_bge_o,
    output wire        bjp_op_bgeu_o,
    output wire        bjp_op_jalr_o,
    output wire [`INST_ADDR_WIDTH-1:0] bjp_adder_result_o,
    output wire [`INST_ADDR_WIDTH-1:0] bpu_cond_recovery_pc_o,

    // 发射至乘法单元的控制字段
    output wire                        req_mul_o,
    output wire                        mul_op_mul_o,
    output wire                        mul_op_mulh_o,
    output wire                        mul_op_mulhsu_o,
    output wire                        mul_op_mulhu_o,
    output wire                        mul_op_clmul_o,
    output wire                        mul_op_clmulh_o,
    output wire                        mul_op_clmulr_o,
    output wire [ `REG_DATA_WIDTH-1:0] mul_op1_o,
    output wire [ `REG_DATA_WIDTH-1:0] mul_op2_o,
    output wire [`COMMIT_ID_WIDTH-1:0] mul_commit_id_o,

    // 发射至除法单元的控制字段
    output wire                        req_div_o,
    output wire                        div_op_div_o,
    output wire                        div_op_divu_o,
    output wire                        div_op_rem_o,
    output wire                        div_op_remu_o,
    output wire                        div_op_word_o,
    output wire [ `REG_DATA_WIDTH-1:0] div_op1_o,
    output wire [ `REG_DATA_WIDTH-1:0] div_op2_o,
    output wire [`COMMIT_ID_WIDTH-1:0] div_commit_id_o,

    // 发射至 CSR 单元的控制字段
    output wire        req_csr_o,
    output wire [`BUS_ADDR_WIDTH-1:0] csr_addr_o,
    output wire [`CSR_READ_SEL_WIDTH-1:0] csr_read_sel_o,
    output wire [`REG_DATA_WIDTH-1:0] csr_op1_o,
    output wire        csr_csrrw_o,
    output wire        csr_csrrs_o,
    output wire        csr_csrrc_o,
    // 发射至访存单元的控制字段
    output wire                        req_mem_o,
    output wire [`COMMIT_ID_WIDTH-1:0] mem_commit_id_o,
    output wire                        mem_op_lb_o,
    output wire                        mem_op_lh_o,
    output wire                        mem_op_lw_o,
    output wire                        mem_op_lbu_o,
    output wire                        mem_op_lhu_o,
    output wire                        mem_op_lwu_o,
    output wire                        mem_op_ld_o,
    output wire                        mem_op_load_o,
    output wire                        mem_op_store_o,
    output wire                        mem_op_sb_o,
    output wire                        mem_op_sh_o,
    output wire                        mem_op_sw_o,
    output wire                        mem_op_sd_o,
    output wire                        mem_op_amo_o,
    output wire [`AMO_OP_WIDTH-1:0]     mem_amo_op_o,
    output wire                        mem_op_amo_d_o,
    output wire [`BUS_ADDR_WIDTH-1:0]   mem_addr_o,
    output wire [`REG_DATA_WIDTH-1:0]   mem_wdata_o,
    output wire [(`BUS_DATA_WIDTH/8)-1:0] mem_wmask_o,
    output wire                        mem_misaligned_load_o,
    output wire                        mem_misaligned_store_o,
    output wire                        lsu_hot_cache_hit_o,
    output wire                        lsu_hot_cache_way_o,
    output wire                        dtcm_early_re_o,
    output wire [`DTCM_ADDR_WIDTH-1:0] dtcm_early_raddr_o,

    // 发射至系统单元的控制字段
    output wire sys_op_nop_o,
    output wire sys_op_mret_o,
    output wire sys_op_ecall_o,
    output wire sys_op_ebreak_o,
    output wire sys_op_fence_o,
    output wire sys_op_dret_o,
    output wire pred_taken_o,
    output wire is_pred_branch_o, // 预测分支信号输出
    output wire is_pred_jalr_o,
    output wire [`INST_ADDR_WIDTH-1:0] pred_target_o,

    // 非法指令信号输出
    output wire illegal_inst_o,
    output wire [`BYPASS_SRC_WIDTH-1:0] bypass_src_op1_o,
    output wire [`BYPASS_SRC_WIDTH-1:0] bypass_src_op2_o,
    output wire                         bypass_bank_op1_o,
    output wire                         bypass_bank_op2_o,
    output wire alu_result_bank_o
);

    localparam int LSU_HOT_CACHE_EPOCH_WIDTH = 1;

    // 译码组合单元与流水寄存器之间使用独立控制线，避免把宽控制字重复解析

    logic [`COMMIT_ID_WIDTH-1:0] hdu_long_inst_id;

    // 各执行类别的请求和子操作位在此集中声明，便于统一进入发射流水
    logic                        logic_req_alu;
    logic [   `ALU_OP_WIDTH-1:0] logic_alu_op_info;

    logic                        logic_req_bjp;
    logic                        logic_bjp_op_jal;
    logic                        logic_bjp_op_beq;
    logic                        logic_bjp_op_bne;
    logic                        logic_bjp_op_blt;
    logic                        logic_bjp_op_bltu;
    logic                        logic_bjp_op_bge;
    logic                        logic_bjp_op_bgeu;
    logic                        logic_bjp_op_jalr;
    logic [`INST_ADDR_WIDTH-1:0] logic_bjp_adder_result;
    logic                        logic_mul_op_mul;
    logic                        logic_mul_op_mulh;
    logic                        logic_mul_op_mulhsu;
    logic                        logic_mul_op_mulhu;
    logic                        logic_mul_op_clmul;
    logic                        logic_mul_op_clmulh;
    logic                        logic_mul_op_clmulr;

    logic                        logic_req_mul;

    logic                        logic_div_op_div;
    logic                        logic_div_op_divu;
    logic                        logic_div_op_rem;
    logic                        logic_div_op_remu;
    logic                        logic_div_op_word;

    logic                        logic_req_div;

    logic                        logic_req_csr;
    logic                        logic_csr_csrrw;
    logic                        logic_csr_csrrs;
    logic                        logic_csr_csrrc;

    logic                        logic_req_mem;
    logic                        logic_mem_op_lb;
    logic                        logic_mem_op_lh;
    logic                        logic_mem_op_lw;
    logic                        logic_mem_op_lbu;
    logic                        logic_mem_op_lhu;
    logic                        logic_mem_op_lwu;
    logic                        logic_mem_op_ld;
    logic                        logic_mem_op_load;
    logic                        logic_mem_op_store;
    logic                        logic_mem_op_sb;
    logic                        logic_mem_op_sh;
    logic                        logic_mem_op_sw;
    logic                        logic_mem_op_sd;
    logic                        logic_mem_op_amo;
    logic [`AMO_OP_WIDTH-1:0]     logic_mem_amo_op;
    logic                        logic_mem_op_amo_d;
    logic [`BUS_ADDR_WIDTH-1:0]  logic_mem_addr;
    logic [(`BUS_DATA_WIDTH/8)-1:0] logic_mem_wmask;
    logic                        logic_mem_misaligned_load;
    logic                        logic_mem_misaligned_store;

    logic                        logic_sys_op_nop;
    logic                        logic_sys_op_mret;
    logic                        logic_sys_op_ecall;
    logic                        logic_sys_op_ebreak;
    logic                        logic_sys_op_fence;
    logic                        logic_sys_op_dret;

    logic hdu_alloc_accept;
    logic hdu_inst_we_en;

    // 等待槽保存因相关性未满足而暂时不能发射的一条指令，wait_valid 是唯一的占用标志
    // 跳转地址修正和退休事件先寄存为单比特事件，下一拍立即屏蔽等待槽
    // 随后本块更新 wait_valid，避免 EXU 较晚给出的跳转控制直接参与等待槽状态计算
    logic wait_valid;
    logic dispatch_flush_event_q;
    logic dispatch_int_event_q;
    logic dispatch_flush_preserve_q;
    logic wait_retire_event_q;
    logic hdu_alloc_event_q;
    logic [`COMMIT_ID_WIDTH-1:0] hdu_alloc_commit_id_q;
    // 等待槽同时保存译码、操作数、目的寄存器和依赖编号，唤醒后可直接重试发射
    logic [`DECINFO_WIDTH-1:0] wait_dec_info_bus;
    logic [`REG_DATA_WIDTH-1:0] wait_dec_imm;
    logic [`INST_ADDR_WIDTH-1:0] wait_dec_pc;
    // PC 相对目标仅在 ENABLE_BPU_ENHANCED 时预计算并保存，默认配置裁剪该 32 位寄存器与加法器
    logic [`INST_ADDR_WIDTH-1:0] wait_bjp_addr_q;
    logic [`INST_DATA_WIDTH-1:0] wait_inst;
    logic [`REG_DATA_WIDTH-1:0] wait_rs1_rdata;
    logic [`REG_DATA_WIDTH-1:0] wait_rs2_rdata;
    logic [`REG_ADDR_WIDTH-1:0] wait_reg_waddr;
    logic wait_reg_we;
    logic wait_rs1_re;
    logic [`EX_INFO_BUS_WIDTH-1:0] wait_ex_info_bus;
    logic wait_rs1_ready;
    logic wait_rs2_ready;
    logic [`COMMIT_ID_WIDTH-1:0] wait_rs1_dep_id;
    logic [`COMMIT_ID_WIDTH-1:0] wait_rs2_dep_id;
    // 等待槽同时保存紧凑的译码结果
    // 如果唤醒时重新译码 wait_dec_info_bus，分组位会经过等待就绪、发射仲裁和发射捕获逻辑，增加该拍的控制延迟
    // 这些字段只在等待槽真正接收指令时更新，wait_valid 为低时其内容不会被使用
    localparam int WAIT_CTRL_GRP_ALU = 0;
    localparam int WAIT_CTRL_GRP_BJP = 1;
    localparam int WAIT_CTRL_GRP_MULDIV = 2;
    localparam int WAIT_CTRL_GRP_CSR = 3;
    localparam int WAIT_CTRL_GRP_MEM = 4;
    localparam int WAIT_CTRL_GRP_SYS = 5;
    localparam int WAIT_CTRL_EXU_BYPASS = 6;
    localparam int WAIT_CTRL_BYPASS_OP1 = 7;
    localparam int WAIT_CTRL_BYPASS_OP2 = 8;
    localparam int WAIT_CTRL_WIDTH = 9;
    logic [WAIT_CTRL_WIDTH-1:0] wait_class_ctrl_q;
    // 与活动等待目的寄存器的相等比较结果和译码地址属于同一组 ID 状态，并在同一推进时刻寄存
    // 这样可避免地址译码和等待槽寄存器共同驱动当前周期的队列 stall 控制
    logic current_wait_rs1_match_q;
    logic current_wait_rs2_match_q;
    logic current_wait_rd_match_q;
    logic preserve_wait_on_flush;
    // 带寄存器的配置中，跳转修正可能在较晚指令已经分配后到达，因此延迟刷新的回滚有效位需要撤销该分配
    // 三级配置直接处理当前 IF 响应，跳转修正到达 IF 前没有更晚指令可以分配
    // 如果在三级配置中撤销，会误删分支或 JAL 自身的目的寄存器，使后续写回清除已经复用的记分牌槽
    logic hdu_flush_rollback;
    assign hdu_flush_rollback =
        (PIPELINE_STAGES != 3) &&
        dispatch_flush_event_q && hdu_alloc_event_q;

    logic p5_retire_issue_hold;
    logic p5_retire_hdu_rollback;
    logic [`COMMIT_ID_WIDTH-1:0] p5_retire_hdu_rollback_commit_id;
    logic p5_wb_alloc_prewrite_inhibit;
    logic [`COMMIT_ID_WIDTH-1:0]
        p5_wb_alloc_prewrite_inhibit_commit_id;

    // 退休事件仅在启用增强预测的五级配置生成本地回滚有效位，其余配置固定为无操作
    // 增强预测五级配置把退休回滚编号寄存，避免原始异常信号跨发射模块传播
    generate
        if ((PIPELINE_STAGES == 5) && ENABLE_BPU_ENHANCED) begin : gen_p5_perf_retire_boundary
            logic retire_rollback_valid_q;
            logic [`COMMIT_ID_WIDTH-1:0] retire_rollback_commit_id_q;

            assign p5_retire_issue_hold = retire_issue_hold_i;
            assign p5_retire_hdu_rollback =
                int_assert_i && retire_rollback_valid_q;
            assign p5_retire_hdu_rollback_commit_id =
                retire_rollback_commit_id_q;
            assign p5_wb_alloc_prewrite_inhibit =
                retire_raw_event_i && hdu_alloc_event_q;
            assign p5_wb_alloc_prewrite_inhibit_commit_id =
                hdu_alloc_commit_id_q;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    retire_rollback_valid_q <= 1'b0;
                    retire_rollback_commit_id_q <=
                        {`COMMIT_ID_WIDTH{1'b0}};
                end else if (retire_raw_event_i && hdu_alloc_event_q) begin
                    // 只记录已经寄存的最近写回编号，排除当前译码分配以保持事件先后关系
                    retire_rollback_valid_q <= 1'b1;
                    retire_rollback_commit_id_q <= hdu_alloc_commit_id_q;
                end else if (int_assert_i) begin
                    retire_rollback_valid_q <= 1'b0;
                end
            end
        end else begin : gen_default_retire_boundary
            // 四级和普通五级配置也必须保持异常处理期间的发射暂停。
            // 只有三级配置使用专用异常保持状态，不需要该输入。
            assign p5_retire_issue_hold = (PIPELINE_STAGES >= 4) ?
                                          retire_issue_hold_i : 1'b0;
            assign p5_retire_hdu_rollback = 1'b0;
            assign p5_retire_hdu_rollback_commit_id =
                {`COMMIT_ID_WIDTH{1'b0}};
            assign p5_wb_alloc_prewrite_inhibit = 1'b0;
            assign p5_wb_alloc_prewrite_inhibit_commit_id =
                {`COMMIT_ID_WIDTH{1'b0}};
        end
    endgenerate

    // 跳转修正、异常和退休事件对应的失效标志会清除等待槽；保留标志允许当前必须完成的指令继续执行
    logic wait_invalidate_event;
    assign wait_invalidate_event =
        dispatch_int_event_q ||
        (dispatch_flush_event_q && !dispatch_flush_preserve_q) ||
        (wait_retire_event_q && !dispatch_flush_event_q);
    logic wait_valid_live;
    assign wait_valid_live = wait_valid && !wait_invalidate_event;

    // 当前类别先解出为窄布尔量，后续仲裁和冒险判断不必反复比较整个控制字
    logic [`DECINFO_GRP_WIDTH-1:0] current_grp;
    assign current_grp = dec_info_bus_i[`DECINFO_GRP_BUS];
    logic current_group_alu;
    assign current_group_alu = (current_grp == `DECINFO_GRP_ALU);
    logic current_group_bjp;
    assign current_group_bjp = (current_grp == `DECINFO_GRP_BJP);
    logic current_group_muldiv;
    assign current_group_muldiv = (current_grp == `DECINFO_GRP_MULDIV);
    logic current_group_csr;
    assign current_group_csr = (current_grp == `DECINFO_GRP_CSR);
    logic current_group_mem;
    assign current_group_mem = (current_grp == `DECINFO_GRP_MEM);
    logic current_group_sys;
    assign current_group_sys = (current_grp == `DECINFO_GRP_SYS);
    // 直接由 dec_info_bus_i 与 ex_info_bus_i 并行展开控制位，避免串联多层 LUT2/LUT3
    logic current_mul_op;
    assign current_mul_op =
        (current_grp == `DECINFO_GRP_MULDIV) && dec_info_bus_i[`DECINFO_MULDIV_OP_MUL];
    logic current_bjp_cond_direct;
    assign current_bjp_cond_direct =
        (current_grp == `DECINFO_GRP_BJP) && !dec_info_bus_i[`DECINFO_BJP_JUMP];
    logic current_mem_store_direct;
    assign current_mem_store_direct =
        (current_grp == `DECINFO_GRP_MEM) && dec_info_bus_i[`DECINFO_MEM_OP_STORE];
    logic [WAIT_CTRL_WIDTH-1:0] current_class_ctrl;
    assign current_class_ctrl = {
        (current_grp == `DECINFO_GRP_ALU) ||
            current_bjp_cond_direct ||
            current_mul_op ||
            current_mem_store_direct,
        (current_grp == `DECINFO_GRP_ALU) ||
            current_bjp_cond_direct ||
            current_mul_op,
        (current_grp == `DECINFO_GRP_ALU) ||
            current_mul_op,
        current_group_sys,
        current_group_mem,
        current_group_csr,
        current_group_muldiv,
        current_group_bjp,
        current_group_alu
    };
    logic current_inst_valid;
    assign current_inst_valid = inst_valid_i && ((current_grp != `DECINFO_GRP_NONE) || illegal_inst_i);
    // 与 HDU 内 is_alu/is_mul 共用已寄存的 3 位 ex_info_bus_i，使 rs1/rs2_can_lsu_bypass 折叠为单级 LUT4/LUT5
    logic current_is_mem_inst;
    assign current_is_mem_inst =
        (ex_info_bus_i == `EX_INFO_LOAD) ||
        ((ex_info_bus_i == `EX_INFO_OTHER) && dec_info_bus_i[`DECINFO_MEM_OP_STORE]);
    logic current_is_load;
    assign current_is_load =
        (current_grp == `DECINFO_GRP_MEM) && dec_info_bus_i[`DECINFO_MEM_OP_LOAD];
    logic current_is_store;
    assign current_is_store =
        ((ex_info_bus_i == `EX_INFO_OTHER) ||
         (ENABLE_A && (ex_info_bus_i == `EX_INFO_LOAD))) &&
        dec_info_bus_i[`DECINFO_MEM_OP_STORE];
    // IDU 已保证 JALR 的 DECINFO_BJP_JUMP 为高，故条件分支仅需判断 EX_INFO_BJP 且非 JUMP
    logic current_bjp_cond_compare;
    assign current_bjp_cond_compare =
        (ex_info_bus_i == `EX_INFO_BJP) && !dec_info_bus_i[`DECINFO_BJP_JUMP];
    logic current_bjp_backward;
    assign current_bjp_backward =
        current_bjp_cond_compare && dec_imm_i[`REG_DATA_WIDTH-1];
    logic current_is_barrier;
    assign current_is_barrier = (current_grp == `DECINFO_GRP_BJP) ||
                              (current_grp == `DECINFO_GRP_CSR) ||
                              (current_grp == `DECINFO_GRP_SYS) ||
                              ((current_grp == `DECINFO_GRP_MEM) &&
                               dec_info_bus_i[`DECINFO_MEM_OP_STORE]) ||
                              illegal_inst_i;

    logic wait_is_mem_inst;
    assign wait_is_mem_inst = wait_class_ctrl_q[WAIT_CTRL_GRP_MEM];
    logic wait_is_load;
    assign wait_is_load = wait_is_mem_inst && wait_dec_info_bus[`DECINFO_MEM_OP_LOAD];

    logic hdu_waw_blocked;
    logic hdu_fifo_full;
    logic hdu_struct_hazard;
    logic hdu_barrier_hazard;
    logic hdu_rs1_dep_blocked;
    logic hdu_rs2_dep_blocked;
    logic hdu_agu_forward_op1;
    logic hdu_agu_forward_candidate_op1;
    logic hdu_non_alu_busy;
    logic hdu_rs1_dep_valid;
    logic hdu_rs2_dep_valid;
    logic [`COMMIT_ID_WIDTH-1:0] hdu_rs1_dep_id;
    logic [`COMMIT_ID_WIDTH-1:0] hdu_rs2_dep_id;
    logic [`BYPASS_SRC_WIDTH-1:0] hdu_bypass_src_op1;
    logic [`BYPASS_SRC_WIDTH-1:0] hdu_bypass_src_op2;
    logic hdu_bypass_bank_op1;
    logic hdu_bypass_bank_op2;
    logic hdu_alu_result_bank;
    // 显式承接 HDU 未用输出端口，消除 Verilator PINCONNECTEMPTY 警告
    logic unused_hdu_waw_hazard;
    logic unused_hdu_raw_hazard;
    logic unused_hdu_hazard_blocked;
    logic unused_hdu_rs1_dep_has_older;
    logic unused_hdu_rs2_dep_has_older;

    logic issue_lsu_hot_hit;
    logic issue_lsu_hot_way;
    logic issue_lsu_hot_nonraw_hit;
    logic issue_lsu_hot_nonraw_way;
    logic issue_lsu_hot_raw_hit;
    logic issue_lsu_hot_raw_way;
    logic pipe_lsu_hot_cache_hit;
    logic pipe_lsu_hot_cache_way;
    logic [LSU_HOT_CACHE_EPOCH_WIDTH-1:0] issue_lsu_hot_cache_epoch;
    logic [LSU_HOT_CACHE_EPOCH_WIDTH-1:0] pipe_lsu_hot_cache_epoch;
    logic pipe_lsu_hot_cache_meta_conflict;
    // 普通读响应先在本地寄存为旁路有效标志，避免 AXI 的 RVALID 信号直接驱动多个控制单元
    // AXI RVALID 到达较晚，不能直接扇出至 HDU、发射、IRS 与 WBU 控制
    // 普通读完成在本地保存为结果有效位
    // 同一时刻，EXU 的 LSU 旁路数据总线已保存读数据，复用该数据可避免增加第二个 32 位响应寄存器
    // 热缓存表命中仍可保持同拍旁路
    logic exu_lsu_normal_bypass_valid_q;
    logic [`COMMIT_ID_WIDTH-1:0] exu_lsu_normal_bypass_commit_id_q;
    logic exu_lsu_dtcm_bypass_valid_q;
    logic [`COMMIT_ID_WIDTH-1:0] exu_lsu_dtcm_bypass_commit_id_q;
    logic exu_lsu_normal_bypass_raw;
    assign exu_lsu_normal_bypass_raw =
        exu_lsu_bypass_valid_i && !exu_lsu_bypass_hot_valid_i &&
        !exu_lsu_dtcm_bypass_valid_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            exu_lsu_normal_bypass_valid_q <= 1'b0;
            exu_lsu_dtcm_bypass_valid_q <= 1'b0;
        end else begin
            exu_lsu_normal_bypass_valid_q <= exu_lsu_normal_bypass_raw;
            // 同拍普通读取结果已经进入当前写回周期，不能与下一拍 DTCM 预测结果共用完成寄存器。
            exu_lsu_dtcm_bypass_valid_q <=
                exu_lsu_dtcm_bypass_lookahead_valid_i &&
                !exu_lsu_normal_bypass_raw;
        end
    end

    always_ff @(posedge clk) begin
        if (exu_lsu_normal_bypass_raw) begin
            exu_lsu_normal_bypass_commit_id_q <= exu_lsu_bypass_commit_id_i;
        end
        if (exu_lsu_dtcm_bypass_lookahead_valid_i &&
            !exu_lsu_normal_bypass_raw) begin
            exu_lsu_dtcm_bypass_commit_id_q <=
                exu_lsu_dtcm_bypass_lookahead_commit_id_i;
        end
    end

    // 只有热缓存命中、LSU 允许立即完成、当前载荷确有架构结果分配且不存在中断时，
    // 热缓存结果才能旁路。该标签与目的寄存器/提交编号同拍寄存，不能用后来
    // 可能被复用的五位写地址重新判断 x0。
    logic lsu_hot_bypass_valid_local;
    assign lsu_hot_bypass_valid_local =
        ENABLE_LSU_HOT_CACHE && lsu_hot_cache_hit_o &&
        lsu_hot_cache_ready_i && !int_assert_i &&
        pipe_stage3_ticket_valid_o;

    // DTCM 和普通响应保留原有优先级；热命中只在两者都不存在时成为
    // 本拍的 LSU 旁路来源，提交编号选择和有效位使用同一优先顺序，避免
    // 热结果与已寄存响应在 HDU 控制逻辑中被并列合并
    logic lsu_bypass_prior_valid;
    assign lsu_bypass_prior_valid =
        exu_lsu_dtcm_bypass_valid_q ||
        exu_lsu_normal_bypass_valid_q;
    logic lsu_hot_bypass_selected;
    assign lsu_hot_bypass_selected =
        lsu_hot_bypass_valid_local && !lsu_bypass_prior_valid;
    logic exu_lsu_bypass_valid_timing;
    assign exu_lsu_bypass_valid_timing =
        lsu_bypass_prior_valid || lsu_hot_bypass_selected;
    logic [`COMMIT_ID_WIDTH-1:0] exu_lsu_bypass_commit_id_timing;
    assign exu_lsu_bypass_commit_id_timing =
        exu_lsu_dtcm_bypass_valid_q ?
        exu_lsu_dtcm_bypass_commit_id_q :
        exu_lsu_normal_bypass_valid_q ?
        exu_lsu_normal_bypass_commit_id_q :
        commit_id_o;
    // 只有已寄存的普通 AXI 或 DTCM 完成才会在当前 WBU 周期提交
    // 热缓存结果仍保留本拍操作数旁路，并在下一拍写回，因此不能作为当前提交项
    logic lsu_load_bypass_commit_now;
    assign lsu_load_bypass_commit_now = lsu_bypass_prior_valid;


    logic exu_mul_bypass_valid_timing;
    assign exu_mul_bypass_valid_timing = exu_mul_bypass_valid_i;
    logic [`COMMIT_ID_WIDTH-1:0] exu_mul_bypass_commit_id_timing;
    assign exu_mul_bypass_commit_id_timing =
        exu_mul_bypass_commit_id_i;
    // P3 不使用 EXU 结果旁路，被阻塞的操作数只能由已寄存的 WBU 完成结果唤醒
    // 该门控只在本地生效，避免完成有效位变化后错误使用 P3 EXU 未生成的数据选择器唤醒等待槽
    logic wait_exu_bypass_allowed;
    assign wait_exu_bypass_allowed =
        (PIPELINE_STAGES != 3) &&
        wait_class_ctrl_q[WAIT_CTRL_EXU_BYPASS];
    // 统一在单处计算等待槽外部旁路匹配，供 wait_bypass_src_op* 与 wait_ready/issue_wait_pre 共用，消除重复比较器
    logic [`COMMIT_ID_WIDTH-1:0] lsu_bypass_prior_commit_id;
    assign lsu_bypass_prior_commit_id =
        exu_lsu_dtcm_bypass_valid_q ?
        exu_lsu_dtcm_bypass_commit_id_q :
        exu_lsu_normal_bypass_commit_id_q;
    logic wait_rs1_lsu_prior_match;
    logic wait_rs2_lsu_prior_match;
    assign wait_rs1_lsu_prior_match =
        lsu_bypass_prior_valid && (wait_rs1_dep_id == lsu_bypass_prior_commit_id);
    assign wait_rs2_lsu_prior_match =
        lsu_bypass_prior_valid && (wait_rs2_dep_id == lsu_bypass_prior_commit_id);
    logic wait_rs1_lsu_hot_match;
    logic wait_rs2_lsu_hot_match;
    assign wait_rs1_lsu_hot_match =
        lsu_hot_bypass_selected && (wait_rs1_dep_id == commit_id_o);
    assign wait_rs2_lsu_hot_match =
        lsu_hot_bypass_selected && (wait_rs2_dep_id == commit_id_o);
    logic wait_rs1_lsu_hit;
    logic wait_rs2_lsu_hit;
    assign wait_rs1_lsu_hit =
        wait_exu_bypass_allowed && (wait_rs1_lsu_prior_match || wait_rs1_lsu_hot_match);
    assign wait_rs2_lsu_hit =
        wait_exu_bypass_allowed && (wait_rs2_lsu_prior_match || wait_rs2_lsu_hot_match);

    logic wait_rs1_alu_hit;
    logic wait_rs2_alu_hit;
    assign wait_rs1_alu_hit =
        wait_exu_bypass_allowed && exu_alu_bypass_valid_i &&
        (wait_rs1_dep_id == exu_alu_bypass_commit_id_i);
    assign wait_rs2_alu_hit =
        wait_exu_bypass_allowed && exu_alu_bypass_valid_i &&
        (wait_rs2_dep_id == exu_alu_bypass_commit_id_i);

    // P5 在此只提供普通整数乘法完成有效位；Zbc 结果已在 exu_mul 的响应输出处过滤
    // 保留已寄存的普通乘法唤醒可恢复原有读后计算依赖吞吐，且不将 Zbc 响应数据、目的寄存器和 commit_id 重新接入发射模块
    logic wait_rs1_mul_hit;
    logic wait_rs2_mul_hit;
    assign wait_rs1_mul_hit =
        wait_exu_bypass_allowed && exu_mul_bypass_valid_timing &&
        (wait_rs1_dep_id == exu_mul_bypass_commit_id_timing);
    assign wait_rs2_mul_hit =
        wait_exu_bypass_allowed && exu_mul_bypass_valid_timing &&
        (wait_rs2_dep_id == exu_mul_bypass_commit_id_timing);

    logic wait_rs1_alu_issue_bypass_now;
    assign wait_rs1_alu_issue_bypass_now = wait_valid_live && !wait_rs1_ready && wait_rs1_alu_hit;
    logic wait_rs2_alu_issue_bypass_now;
    assign wait_rs2_alu_issue_bypass_now = wait_valid_live && !wait_rs2_ready && wait_rs2_alu_hit;
    logic wait_rs1_lsu_issue_bypass_now;
    assign wait_rs1_lsu_issue_bypass_now = wait_valid_live && !wait_rs1_ready && wait_rs1_lsu_hit;
    logic wait_rs2_lsu_issue_bypass_now;
    assign wait_rs2_lsu_issue_bypass_now = wait_valid_live && !wait_rs2_ready && wait_rs2_lsu_hit;
    logic wait_rs1_mul_issue_bypass_now;
    assign wait_rs1_mul_issue_bypass_now = wait_valid_live && !wait_rs1_ready && wait_rs1_mul_hit;
    logic wait_rs2_mul_issue_bypass_now;
    assign wait_rs2_mul_issue_bypass_now = wait_valid_live && !wait_rs2_ready && wait_rs2_mul_hit;
    logic [`BYPASS_SRC_WIDTH-1:0] wait_bypass_src_op1;
    assign wait_bypass_src_op1 = {
        wait_rs1_lsu_issue_bypass_now || wait_rs1_mul_issue_bypass_now,
        !wait_rs1_lsu_issue_bypass_now &&
            (wait_rs1_mul_issue_bypass_now || wait_rs1_alu_issue_bypass_now)
    };
    logic [`BYPASS_SRC_WIDTH-1:0] wait_bypass_src_op2;
    assign wait_bypass_src_op2 = {
        wait_rs2_lsu_issue_bypass_now || wait_rs2_mul_issue_bypass_now,
        !wait_rs2_lsu_issue_bypass_now &&
            (wait_rs2_mul_issue_bypass_now || wait_rs2_alu_issue_bypass_now)
    };
    logic wait_bypass_bank_op1;
    assign wait_bypass_bank_op1 =
        (wait_rs1_lsu_issue_bypass_now || wait_rs1_mul_issue_bypass_now) ? 1'b0 :
        exu_alu_bypass_bank_i;
    logic wait_bypass_bank_op2;
    assign wait_bypass_bank_op2 =
        (wait_rs2_lsu_issue_bypass_now || wait_rs2_mul_issue_bypass_now) ? 1'b0 :
        exu_alu_bypass_bank_i;
    localparam int AGU_FORWARD_DEPTH = (1 << `COMMIT_ID_WIDTH);
    logic [AGU_FORWARD_DEPTH-1:0] agu_forward_valid;
    logic agu_alu_wr_en;
    logic agu_lsu_wr_en;
    // 使用非压缩二维数组避免 sv2v 综合为 128 位桶形移位器
    logic [`BUS_ADDR_WIDTH-1:0]   agu_forward_data [0:AGU_FORWARD_DEPTH-1];
    localparam logic [AGU_FORWARD_DEPTH-1:0] AGU_FORWARD_ID_ZERO =
        {{(AGU_FORWARD_DEPTH-1){1'b0}}, 1'b1};
    // 深流水分配事件已经在本模块边界寄存。新编号获得者可见的整个周期内
    // 先屏蔽旧 AGU 地址，并在周期末清除保存位，从而避免将 WBU 提交、
    // HDU 分配和四个动态索引寄存器的 CE 串成一条组合路径。
    logic [AGU_FORWARD_DEPTH-1:0] agu_forward_realloc_mask_q;
    logic [AGU_FORWARD_DEPTH-1:0] agu_forward_valid_live;
    assign agu_forward_valid_live =
        agu_forward_valid & ~agu_forward_realloc_mask_q;
    logic current_rs1_agu_forward_hold;
    assign current_rs1_agu_forward_hold = hdu_agu_forward_op1;
    // 从稳定的记分牌状态选择由结果来源编号保存的地址，agu_forward_valid 仍决定指令能否发射
    // 该选择不再位于发射周期保存的地址和标签数据之前
    logic current_rs1_agu_forward_candidate;
    assign current_rs1_agu_forward_candidate =
        (PIPELINE_STAGES == 3) ? 1'b0 : hdu_agu_forward_candidate_op1;
    // WBU 的 commit_reg_we_i 已在输出前门控 commit_reg_waddr_i != ZeroReg，
    // 相等匹配成立时 reg1_raddr_i 必然非 x0，省去冗余零寄存器门控以压缩比较级数。
    logic current_gpr_write_through_lo;
    logic current_gpr_write_through;
    assign current_gpr_write_through_lo =
        (reg1_raddr_i[2:0] == commit_reg_waddr_i[2:0]);
    assign current_gpr_write_through =
        commit_reg_we_i &&
        current_gpr_write_through_lo &&
        (reg1_raddr_i[4:3] == commit_reg_waddr_i[4:3]);
    logic current_gpr_raw_selected;
    assign current_gpr_raw_selected =
        (reg1_raddr_i != `ZeroReg) &&
        !current_gpr_write_through;
    // 仅 P5 或增强分支预测配置使用预计算访存地址；
    // 先将不依赖 WBU 写回地址的基址来源（AGU 转发 / GPR / x0）并行归约，
    // 并将同拍写回使能与高位地址比较合并为单级 6 输入 LUT，使 commit_reg_waddr_i
    // 仅经 2 级比较后进入末级 2:1 选择，避免在进位链前堆叠多层 LUT。
    logic [`BUS_ADDR_WIDTH-1:0] current_mem_base;
    logic                       current_mem_addr_carry_lo;
    logic [`BUS_ADDR_WIDTH-1:0] current_mem_addr_sum;
    generate
        if ((PIPELINE_STAGES == 5) || ENABLE_BPU_ENHANCED) begin : gen_precomp_current_mem_addr
            logic [`BUS_ADDR_WIDTH-1:0]  current_fwd_mem_base;
            logic [`BUS_ADDR_WIDTH-1:0]  current_gpr_non_wt_base;
            logic [`BUS_ADDR_WIDTH-1:0]  current_non_wt_mem_base;
            logic                        current_mem_wt_en;
            logic                        current_mem_wt_sel;
            logic [`DTCM_ADDR_WIDTH-1:0] current_mem_addr_lo;
            logic [`BUS_ADDR_WIDTH-`DTCM_ADDR_WIDTH-1:0] current_mem_addr_hi;

            assign current_fwd_mem_base = agu_forward_data[hdu_rs1_dep_id];
            assign current_gpr_non_wt_base =
                (reg1_raddr_i == `ZeroReg) ? {`BUS_ADDR_WIDTH{1'b0}} :
                                             rs1_raw_rdata_i[`BUS_ADDR_WIDTH-1:0];
            assign current_non_wt_mem_base =
                current_rs1_agu_forward_candidate ? current_fwd_mem_base :
                                                    current_gpr_non_wt_base;
            assign current_mem_wt_en =
                commit_reg_we_i && !current_rs1_agu_forward_candidate;
            assign current_mem_wt_sel =
                current_mem_wt_en &&
                current_gpr_write_through_lo &&
                (reg1_raddr_i[4:3] == commit_reg_waddr_i[4:3]);
            assign current_mem_base =
                current_mem_wt_sel ? commit_reg_wdata_i[`BUS_ADDR_WIDTH-1:0] :
                                     current_non_wt_mem_base;
            // 将 32 位加法按 DTCM 低位宽度拆出进位，供提前 DTCM 命中与低位加法并行判定
            assign {current_mem_addr_carry_lo, current_mem_addr_lo} =
                {1'b0, current_mem_base[`DTCM_ADDR_WIDTH-1:0]} +
                {1'b0, dec_imm_i[`DTCM_ADDR_WIDTH-1:0]};
            assign current_mem_addr_hi =
                current_mem_base[`BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] +
                dec_imm_i[`BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] +
                {{(`BUS_ADDR_WIDTH-`DTCM_ADDR_WIDTH-1){1'b0}}, current_mem_addr_carry_lo};
            assign current_mem_addr_sum = {current_mem_addr_hi, current_mem_addr_lo};
        end else begin : gen_no_precomp_current_mem_addr
            assign current_mem_base          = {`BUS_ADDR_WIDTH{1'b0}};
            assign current_mem_addr_carry_lo = 1'b0;
            assign current_mem_addr_sum      = {`BUS_ADDR_WIDTH{1'b0}};
        end
    endgenerate
    // P4/P5 的 WBU commit_valid_i 已在寄存前限定目的寄存器非 x0，直接复用单拍寄存有效位；
    // P3 仍保留原非零目的寄存器过滤条件（WAW 过滤可能抑制写回使能，但等待槽仍需其完成数据）
    logic commit_has_dest;
    assign commit_has_dest =
        commit_reg_we_i || (commit_reg_waddr_i != `ZeroReg);
    logic commit_wait_wakeup;
    assign commit_wait_wakeup =
        (PIPELINE_STAGES == 3) ? (commit_valid_i && commit_has_dest) : commit_valid_i;
    logic wait_rs1_agu_bypass_hold_now;
    assign wait_rs1_agu_bypass_hold_now =
        (PIPELINE_STAGES != 3) &&
        wait_valid_live && wait_is_mem_inst && wait_rs1_re && !wait_rs1_ready &&
        agu_forward_valid_live[wait_rs1_dep_id];
    // WBU 提交数据与编号在当前周期有效，可直接唤醒等待槽对应未就绪源操作数，
    // 避免双源同时满足（一侧 WBU 提交、另一侧 EXU/MUL 旁路）时错失旁路窗口；
    // P5 下 rs1 排除访存基址路径，避免将提交数据选择器串入等待槽访存地址加法器
    logic wait_rs1_commit_allowed;
    assign wait_rs1_commit_allowed = (PIPELINE_STAGES == 3) || !wait_is_mem_inst;
    logic wait_rs1_commit_hit;
    logic wait_rs2_commit_hit;
    assign wait_rs1_commit_hit =
        wait_rs1_commit_allowed && commit_wait_wakeup &&
        (wait_rs1_dep_id == commit_id_i);
    assign wait_rs2_commit_hit =
        commit_wait_wakeup && (wait_rs2_dep_id == commit_id_i);
    // 提交数据选择器仅在 issue_from_wait 有效时被下游消费，无需串入 wait_valid_live
    logic stage3_wait_rs1_commit_now;
    assign stage3_wait_rs1_commit_now =
        !wait_rs1_ready && wait_rs1_commit_hit;
    logic stage3_wait_rs2_commit_now;
    assign stage3_wait_rs2_commit_now =
        !wait_rs2_ready && wait_rs2_commit_hit;

    // 按到达时间拆分等待槽唤醒锥：
    // 1) 本地已寄存来源（wait_rs*_ready、DTCM/普通 LSU 旁路、热缓存旁路、AGU 转发）先行合并；
    // 2) 外部 ALU/WBU/MUL 旁路复用上方单级平坦比较；
    // 3) 晚到的 MUL 旁路在 wait_ready/issue_wait_pre 的最后一级 LUT 注入，缩短中段组合锥。
    logic wait_rs1_agu_en;
    assign wait_rs1_agu_en = (PIPELINE_STAGES != 3) && wait_is_mem_inst && wait_rs1_re;

    logic wait_rs1_ready_local;
    logic wait_rs2_ready_local;
    assign wait_rs1_ready_local =
        wait_rs1_ready ||
        wait_rs1_lsu_hit ||
        (wait_rs1_agu_en && agu_forward_valid_live[wait_rs1_dep_id]);
    assign wait_rs2_ready_local =
        wait_rs2_ready ||
        wait_rs2_lsu_hit;

    logic wait_rs1_ready_no_mul;
    logic wait_rs2_ready_no_mul;
    assign wait_rs1_ready_no_mul =
        wait_rs1_ready_local || wait_rs1_alu_hit || wait_rs1_commit_hit;
    assign wait_rs2_ready_no_mul =
        wait_rs2_ready_local || wait_rs2_alu_hit || wait_rs2_commit_hit;
    logic [`REG_DATA_WIDTH-1:0] wait_rs1_rdata_fast;
    assign wait_rs1_rdata_fast =
        stage3_wait_rs1_commit_now ? commit_reg_wdata_i : wait_rs1_rdata;
    logic [`BUS_ADDR_WIDTH-1:0] wait_rs1_rdata_mem_fast;
    // P4/P5 等待槽访存指令在 rs1 未就绪时仅能经 AGU 早期转发唤醒，直接以 !wait_rs1_ready
    // 选择转发基址，将 wait_valid_live 与 agu_forward_valid_live 移出 32 位地址加法器前级
    assign wait_rs1_rdata_mem_fast =
        ((PIPELINE_STAGES == 3) && stage3_wait_rs1_commit_now) ?
            commit_reg_wdata_i[`BUS_ADDR_WIDTH-1:0] :
        ((PIPELINE_STAGES != 3) && !wait_rs1_ready) ?
            agu_forward_data[wait_rs1_dep_id] :
            wait_rs1_rdata[`BUS_ADDR_WIDTH-1:0];
    logic                       wait_mem_addr_carry_lo;
    logic [`BUS_ADDR_WIDTH-1:0] wait_mem_addr_sum;
    generate
        if ((PIPELINE_STAGES == 5) || ENABLE_BPU_ENHANCED) begin : gen_precomp_wait_mem_addr
            logic [`DTCM_ADDR_WIDTH-1:0]                 wait_mem_addr_lo;
            logic [`BUS_ADDR_WIDTH-`DTCM_ADDR_WIDTH-1:0] wait_mem_addr_hi;
            assign {wait_mem_addr_carry_lo, wait_mem_addr_lo} =
                {1'b0, wait_rs1_rdata_mem_fast[`DTCM_ADDR_WIDTH-1:0]} +
                {1'b0, wait_dec_imm[`DTCM_ADDR_WIDTH-1:0]};
            assign wait_mem_addr_hi =
                wait_rs1_rdata_mem_fast[`BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] +
                wait_dec_imm[`BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] +
                {{(`BUS_ADDR_WIDTH-`DTCM_ADDR_WIDTH-1){1'b0}}, wait_mem_addr_carry_lo};
            assign wait_mem_addr_sum = {wait_mem_addr_hi, wait_mem_addr_lo};
        end else begin : gen_no_precomp_wait_mem_addr
            assign wait_mem_addr_carry_lo = 1'b0;
            assign wait_mem_addr_sum      = {`BUS_ADDR_WIDTH{1'b0}};
        end
    endgenerate
    logic [`REG_DATA_WIDTH-1:0] wait_rs1_rdata_exu_fast;
    assign wait_rs1_rdata_exu_fast =
        wait_rs1_rdata_fast;
    logic [`REG_DATA_WIDTH-1:0] wait_rs2_rdata_fast;
    assign wait_rs2_rdata_fast =
        stage3_wait_rs2_commit_now ? commit_reg_wdata_i : wait_rs2_rdata;
    logic [`REG_DATA_WIDTH-1:0] wait_rs2_rdata_exu_fast;
    assign wait_rs2_rdata_exu_fast =
        wait_rs2_rdata_fast;

    logic wait_can_issue_ctrl;
    assign wait_can_issue_ctrl = wait_valid_live && !(wait_reg_we && hdu_fifo_full);
    logic wait_ready;
    assign wait_ready =
        wait_valid_live &&
        (wait_rs1_ready_no_mul || wait_rs1_mul_hit) &&
        (wait_rs2_ready_no_mul || wait_rs2_mul_hit);
    // 带寄存配置使用与 ID 级指令对齐的相等比较结果和有效位，直连配置没有该寄存器，
    // 因而直接将活动 IF 响应与等待目的寄存器比较
    logic current_wait_rs1_match;
    assign current_wait_rs1_match =
        (PIPELINE_STAGES == 3) ?
            (reg1_raddr_i == wait_reg_waddr) :
            current_wait_rs1_match_q;
    logic current_wait_rs2_match;
    assign current_wait_rs2_match =
        (PIPELINE_STAGES == 3) ?
            (reg2_raddr_i == wait_reg_waddr) :
            current_wait_rs2_match_q;
    logic current_wait_rd_match;
    assign current_wait_rd_match =
        (PIPELINE_STAGES == 3) ?
            (reg_waddr_i == wait_reg_waddr) :
            current_wait_rd_match_q;
    logic current_rs1_dep_wait_queue;
    assign current_rs1_dep_wait_queue = wait_valid_live && wait_reg_we && rs1_re_i &&
                                      current_wait_rs1_match;
    logic current_rs2_dep_wait_queue;
    assign current_rs2_dep_wait_queue = wait_valid_live && wait_reg_we && rs2_re_i &&
                                      current_wait_rs2_match;
    logic current_dep_wait_queue;
    assign current_dep_wait_queue = current_rs1_dep_wait_queue || current_rs2_dep_wait_queue;
    logic current_waw_wait_queue;
    assign current_waw_wait_queue = wait_valid_live && wait_reg_we && reg_we_i &&
                                  current_wait_rd_match;
    logic wait_struct_blocked;
    assign wait_struct_blocked = wait_ready && wait_reg_we && hdu_fifo_full;
    // 将静态槽位控制与 MUL 唤醒在末级 5-输入 LUT 合并，使 mul_bypass 距 issue_from_wait 仅 2 级 LUT6
    logic issue_wait_pre;
    assign issue_wait_pre =
        wait_can_issue_ctrl &&
        (wait_rs1_ready_no_mul || wait_rs1_mul_hit) &&
        (wait_rs2_ready_no_mul || wait_rs2_mul_hit);
    logic current_rs1_dep_blocked;
    assign current_rs1_dep_blocked = hdu_rs1_dep_blocked;
    logic current_rs2_dep_blocked;
    assign current_rs2_dep_blocked = hdu_rs2_dep_blocked;
    // HDU 汇总 RAW 输出会向两个操作数条件加入 current_inst_valid
    // 下游使用点已经由 current_inst_valid 或 current_queueable 限定，因此保留较早的操作数结果，避免重复加入有效位
    logic current_raw_blocked;
    assign current_raw_blocked = current_rs1_dep_blocked ||
                               current_rs2_dep_blocked;
    logic current_waw_blocked;
    assign current_waw_blocked = hdu_waw_blocked;
    logic current_full_barrier;
    assign current_full_barrier = (current_grp == `DECINFO_GRP_SYS) ||
                                illegal_inst_i;
    logic current_struct_blocked;
    assign current_struct_blocked = hdu_struct_hazard;
    logic current_early_nonraw_blocked;
    assign current_early_nonraw_blocked = current_struct_blocked ||
                                          hdu_barrier_hazard;
    logic current_nonraw_blocked;
    assign current_nonraw_blocked = current_waw_blocked ||
                                    current_early_nonraw_blocked;
    // 紧凑默认配置只使用一个等待槽并按顺序发射，从而减少状态和比较器数量
    // 性能配置保留等待槽绕行和同拍结果来源旁路功能
    logic wait_blocks_current_order;
    assign wait_blocks_current_order = 1'b0;
    logic current_bjp_can_pass_wait;
    assign current_bjp_can_pass_wait =
        (PIPELINE_STAGES != 3) &&
        wait_valid_live && !wait_ready && current_bjp_cond_compare &&
        !current_bjp_backward &&
        !current_dep_wait_queue && !current_waw_wait_queue;
    logic current_blocked_by_wait;
    assign current_blocked_by_wait = wait_valid_live && !wait_ready &&
                                   (wait_blocks_current_order || current_is_barrier ||
                                    current_dep_wait_queue || current_waw_wait_queue) &&
                                   !current_bjp_can_pass_wait;
    // 将依赖 wait_ready 的条件分支绕行项与常规发射窗口彻底解耦：
    // 条件分支不写目的寄存器且非系统屏障，恒满足 !current_nonraw_blocked 与 !current_waw_wait_queue，
    // 避免综合工具将 current_nonraw_blocked 反向提取到 wait_ready 之后
    logic current_can_ooo_issue_static;
    assign current_can_ooo_issue_static =
        !current_is_barrier && !wait_blocks_current_order &&
        !current_dep_wait_queue && !current_waw_wait_queue;
    // 将 HDU 非 RAW 冒险（WAW/结构/屏障）从发射/捕获/停顿主锥抽离至末级 LUT，
    // 消除 u_hdu -> hazard_stall_o / id_payload_advance / hdu_alloc_accept 的串行共享链
    logic current_can_issue_no_bjp_no_hdu;
    assign current_can_issue_no_bjp_no_hdu =
        current_inst_valid && (!wait_valid_live || current_can_ooo_issue_static);
    logic current_can_issue_no_bjp_pass;
    assign current_can_issue_no_bjp_pass =
        !current_nonraw_blocked && current_can_issue_no_bjp_no_hdu;
    logic current_can_issue_bjp_pass_pre;
    assign current_can_issue_bjp_pass_pre =
        (PIPELINE_STAGES != 3) && inst_valid_i &&
        wait_valid_live && current_bjp_cond_compare &&
        !current_bjp_backward && !current_dep_wait_queue;
    logic current_can_issue_if_raw_ready_no_hdu;
    assign current_can_issue_if_raw_ready_no_hdu =
        current_can_issue_no_bjp_no_hdu ||
        (!wait_ready && current_can_issue_bjp_pass_pre);
    // 条件分支不写 rd 且非系统屏障（恒满足 !current_nonraw_blocked），任一非 RAW 冒险均使发射窗口为 0
    logic current_can_issue_if_raw_ready;
    assign current_can_issue_if_raw_ready =
        !current_nonraw_blocked && current_can_issue_if_raw_ready_no_hdu;
    logic issue_current_if_raw_ready;
    assign issue_current_if_raw_ready =
        !issue_wait_pre && current_can_issue_if_raw_ready;
    logic issue_current_pre;
    assign issue_current_pre =
        !issue_wait_pre && !current_raw_blocked && !current_nonraw_blocked &&
        current_can_issue_if_raw_ready_no_hdu;
    logic issue_valid_pre;
    assign issue_valid_pre =
        issue_wait_pre ||
        (!current_raw_blocked && !current_nonraw_blocked &&
         current_can_issue_if_raw_ready_no_hdu);
    logic issue_from_wait;
    assign issue_from_wait = issue_wait_pre;
    logic issue_from_current;
    assign issue_from_current = issue_current_pre;
    logic wait_slot_available;
    assign wait_slot_available = !wait_valid_live || issue_wait_pre;
    // 条件分支可以绕过更早但被阻塞的等待槽指令
    // preserve_wait_on_flush 寄存等待槽的保留条件
    // 因此跳转地址修正或刷新信号在当前周期到达时，不会直接驱动全部等待槽寄存器
    // issue_current_bjp_over_wait_early 不使用当前跳转地址修正，已寄存的保留条件会与下一拍采样的跳转事件配合
    // 因此刷新周期出现的错误路径分支不会在下一拍留在等待槽中
    logic preserve_wait_payload;
    assign preserve_wait_payload =
        preserve_wait_on_flush && !dispatch_flush_event_q && wait_valid_live;
    logic current_queueable_no_hdu;
    assign current_queueable_no_hdu = current_inst_valid && !current_is_barrier;
    logic current_queueable;
    assign current_queueable =
        current_queueable_no_hdu && !current_waw_blocked && !current_struct_blocked;
    // 四级流水配置按顺序处理仍在执行的 commit_id，相关指令会使 ID 级 stall
    // ALU、LSU 和 MUL 的完成编号、数据和有效位到达发射级后，相关指令仍可通过 EXU 本地旁路发射
    logic current_capture_window_no_hdu;
    assign current_capture_window_no_hdu =
        (PIPELINE_STAGES == 4) ? 1'b0 :
        (wait_slot_available &&
         !preserve_wait_payload &&
         current_queueable_no_hdu);
    logic current_capture_window;
    assign current_capture_window =
        current_capture_window_no_hdu && !current_waw_blocked && !current_struct_blocked;
    logic capture_current_if_raw_ready;
    assign capture_current_if_raw_ready =
        current_capture_window && issue_wait_pre &&
        current_dep_wait_queue;
    logic capture_current_pre_no_hdu;
    assign capture_current_pre_no_hdu =
        current_capture_window_no_hdu &&
        (current_raw_blocked || (issue_wait_pre && current_dep_wait_queue));
    logic capture_current_pre;
    assign capture_current_pre =
        capture_current_pre_no_hdu && !current_waw_blocked && !current_struct_blocked;
    // 先并行计算完全独立于 HDU 冒险的停顿条件，再将结构/屏障与最晚的 WAW/RAW 在末级 1~2 级 LUT 汇合
    logic capture_window_if_wait_no_hdu;
    assign capture_window_if_wait_no_hdu =
        (PIPELINE_STAGES == 4) ? 1'b0 :
        (!preserve_wait_payload && current_queueable_no_hdu);
    logic capture_window_if_wait;
    assign capture_window_if_wait =
        capture_window_if_wait_no_hdu && !current_waw_blocked && !current_struct_blocked;
    logic qstall_cap_if_wait_dep_no_hdu;
    assign qstall_cap_if_wait_dep_no_hdu =
        capture_window_if_wait_no_hdu && current_dep_wait_queue;
    logic qstall_if_raw_no_hdu;
    assign qstall_if_raw_no_hdu =
        current_inst_valid &&
        !((!wait_valid_live || issue_wait_pre) && capture_window_if_wait_no_hdu);
    logic qstall_if_noraw_no_hdu;
    assign qstall_if_noraw_no_hdu =
        current_inst_valid &&
        (issue_wait_pre
            ? !qstall_cap_if_wait_dep_no_hdu
            : !(current_can_issue_no_bjp_no_hdu ||
                (!wait_ready && current_can_issue_bjp_pass_pre)));
    // WAW/结构/屏障冒险均隐含 current_inst_valid 且非条件分支绕行，恒使 queue_stall 为 1；
    // 先合并较早的结构/屏障冒险，使最晚的 current_waw_blocked 与 RAW 阻塞仅经单级 LUT5 输出 queue_stall
    logic qstall_if_raw_no_waw;
    assign qstall_if_raw_no_waw =
        qstall_if_raw_no_hdu || current_struct_blocked || hdu_barrier_hazard;
    logic qstall_if_noraw_no_waw;
    assign qstall_if_noraw_no_waw =
        qstall_if_noraw_no_hdu || current_struct_blocked || hdu_barrier_hazard;
    logic queue_stall;
    assign queue_stall =
        current_waw_blocked ||
        ((current_rs1_dep_blocked || current_rs2_dep_blocked) ?
            qstall_if_raw_no_waw : qstall_if_noraw_no_waw);
    logic dispatch_wait_update_blocked;
    assign dispatch_wait_update_blocked = stall_flag_i[`CU_STALL_DISPATCH] ||
                                        (queue_stall && !issue_wait_pre);
    // capture_current_pre 成立时 queue_stall 恒为 0，直接用全局停顿门控，切断 queue_stall 回环
    logic wait_capture_update;
    assign wait_capture_update = !stall_flag_i[`CU_STALL_DISPATCH] &&
                               !current_waw_blocked &&
                               !current_struct_blocked &&
                               capture_current_pre_no_hdu;
    // 真实捕获会填充空槽，或替换当前周期已发射的等待指令
    // 将 5 位地址相等比较提前至 wait_capture_update 之前并行完成，
    // 使高延迟 wait_capture_update 仅驱动末级 2:1 选择器
    logic next_rs1_eq_cur_rd;
    logic next_rs1_eq_wait_rd;
    logic next_rs2_eq_cur_rd;
    logic next_rs2_eq_wait_rd;
    logic next_rd_eq_cur_rd;
    logic next_rd_eq_wait_rd;
    assign next_rs1_eq_cur_rd  = (next_reg1_raddr_i == reg_waddr_i);
    assign next_rs1_eq_wait_rd = (next_reg1_raddr_i == wait_reg_waddr);
    assign next_rs2_eq_cur_rd  = (next_reg2_raddr_i == reg_waddr_i);
    assign next_rs2_eq_wait_rd = (next_reg2_raddr_i == wait_reg_waddr);
    assign next_rd_eq_cur_rd   = (next_reg_waddr_i  == reg_waddr_i);
    assign next_rd_eq_wait_rd  = (next_reg_waddr_i  == wait_reg_waddr);
    // P4/P5 的 ID 停顿恰好是 EX 停顿与本地 queue_stall 的或。
    // 将 EX 停顿与结构/屏障冒险提前并入非 WAW 分支，使 id_payload_advance 与 hazard_stall_o 并行由末级单层 LUT5 输出，
    // 避免再串行经过 queue_stall 后驱动 u_hdu/rs*_dep_*_q 与 current_wait_*_match_q/CE。
    logic id_stall_if_raw_no_waw;
    assign id_stall_if_raw_no_waw =
        stall_flag_i[`CU_STALL_DISPATCH] || qstall_if_raw_no_hdu ||
        current_struct_blocked || hdu_barrier_hazard;
    logic id_stall_if_noraw_no_waw;
    assign id_stall_if_noraw_no_waw =
        stall_flag_i[`CU_STALL_DISPATCH] || qstall_if_noraw_no_hdu ||
        current_struct_blocked || hdu_barrier_hazard;
    logic id_payload_advance;
    assign id_payload_advance =
        (PIPELINE_STAGES == 3) ? !stall_flag_i[`CU_STALL_ID] :
        !(current_waw_blocked ||
          ((current_rs1_dep_blocked || current_rs2_dep_blocked) ?
              id_stall_if_raw_no_waw : id_stall_if_noraw_no_waw));
    // 只有 wait_valid 置位时等待槽内容才会被使用
    // 当前周期为空槽，或旧等待指令已经发射并释放槽时，可以预先写入等待槽寄存器
    // 每次真实捕获都位于该窗口内，因此 HDU 较晚给出的判断不驱动宽等待槽寄存器的时钟使能
    logic wait_payload_local_update;
    assign wait_payload_local_update =
        !wait_valid_live ||
        (issue_wait_pre &&
         !stall_flag_i[`CU_STALL_DISPATCH] &&
         !preserve_wait_payload);
    // 保留具名观察点以兼容既有仿真探针；下方功能接收使用化简后的等价条件
    logic dispatch_blocked;
    assign dispatch_blocked = dispatch_wait_update_blocked ||
                            stall_flag_i[`CU_FLUSH];
    // issue_valid_pre 已经包含等待槽发射和当前发射，因此上方队列 stall 项不再参与最终控制
    // 等待槽发射由 !issue_wait_pre 屏蔽，当前发射同时要求 RAW 就绪和 issue_current_if_raw_ready
    // 高扇出接收位置只保留独立的全局发射 stall 条件，dispatch_blocked 只改写布尔表达式，不改变优先级和周期可见性
    // 没有发射寄存器时，请求有效和请求接收必须分离
    // 直连 EXU 请求在结果来源产生背压时保持有效，记分牌分配和请求接收状态只在真正接收时更新
    // 全局 stall 可能让已经接收的 IF 指令继续保持可见，因此各类指令需要保存“已接收”状态
    // 这样 ALU、分支和 CSR 操作不会重复分配或重复执行跳转修正，等待槽发射也不会改变当前 IF 请求状态
    logic stage3_issue_consumed_q;
    logic stage3_issue_available;
    assign stage3_issue_available =
        (PIPELINE_STAGES != 3) ||
        issue_from_wait ||
        !stage3_issue_consumed_q;
    logic stage3_request_valid;
    assign stage3_request_valid =
        issue_valid_pre && stage3_issue_available;
    // 该条件表示 HDU 和流水寄存器在不考虑异常接管时本可接收当前指令
    // P5 的异常待处理信号必须在当前周期阻止记分牌分配，但不应决定
    // dispatch_pipe 中大数据寄存器是否更新，无效位会将该周期数据作为气泡处理
    // 其他配置的 p5_retire_issue_hold 恒为零，因此两项条件完全相同
    logic issue_hdu_accept_pre_retire;
    assign issue_hdu_accept_pre_retire =
        stage3_request_valid &&
        !stall_flag_i[`CU_STALL_DISPATCH];
    logic issue_hdu_accept;
    assign issue_hdu_accept =
        issue_hdu_accept_pre_retire &&
        !p5_retire_issue_hold;
    logic wait_data_capture_pre_no_hdu;
    assign wait_data_capture_pre_no_hdu = wait_slot_available &&
                                          !preserve_wait_payload &&
                                          current_queueable_no_hdu;
    logic wait_data_capture_pre;
    assign wait_data_capture_pre =
        wait_data_capture_pre_no_hdu && !current_waw_blocked && !current_struct_blocked;
    logic wait_data_capture_update;
    assign wait_data_capture_update = !stall_flag_i[`CU_STALL_DISPATCH] &&
                                      !current_waw_blocked &&
                                      !current_struct_blocked &&
                                      wait_data_capture_pre_no_hdu;
    logic issue_accept;
    assign issue_accept = issue_hdu_accept && !stall_flag_i[`CU_FLUSH];
    // 该分支绕过等待槽的已接收标志只在下一周期使用，并取自较早的发射接收结果
    // 当前周期的跳转修正与下方时钟沿前快照独立记录，因此不会产生错误的保留决定
    logic issue_current_bjp_over_wait_early;
    assign issue_current_bjp_over_wait_early =
        issue_hdu_accept && issue_from_current && current_bjp_can_pass_wait;

    // P3 发射已消费标志只记录当前动作是否已处理，避免将完成信号直接反馈到宽指令寄存器
    generate
        if (PIPELINE_STAGES == 3) begin : gen_stage3_issue_token
            logic stage3_issue_consumed_r;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    stage3_issue_consumed_r <= 1'b0;
                // 跳转地址修正以气泡替换 IF 响应指令
                // 否则 ID 级推进更新新的已消费状态，不将等待槽指令计为当前 IF 请求的接收
                end else if (stall_flag_i[`CU_FLUSH] || int_assert_i ||
                             id_payload_advance) begin
                    stage3_issue_consumed_r <= 1'b0;
                end else if (issue_hdu_accept && issue_from_current) begin
                    stage3_issue_consumed_r <= 1'b1;
                end
            end

            assign stage3_issue_consumed_q = stage3_issue_consumed_r;
        end else begin : gen_no_stage3_issue_token
            assign stage3_issue_consumed_q = 1'b0;
        end
    endgenerate


    localparam [`CU_BUS_WIDTH-1:0] CU_STALL_ID_MASK =
        ({{(`CU_BUS_WIDTH-1){1'b0}}, 1'b1} << `CU_STALL_ID);
    logic dispatch_pipe_data_advance;
    assign dispatch_pipe_data_advance =
        issue_hdu_accept_pre_retire && !stall_flag_i[`CU_FLUSH];
    logic [`CU_BUS_WIDTH-1:0] dispatch_pipe_stall_flag;
    assign dispatch_pipe_stall_flag =
        dispatch_pipe_data_advance ?
        (stall_flag_i & ~CU_STALL_ID_MASK) : stall_flag_i;

    logic [`BUS_ADDR_WIDTH-1:0] current_rs1_mem_addr_data;
    assign current_rs1_mem_addr_data =
        current_rs1_agu_forward_candidate ?
            agu_forward_data[hdu_rs1_dep_id] :
        rs1_rdata_i[`BUS_ADDR_WIDTH-1:0];
    logic [`REG_DATA_WIDTH-1:0] current_rs1_capture_data;
    assign current_rs1_capture_data = rs1_rdata_i;
    logic [`REG_DATA_WIDTH-1:0] current_rs2_capture_data;
    assign current_rs2_capture_data = rs2_rdata_i;
    logic current_rs1_dep_issue_wait;
    assign current_rs1_dep_issue_wait = issue_wait_pre && current_rs1_dep_wait_queue;
    logic current_rs2_dep_issue_wait;
    assign current_rs2_dep_issue_wait = issue_wait_pre && current_rs2_dep_wait_queue;
    logic current_rs1_alu_pass_dep;
    assign current_rs1_alu_pass_dep = hdu_rs1_dep_valid && !current_rs1_dep_blocked;
    logic current_rs2_alu_pass_dep;
    assign current_rs2_alu_pass_dep = hdu_rs2_dep_valid && !current_rs2_dep_blocked;
    logic current_rs1_bypass_dep_capture;
    assign current_rs1_bypass_dep_capture =
        capture_current_pre && current_rs1_alu_pass_dep;
    logic current_rs2_bypass_dep_capture;
    assign current_rs2_bypass_dep_capture =
        capture_current_pre && current_rs2_alu_pass_dep;
    logic current_rs1_capture_dep_valid;
    assign current_rs1_capture_dep_valid =
        current_rs1_dep_issue_wait ||
        current_rs1_dep_blocked ||
        current_rs1_bypass_dep_capture;
    logic current_rs2_capture_dep_valid;
    assign current_rs2_capture_dep_valid =
        current_rs2_dep_issue_wait ||
        current_rs2_dep_blocked ||
        current_rs2_bypass_dep_capture;
    logic [`COMMIT_ID_WIDTH-1:0] current_rs1_capture_dep_id;
    assign current_rs1_capture_dep_id =
        current_rs1_dep_issue_wait ? hdu_long_inst_id : hdu_rs1_dep_id;
    logic [`COMMIT_ID_WIDTH-1:0] current_rs2_capture_dep_id;
    assign current_rs2_capture_dep_id =
        current_rs2_dep_issue_wait ? hdu_long_inst_id : hdu_rs2_dep_id;
    // 变延迟读可能在相关指令进入等待槽的时钟沿完成，HDU 在该沿保留 LSU 依赖
    // 因此直接使用已经提交的架构值，不保存可能过期的寄存器堆数据
    // 排除当前时钟沿分配的较早等待指令依赖，因为相同的两位提交编号不代表同一结果来源
    // commit_wait_wakeup 已保证 commit_reg_waddr_i != ZeroReg，省去冗余的 reg*_raddr_i != ZeroReg 门控
    logic current_rs1_commit_wakeup;
    assign current_rs1_commit_wakeup =
        !current_rs1_dep_issue_wait && hdu_rs1_dep_valid &&
        commit_wait_wakeup && (hdu_rs1_dep_id == commit_id_i) &&
        (commit_reg_waddr_i == reg1_raddr_i);
    logic current_rs2_commit_wakeup;
    assign current_rs2_commit_wakeup =
        !current_rs2_dep_issue_wait && hdu_rs2_dep_valid &&
        commit_wait_wakeup && (hdu_rs2_dep_id == commit_id_i) &&
        (commit_reg_waddr_i == reg2_raddr_i);
    // 每次真实捕获中，阻塞和可旁路是有效 HDU 依赖的互斥分类
    // 就绪条件可以简化为“无依赖”或“依赖较早等待指令”，从而避免较晚的捕获和阻塞结果重新汇合
    logic current_rs1_capture_ready;
    assign current_rs1_capture_ready =
        !current_rs1_dep_issue_wait &&
        (!hdu_rs1_dep_valid || current_rs1_commit_wakeup);
    logic current_rs2_capture_ready;
    assign current_rs2_capture_ready =
        !current_rs2_dep_issue_wait &&
        (!hdu_rs2_dep_valid || current_rs2_commit_wakeup);
    logic [`REG_DATA_WIDTH-1:0] current_rs1_wait_capture_data;
    assign current_rs1_wait_capture_data =
        current_rs1_commit_wakeup ? commit_reg_wdata_i :
                                    current_rs1_capture_data;
    logic [`REG_DATA_WIDTH-1:0] current_rs2_wait_capture_data;
    assign current_rs2_wait_capture_data =
        current_rs2_commit_wakeup ? commit_reg_wdata_i :
                                    current_rs2_capture_data;

    // 5 级 RV32 非寄存 DTCM 性能配置采用发射级 DTCM 提前读，省去 64 项热缓存目录与冲突匹配树
    localparam bit USE_EARLY_DTCM_READ =
        ENABLE_LSU_HOT_CACHE && !ENABLE_RV64 && (PIPELINE_STAGES == 5) && (`DTCM_REGISTER_RDATA == 0);

    // 热缓存的有效位、标签比较和旁路只在功能启用时生成，普通发射路径保持原有资源规模
    generate
        if (USE_EARLY_DTCM_READ) begin : gen_dispatch_early_dtcm_read
            localparam int EARLY_DTCM_TAG_WIDTH = `BUS_ADDR_WIDTH - `DTCM_ADDR_WIDTH;
            localparam logic [`BUS_ADDR_WIDTH-1:0] EARLY_DTCM_BASE =
                `BUS_ADDR_WIDTH'(`DTCM_BASE_ADDR);
            localparam logic [EARLY_DTCM_TAG_WIDTH-1:0] EARLY_DTCM_TAG =
                EARLY_DTCM_BASE[`BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH];
            localparam logic [EARLY_DTCM_TAG_WIDTH-1:0] EARLY_DTCM_TAG_M1 =
                EARLY_DTCM_TAG - {{(EARLY_DTCM_TAG_WIDTH-1){1'b0}}, 1'b1};
            localparam logic [EARLY_DTCM_TAG_WIDTH-1:0] EARLY_DTCM_TAG_P1 =
                EARLY_DTCM_TAG + {{(EARLY_DTCM_TAG_WIDTH-1){1'b0}}, 1'b1};

            // 非 AMO 读指令的 12 位有符号立即数高位恒为全 0 或全 1：
            // 在低 16 位加法计算的同时并行比较基址高位是否等于 TAG / TAG-1 / TAG+1，
            // 仅待低位进位 current_mem_addr_carry_lo 到达后经单级 LUT5 即可得出精确 DTCM 命中，
            // 彻底脱离高 16 位进位链，并将 lsu_dtcm_early_ready_i 与 issue_from_wait 置于末级 LUT。
            logic [EARLY_DTCM_TAG_WIDTH-1:0] cur_base_tag;
            logic cur_early_load_ok;
            logic cur_early_load_split;
            logic cur_early_ctrl_ok;
            logic cur_tag_ok_eq;
            logic cur_tag_ok_m1;
            logic cur_tag_ok_p1;
            logic cur_dtcm_early_cand;

            logic [EARLY_DTCM_TAG_WIDTH-1:0] wait_base_tag;
            logic wait_early_load_ok;
            logic wait_early_load_split;
            logic wait_early_ctrl_ok;
            logic wait_tag_ok_eq;
            logic wait_tag_ok_m1;
            logic wait_tag_ok_p1;
            logic wait_dtcm_early_cand;
            logic dtcm_early_cand;

            assign cur_base_tag =
                current_mem_base[`BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH];
            assign cur_early_load_ok =
                current_is_load && !(ENABLE_A && dec_info_bus_i[`DECINFO_MEM_AMO]);
            assign cur_early_load_split =
                (dec_info_bus_i[`DECINFO_MEM_LW] &&
                 (current_mem_addr_sum[1:0] != 2'b00)) ||
                ((dec_info_bus_i[`DECINFO_MEM_LH] ||
                  dec_info_bus_i[`DECINFO_MEM_LHU]) &&
                 (current_mem_addr_sum[1:0] == 2'b11));
            assign cur_early_ctrl_ok =
                cur_early_load_ok && !cur_early_load_split;
            assign cur_tag_ok_eq = cur_early_ctrl_ok && (cur_base_tag == EARLY_DTCM_TAG);
            assign cur_tag_ok_m1 = cur_early_ctrl_ok && (cur_base_tag == EARLY_DTCM_TAG_M1);
            assign cur_tag_ok_p1 = cur_early_ctrl_ok && (cur_base_tag == EARLY_DTCM_TAG_P1);
            assign cur_dtcm_early_cand =
                (current_mem_addr_carry_lo == dec_imm_i[`BUS_ADDR_WIDTH-1]) ? cur_tag_ok_eq :
                current_mem_addr_carry_lo                                   ? cur_tag_ok_m1 :
                                                                              cur_tag_ok_p1;

            assign wait_base_tag =
                wait_rs1_rdata_mem_fast[`BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH];
            assign wait_early_load_ok =
                wait_is_load && !(ENABLE_A && wait_dec_info_bus[`DECINFO_MEM_AMO]);
            assign wait_early_load_split =
                (wait_dec_info_bus[`DECINFO_MEM_LW] &&
                 (wait_mem_addr_sum[1:0] != 2'b00)) ||
                ((wait_dec_info_bus[`DECINFO_MEM_LH] ||
                  wait_dec_info_bus[`DECINFO_MEM_LHU]) &&
                 (wait_mem_addr_sum[1:0] == 2'b11));
            assign wait_early_ctrl_ok =
                wait_early_load_ok && !wait_early_load_split;
            assign wait_tag_ok_eq = wait_early_ctrl_ok && (wait_base_tag == EARLY_DTCM_TAG);
            assign wait_tag_ok_m1 = wait_early_ctrl_ok && (wait_base_tag == EARLY_DTCM_TAG_M1);
            assign wait_tag_ok_p1 = wait_early_ctrl_ok && (wait_base_tag == EARLY_DTCM_TAG_P1);
            assign wait_dtcm_early_cand =
                (wait_mem_addr_carry_lo == wait_dec_imm[`BUS_ADDR_WIDTH-1]) ? wait_tag_ok_eq :
                wait_mem_addr_carry_lo                                      ? wait_tag_ok_m1 :
                                                                              wait_tag_ok_p1;

            assign dtcm_early_cand =
                lsu_dtcm_early_ready_i &&
                (issue_from_wait ? wait_dtcm_early_cand : cur_dtcm_early_cand);

            // P5 下 issue_inst_valid (= issue_hdu_accept) 已包含 !stall_flag_i[`CU_STALL_DISPATCH]
            assign dtcm_early_re_o = issue_inst_valid && dtcm_early_cand;
            assign dtcm_early_raddr_o =
                issue_mem_addr_precomputed[`DTCM_ADDR_WIDTH-1:0];

            assign issue_lsu_hot_hit                = dtcm_early_cand;
            assign issue_lsu_hot_way                = 1'b0;
            assign issue_lsu_hot_nonraw_hit         = dtcm_early_cand;
            assign issue_lsu_hot_nonraw_way         = 1'b0;
            assign issue_lsu_hot_raw_hit            = 1'b0;
            assign issue_lsu_hot_raw_way            = 1'b0;
            assign issue_lsu_hot_cache_epoch        = {LSU_HOT_CACHE_EPOCH_WIDTH{1'b0}};
            assign pipe_lsu_hot_cache_meta_conflict = 1'b0;
            assign lsu_hot_cache_hit_o              = pipe_lsu_hot_cache_hit;
            assign lsu_hot_cache_way_o              = 1'b0;
        end else if (ENABLE_LSU_HOT_CACHE) begin : gen_dispatch_lsu_hot_cache
            assign dtcm_early_re_o    = 1'b0;
            assign dtcm_early_raddr_o = {`DTCM_ADDR_WIDTH{1'b0}};
            localparam int HOT_CACHE_DEPTH_REQ =
                (LSU_HOT_CACHE_DEPTH < 1) ? 1 : LSU_HOT_CACHE_DEPTH;
            localparam int HOT_CACHE_DEPTH =
                (HOT_CACHE_DEPTH_REQ <= 1)  ? 1  :
                (HOT_CACHE_DEPTH_REQ <= 2)  ? 2  :
                (HOT_CACHE_DEPTH_REQ <= 4)  ? 4  :
                (HOT_CACHE_DEPTH_REQ <= 8)  ? 8  :
                (HOT_CACHE_DEPTH_REQ <= 16)  ? 16  :
                (HOT_CACHE_DEPTH_REQ <= 32)  ? 32  :
                (HOT_CACHE_DEPTH_REQ <= 64)  ? 64  : 128;
            localparam int HOT_CACHE_WAYS_REQ =
                (LSU_HOT_CACHE_WAYS < 2) ? 1 : 2;
            localparam int HOT_CACHE_WAYS =
                (HOT_CACHE_DEPTH <= 1) ? 1 : HOT_CACHE_WAYS_REQ;
            localparam int HOT_CACHE_SETS =
                HOT_CACHE_DEPTH / HOT_CACHE_WAYS;
            localparam int HOT_CACHE_INDEX_BITS =
                (HOT_CACHE_SETS <= 1) ? 0 : $clog2(HOT_CACHE_SETS);
            localparam int HOT_CACHE_IDX_WIDTH =
                (HOT_CACHE_INDEX_BITS == 0) ? 1 : HOT_CACHE_INDEX_BITS;
            localparam int HOT_CACHE_BYTE_BITS = $clog2(`BUS_DATA_WIDTH / 8);
            localparam int HOT_CACHE_OFFSET_BEAT_WIDTH =
                `DTCM_ADDR_WIDTH - HOT_CACHE_BYTE_BITS;
            localparam int HOT_CACHE_TAG_WIDTH =
                HOT_CACHE_OFFSET_BEAT_WIDTH - HOT_CACHE_INDEX_BITS;
            localparam int HOT_CACHE_DTCM_TAG_WIDTH =
                `BUS_ADDR_WIDTH - `DTCM_ADDR_WIDTH;
            localparam logic [`BUS_ADDR_WIDTH-1:0] HOT_CACHE_DTCM_BASE =
                `DTCM_BASE_ADDR;
            localparam logic [HOT_CACHE_DTCM_TAG_WIDTH-1:0] HOT_CACHE_DTCM_TAG =
                HOT_CACHE_DTCM_BASE[`BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH];

            logic [HOT_CACHE_SETS-1:0] hot_valid0;
            logic [HOT_CACHE_SETS-1:0] hot_valid1;
            logic [HOT_CACHE_TAG_WIDTH-1:0] hot_tag0 [0:HOT_CACHE_SETS-1];
            logic [HOT_CACHE_TAG_WIDTH-1:0] hot_tag1 [0:HOT_CACHE_SETS-1];

            localparam int HOT_META_LANES = 4;
            localparam int HOT_META_LIVE_STORE_LANE = 0;
            localparam int HOT_META_QUEUED_STORE_LANE = 1;
            localparam int HOT_META_SPLIT_STORE_LANE = 2;
            localparam int HOT_META_FILL_LANE = 3;
            logic [HOT_META_LANES-1:0] meta_event_valid;
            assign meta_event_valid = {
                lsu_hot_cache_meta_fill_valid_i,
                lsu_hot_cache_meta_split_store_valid_i,
                lsu_hot_cache_meta_queued_store_valid_i,
                lsu_hot_cache_meta_live_store_valid_i
            };
            // Only the fill event and the pre-handshake store notice can
            // cancel a pipe hot lookup.  Confirmed store events remain in
            // meta_event_valid for directory/data updates, but no longer
            // feed this timing-sensitive cancellation cone.
            // 使用预握手填充有效位与预握手存储通知，彻底断开 AWREADY 到冲突寄存器的组合链
            logic [HOT_META_LANES-1:0] meta_collision_valid;
            assign meta_collision_valid = {
                lsu_hot_cache_meta_fill_preflight_i,
                1'b0,
                1'b0,
                lsu_hot_cache_meta_store_pending_valid_i
            };
            // 性能配置在热缓存地址、标签或失效状态变化时生成一次紧凑写入请求，选择过程完全在发射模块内完成
            // 写入请求只携带热缓存索引、标签和有效状态，避免完整 LSU 地址参与待处理更新事件寄存器的更新
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] compact_meta_hot_beat;
            assign compact_meta_hot_beat =
                lsu_hot_cache_meta_live_store_valid_i ?
                    lsu_hot_cache_meta_live_store_beat_i :
                lsu_hot_cache_meta_queued_store_valid_i ?
                    lsu_hot_cache_meta_queued_store_beat_i :
                lsu_hot_cache_meta_split_store_valid_i ?
                    lsu_hot_cache_meta_split_store_beat_i :
                lsu_hot_cache_meta_fill_valid_i ?
                    lsu_hot_cache_meta_fill_beat_i :
                {HOT_CACHE_OFFSET_BEAT_WIDTH{1'b0}};
            logic compact_meta_hot_valid;
            assign compact_meta_hot_valid = |meta_event_valid;
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] meta_hot_beat;
            assign meta_hot_beat =
                ((PIPELINE_STAGES == 5) && ENABLE_BPU_ENHANCED) ?
                compact_meta_hot_beat :
                lsu_hot_cache_meta_addr_i[
                    `DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
            logic meta_hot_event_valid;
            assign meta_hot_event_valid =
                ((PIPELINE_STAGES == 5) && ENABLE_BPU_ENHANCED) ?
                compact_meta_hot_valid : lsu_hot_cache_meta_valid_i;
            // 全表失效仅由原子操作触发，直接使用 LSU 预握手全清信号避免经 meta_event_valid 引入 AWREADY
            logic meta_hot_event_full_clear;
            assign meta_hot_event_full_clear =
                lsu_hot_cache_meta_full_clear_i;
            logic [HOT_CACHE_IDX_WIDTH-1:0] meta_hot_idx;
            logic [HOT_CACHE_TAG_WIDTH-1:0] meta_hot_tag;
            logic [HOT_META_LANES-1:0][HOT_CACHE_IDX_WIDTH-1:0]
                meta_collision_idx;

            // 单项热缓存没有组索引，多项热缓存从对齐地址中分离组号和标签以缩小比较范围
            if (HOT_CACHE_INDEX_BITS == 0) begin : gen_meta_hot_single_entry_index
                assign meta_hot_idx = {HOT_CACHE_IDX_WIDTH{1'b0}};
                assign meta_hot_tag = meta_hot_beat;
                for (genvar meta_lane = 0;
                     meta_lane < HOT_META_LANES;
                     meta_lane++) begin : gen_meta_collision_single_entry_index
                    assign meta_collision_idx[meta_lane] =
                        {HOT_CACHE_IDX_WIDTH{1'b0}};
                end
            end else begin : gen_meta_hot_multi_entry_index
                assign meta_hot_idx =
                    meta_hot_beat[HOT_CACHE_INDEX_BITS-1:0];
                assign meta_hot_tag =
                    meta_hot_beat[
                        HOT_CACHE_OFFSET_BEAT_WIDTH-1:HOT_CACHE_INDEX_BITS];
                assign meta_collision_idx[HOT_META_LIVE_STORE_LANE] =
                    lsu_hot_cache_meta_store_pending_beat_i[
                        HOT_CACHE_INDEX_BITS-1:0];
                assign meta_collision_idx[HOT_META_QUEUED_STORE_LANE] =
                    lsu_hot_cache_meta_queued_store_beat_i[
                        HOT_CACHE_INDEX_BITS-1:0];
                assign meta_collision_idx[HOT_META_SPLIT_STORE_LANE] =
                    lsu_hot_cache_meta_split_store_beat_i[
                        HOT_CACHE_INDEX_BITS-1:0];
                assign meta_collision_idx[HOT_META_FILL_LANE] =
                    lsu_hot_cache_meta_fill_beat_i[
                        HOT_CACHE_INDEX_BITS-1:0];
            end

            // LSU 的地址、标签和失效事件先寄存一拍，再驱动各标签 RAM 的写使能
            // 查询逻辑会叠加当前发射寄存器与已保存的有效位、标签和路号
            // 因此在 RAM 于下一时钟沿更新前，查询仍能看到填充和清除事件
            logic hot_meta_event_valid_q;
            logic hot_meta_event_clear_q;
            logic hot_meta_event_full_q;
            logic [HOT_CACHE_IDX_WIDTH-1:0] hot_meta_event_idx_q;
            logic [HOT_CACHE_TAG_WIDTH-1:0] hot_meta_event_tag_q;
            logic hot_meta_event_way_q;
            // 热缓存更新事件先寄存，当前查找只叠加该窄事件而不等待分布式 RAM 写入
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    hot_meta_event_valid_q <= 1'b0;
                    hot_meta_event_clear_q <= 1'b0;
                    hot_meta_event_full_q <= 1'b0;
                    hot_meta_event_idx_q <= {HOT_CACHE_IDX_WIDTH{1'b0}};
                    hot_meta_event_tag_q <= {HOT_CACHE_TAG_WIDTH{1'b0}};
                    hot_meta_event_way_q <= 1'b0;
                end else begin
                    hot_meta_event_valid_q <=
                        lsu_hot_cache_meta_clear_i || meta_hot_event_valid;
                    hot_meta_event_clear_q <= lsu_hot_cache_meta_clear_i;
                    hot_meta_event_full_q <= meta_hot_event_full_clear;
                    if (meta_hot_event_valid) begin
                        hot_meta_event_idx_q <= meta_hot_idx;
                        hot_meta_event_tag_q <= meta_hot_tag;
                        hot_meta_event_way_q <= lsu_hot_cache_meta_way_i;
                    end
                end
            end

            // 原始寄存器堆 RAM 值、当前周期架构写回数据和每个保留 AGU 转发值各自使用独立的偏移加法器与读端口
            // 各查询先得到一位命中结果，再选择结果，GPR 地址匹配和当前周期写回选择器不再位于加法器和标签 RAM 读取之前
            // 普通对齐 load 的热缓存查询只需标准 32 位 I 型立即数，该局部扩展不接入实际
            // mem_addr 的通用译码立即数逻辑，也不会改变 C 指令在 IDU 前已完成的解压结果
            logic [`REG_DATA_WIDTH-1:0] current_hot_i_imm;
            assign current_hot_i_imm =
                {{(`REG_DATA_WIDTH-12){inst_i[31]}}, inst_i[31:20]};
            logic [`DTCM_ADDR_WIDTH-1:0] current_hot_base_offset;
            assign current_hot_base_offset =
                rs1_raw_rdata_i[`DTCM_ADDR_WIDTH-1:0];
            logic [`DTCM_ADDR_WIDTH-1:0] current_hot_offset;
            assign current_hot_offset =
                current_hot_base_offset +
                current_hot_i_imm[`DTCM_ADDR_WIDTH-1:0];
            logic current_hot_offset_wrap;
            assign current_hot_offset_wrap =
                current_hot_i_imm[`REG_DATA_WIDTH-1] ?
                    (current_hot_offset > current_hot_base_offset) :
                    (current_hot_offset < current_hot_base_offset);
            logic current_hot_cacheable;
            assign current_hot_cacheable =
                !current_hot_offset_wrap &&
                (rs1_raw_rdata_i[
                    `BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                 HOT_CACHE_DTCM_TAG);
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] current_hot_beat;
            assign current_hot_beat =
                current_hot_offset[
                    `DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
            logic [HOT_CACHE_IDX_WIDTH-1:0] current_hot_idx;
            logic [HOT_CACHE_TAG_WIDTH-1:0] current_hot_tag;

            if (HOT_CACHE_INDEX_BITS == 0) begin : gen_current_hot_single_entry_index
                assign current_hot_idx = {HOT_CACHE_IDX_WIDTH{1'b0}};
                assign current_hot_tag = current_hot_beat;
            end else begin : gen_current_hot_multi_entry_index
                assign current_hot_idx = current_hot_beat[HOT_CACHE_INDEX_BITS-1:0];
                assign current_hot_tag =
                    current_hot_beat[HOT_CACHE_OFFSET_BEAT_WIDTH-1:HOT_CACHE_INDEX_BITS];
            end

            logic current_hot_match0;
            logic current_hot_match1;
            hot_cache_pending_match #(
                .TAG_WIDTH(HOT_CACHE_TAG_WIDTH),
                .IDX_WIDTH(HOT_CACHE_IDX_WIDTH),
                .WAYS(HOT_CACHE_WAYS)
            ) u_current_hot_pending_match (
                .lookup_cacheable_i(current_hot_cacheable),
                .lookup_idx_i(current_hot_idx),
                .lookup_tag_i(current_hot_tag),
                .stored_valid0_i(hot_valid0[current_hot_idx]),
                .stored_tag0_i(hot_tag0[current_hot_idx]),
                .stored_valid1_i(hot_valid1[current_hot_idx]),
                .stored_tag1_i(hot_tag1[current_hot_idx]),
                .pending_valid_i(hot_meta_event_valid_q),
                .pending_clear_i(hot_meta_event_clear_q),
                .pending_full_i(hot_meta_event_full_q),
                .pending_idx_i(hot_meta_event_idx_q),
                .pending_tag_i(hot_meta_event_tag_q),
                .pending_way_i(hot_meta_event_way_q),
                .match0_o(current_hot_match0),
                .match1_o(current_hot_match1)
            );
            logic current_hot_match;
            assign current_hot_match = current_hot_match0 || current_hot_match1;
            logic current_hot_way;
            assign current_hot_way = current_hot_match1 && !current_hot_match0;

            logic current_hot_misaligned_load;
            assign current_hot_misaligned_load =
                (dec_info_bus_i[`DECINFO_MEM_LW] &&
                 (current_hot_offset[1:0] != 2'b00)) ||
                ((dec_info_bus_i[`DECINFO_MEM_LH] ||
                  dec_info_bus_i[`DECINFO_MEM_LHU]) &&
                 current_hot_offset[0]) ||
                (ENABLE_RV64 && dec_info_bus_i[`DECINFO_MEM_LWU] &&
                 (current_hot_offset[1:0] != 2'b00)) ||
                (ENABLE_RV64 && dec_info_bus_i[`DECINFO_MEM_LD] &&
                 (current_hot_offset[2:0] != 3'b000));
            logic current_hot_load_candidate;
            assign current_hot_load_candidate =
                current_is_load &&
                !current_hot_misaligned_load &&
                !(ENABLE_A && dec_info_bus_i[`DECINFO_MEM_AMO]);

            // GPR 读值依次选择 x0、当前周期 WBU 写回数据和原始 RAM 字
            // WBU 数据来源选择器如果位于地址加法器和热缓存标签查询之前会延长控制路径
    // 本块先独立检查每路已寄存 WBU 写回数据，再根据三个单比特查询结果选择来源
            logic [7:0] commit_src_hot_load_candidate;
            logic [7:0] commit_src_hot_hit_candidate;
            logic [7:0] commit_src_hot_way_candidate;
            logic [HOT_META_LANES-1:0][7:0]
                commit_src_hot_idx_match;
            assign commit_src_hot_load_candidate[0] = 1'b0;
            assign commit_src_hot_hit_candidate[0] = 1'b0;
            assign commit_src_hot_way_candidate[0] = 1'b0;
            for (genvar meta_lane = 0;
                 meta_lane < HOT_META_LANES;
                 meta_lane++) begin : gen_commit_meta_collision_zero
                assign commit_src_hot_idx_match[meta_lane][0] = 1'b0;
            end

            // 提交侧对每个候选来源独立查询热缓存标签，最后只挑选与当前提交匹配的一路
            for (genvar commit_hot_src = 1;
                 commit_hot_src < 8;
                 commit_hot_src = commit_hot_src + 1) begin : gen_commit_hot_lookup
                logic [`REG_DATA_WIDTH-1:0] commit_src_wdata;
                assign commit_src_wdata =
                    commit_reg_wdata_candidates_i[commit_hot_src];
                // 该查询只有在对齐的普通加载指令下才会使用，因此地址立即数固定取译码指令的 I 型立即数字段
                // 直接在本地提取该字段，可以避免通用多格式立即数译码同时驱动所有并行 WBU 来源查询
                logic [`REG_DATA_WIDTH-1:0] commit_hot_i_imm;
                assign commit_hot_i_imm =
                    {{(`REG_DATA_WIDTH-12){inst_i[31]}}, inst_i[31:20]};
                logic [`DTCM_ADDR_WIDTH-1:0] commit_hot_base_offset;
                assign commit_hot_base_offset =
                    commit_src_wdata[`DTCM_ADDR_WIDTH-1:0];
                logic [`DTCM_ADDR_WIDTH-1:0] commit_hot_offset;
                assign commit_hot_offset =
                    commit_hot_base_offset +
                    commit_hot_i_imm[`DTCM_ADDR_WIDTH-1:0];
                logic commit_hot_offset_wrap;
                assign commit_hot_offset_wrap =
                    commit_hot_i_imm[`REG_DATA_WIDTH-1] ?
                        (commit_hot_offset > commit_hot_base_offset) :
                        (commit_hot_offset < commit_hot_base_offset);
                logic commit_hot_cacheable;
                assign commit_hot_cacheable =
                    !commit_hot_offset_wrap &&
                    (commit_src_wdata[
                        `BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                     HOT_CACHE_DTCM_TAG);
                logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] commit_hot_beat;
                assign commit_hot_beat =
                    commit_hot_offset[
                        `DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
                logic [HOT_CACHE_IDX_WIDTH-1:0] commit_hot_idx;
                logic [HOT_CACHE_TAG_WIDTH-1:0] commit_hot_tag;

                if (HOT_CACHE_INDEX_BITS == 0) begin : gen_single_entry_index
                    assign commit_hot_idx = {HOT_CACHE_IDX_WIDTH{1'b0}};
                    assign commit_hot_tag = commit_hot_beat;
                end else begin : gen_multi_entry_index
                    assign commit_hot_idx =
                        commit_hot_beat[HOT_CACHE_INDEX_BITS-1:0];
                    assign commit_hot_tag =
                        commit_hot_beat[
                            HOT_CACHE_OFFSET_BEAT_WIDTH-1:
                            HOT_CACHE_INDEX_BITS];
                end

                logic commit_hot_match0;
                logic commit_hot_match1;
                hot_cache_pending_match #(
                    .TAG_WIDTH(HOT_CACHE_TAG_WIDTH),
                    .IDX_WIDTH(HOT_CACHE_IDX_WIDTH),
                    .WAYS(HOT_CACHE_WAYS)
                ) u_commit_hot_pending_match (
                    .lookup_cacheable_i(commit_hot_cacheable),
                    .lookup_idx_i(commit_hot_idx),
                    .lookup_tag_i(commit_hot_tag),
                    .stored_valid0_i(hot_valid0[commit_hot_idx]),
                    .stored_tag0_i(hot_tag0[commit_hot_idx]),
                    .stored_valid1_i(hot_valid1[commit_hot_idx]),
                    .stored_tag1_i(hot_tag1[commit_hot_idx]),
                    .pending_valid_i(hot_meta_event_valid_q),
                    .pending_clear_i(hot_meta_event_clear_q),
                    .pending_full_i(hot_meta_event_full_q),
                    .pending_idx_i(hot_meta_event_idx_q),
                    .pending_tag_i(hot_meta_event_tag_q),
                    .pending_way_i(hot_meta_event_way_q),
                    .match0_o(commit_hot_match0),
                    .match1_o(commit_hot_match1)
                );
                logic commit_hot_match;
                assign commit_hot_match =
                    commit_hot_match0 || commit_hot_match1;
                logic commit_hot_misaligned_load;
                assign commit_hot_misaligned_load =
                    (dec_info_bus_i[`DECINFO_MEM_LW] &&
                     (commit_hot_offset[1:0] != 2'b00)) ||
                    ((dec_info_bus_i[`DECINFO_MEM_LH] ||
                      dec_info_bus_i[`DECINFO_MEM_LHU]) &&
                     commit_hot_offset[0]) ||
                    (ENABLE_RV64 && dec_info_bus_i[`DECINFO_MEM_LWU] &&
                     (commit_hot_offset[1:0] != 2'b00)) ||
                    (ENABLE_RV64 && dec_info_bus_i[`DECINFO_MEM_LD] &&
                     (commit_hot_offset[2:0] != 3'b000));
                assign commit_src_hot_load_candidate[commit_hot_src] =
                    current_is_load &&
                    !commit_hot_misaligned_load &&
                    !(ENABLE_A && dec_info_bus_i[`DECINFO_MEM_AMO]);
                assign commit_src_hot_hit_candidate[commit_hot_src] =
                    commit_src_hot_load_candidate[commit_hot_src] &&
                    commit_hot_match;
                assign commit_src_hot_way_candidate[commit_hot_src] =
                    commit_hot_match1 && !commit_hot_match0;
                for (genvar meta_lane = 0;
                     meta_lane < HOT_META_LANES;
                     meta_lane++) begin : gen_meta_collision_match
                    assign commit_src_hot_idx_match
                        [meta_lane][commit_hot_src] =
                        commit_src_hot_load_candidate[commit_hot_src] &&
                        (meta_collision_idx[meta_lane] == commit_hot_idx);
                end
            end

            logic commit_hot_load_candidate;
            assign commit_hot_load_candidate =
                commit_src_hot_load_candidate[commit_reg_wdata_src_sel_i];
            logic commit_hot_load_hit_candidate;
            assign commit_hot_load_hit_candidate =
                commit_src_hot_hit_candidate[commit_reg_wdata_src_sel_i];
            logic commit_hot_way;
            assign commit_hot_way =
                commit_src_hot_way_candidate[commit_reg_wdata_src_sel_i];
            logic [HOT_META_LANES-1:0] commit_hot_idx_match;
            for (genvar meta_lane = 0;
                 meta_lane < HOT_META_LANES;
                 meta_lane++) begin : gen_commit_meta_collision_select
                assign commit_hot_idx_match[meta_lane] =
                    commit_src_hot_idx_match[meta_lane]
                        [commit_reg_wdata_src_sel_i];
            end

            // 保留 AGU 值的数量只有 2**COMMIT_ID_WIDTH 个，KC705 配置为四个
            // 为每个保留值复制小型分布式标签 RAM，比把较晚的 HDU 依赖编号选择器放在偏移加法器和 RAM 读取之前更省面积
            // 有效位向量仍然共享，按编号读取不携带 HDU 或依赖编号信号
            logic [AGU_FORWARD_DEPTH-1:0] current_fwd_hot_load_candidate;
            logic [AGU_FORWARD_DEPTH-1:0] current_fwd_hot_hit_candidate;
            logic [AGU_FORWARD_DEPTH-1:0] current_fwd_hot_way_candidate;
            logic [HOT_META_LANES-1:0][AGU_FORWARD_DEPTH-1:0]
                current_fwd_hot_idx_match;
            logic [AGU_FORWARD_DEPTH-1:0] wait_fwd_hot_load_candidate;
            logic [AGU_FORWARD_DEPTH-1:0] wait_fwd_hot_hit_candidate;
            logic [AGU_FORWARD_DEPTH-1:0] wait_fwd_hot_way_candidate;
            logic [HOT_META_LANES-1:0][AGU_FORWARD_DEPTH-1:0]
                wait_fwd_hot_idx_match;
            // 转发侧以源操作数为单位并行查询热缓存，避免串行选择后再访问标签
            for (genvar hot_fwd_id = 0;
                 hot_fwd_id < AGU_FORWARD_DEPTH;
                 hot_fwd_id = hot_fwd_id + 1) begin : gen_current_fwd_hot_lookup
                logic [`REG_DATA_WIDTH-1:0] current_fwd_hot_i_imm;
                assign current_fwd_hot_i_imm =
                    {{(`REG_DATA_WIDTH-12){inst_i[31]}}, inst_i[31:20]};
                logic [`DTCM_ADDR_WIDTH-1:0] fwd_hot_base_offset;
                assign fwd_hot_base_offset =
                    agu_forward_data[hot_fwd_id][`DTCM_ADDR_WIDTH-1:0];
                logic [`DTCM_ADDR_WIDTH-1:0] fwd_hot_offset;
                assign fwd_hot_offset =
                    fwd_hot_base_offset +
                    current_fwd_hot_i_imm[`DTCM_ADDR_WIDTH-1:0];
                logic fwd_hot_offset_wrap;
                assign fwd_hot_offset_wrap =
                    current_fwd_hot_i_imm[`REG_DATA_WIDTH-1] ?
                        (fwd_hot_offset > fwd_hot_base_offset) :
                        (fwd_hot_offset < fwd_hot_base_offset);
                logic fwd_hot_cacheable;
                assign fwd_hot_cacheable =
                    !fwd_hot_offset_wrap &&
                    (agu_forward_data[hot_fwd_id][
                        `BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                     HOT_CACHE_DTCM_TAG);
                logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] fwd_hot_beat;
                assign fwd_hot_beat =
                    fwd_hot_offset[
                        `DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
                logic [HOT_CACHE_IDX_WIDTH-1:0] fwd_hot_idx;
                logic [HOT_CACHE_TAG_WIDTH-1:0] fwd_hot_tag;

                if (HOT_CACHE_INDEX_BITS == 0) begin : gen_single_entry_index
                    assign fwd_hot_idx = {HOT_CACHE_IDX_WIDTH{1'b0}};
                    assign fwd_hot_tag = fwd_hot_beat;
                end else begin : gen_multi_entry_index
                    assign fwd_hot_idx =
                        fwd_hot_beat[HOT_CACHE_INDEX_BITS-1:0];
                    assign fwd_hot_tag =
                        fwd_hot_beat[
                            HOT_CACHE_OFFSET_BEAT_WIDTH-1:HOT_CACHE_INDEX_BITS];
                end

                logic [HOT_CACHE_TAG_WIDTH-1:0]
                    fwd_hot_tag0 [0:HOT_CACHE_SETS-1];
                logic [HOT_CACHE_TAG_WIDTH-1:0]
                    fwd_hot_tag1 [0:HOT_CACHE_SETS-1];

                logic fwd_hot_match0;
                logic fwd_hot_match1;
                hot_cache_pending_match #(
                    .TAG_WIDTH(HOT_CACHE_TAG_WIDTH),
                    .IDX_WIDTH(HOT_CACHE_IDX_WIDTH),
                    .WAYS(HOT_CACHE_WAYS)
                ) u_fwd_hot_pending_match (
                    .lookup_cacheable_i(fwd_hot_cacheable),
                    .lookup_idx_i(fwd_hot_idx),
                    .lookup_tag_i(fwd_hot_tag),
                    .stored_valid0_i(hot_valid0[fwd_hot_idx]),
                    .stored_tag0_i(fwd_hot_tag0[fwd_hot_idx]),
                    .stored_valid1_i(hot_valid1[fwd_hot_idx]),
                    .stored_tag1_i(fwd_hot_tag1[fwd_hot_idx]),
                    .pending_valid_i(hot_meta_event_valid_q),
                    .pending_clear_i(hot_meta_event_clear_q),
                    .pending_full_i(hot_meta_event_full_q),
                    .pending_idx_i(hot_meta_event_idx_q),
                    .pending_tag_i(hot_meta_event_tag_q),
                    .pending_way_i(hot_meta_event_way_q),
                    .match0_o(fwd_hot_match0),
                    .match1_o(fwd_hot_match1)
                );
                logic fwd_hot_match;
                assign fwd_hot_match = fwd_hot_match0 || fwd_hot_match1;
                logic fwd_hot_misaligned_load;
                assign fwd_hot_misaligned_load =
                    (dec_info_bus_i[`DECINFO_MEM_LW] &&
                     (fwd_hot_offset[1:0] != 2'b00)) ||
                    ((dec_info_bus_i[`DECINFO_MEM_LH] ||
                      dec_info_bus_i[`DECINFO_MEM_LHU]) &&
                     fwd_hot_offset[0]) ||
                    (ENABLE_RV64 && dec_info_bus_i[`DECINFO_MEM_LWU] &&
                     (fwd_hot_offset[1:0] != 2'b00)) ||
                    (ENABLE_RV64 && dec_info_bus_i[`DECINFO_MEM_LD] &&
                     (fwd_hot_offset[2:0] != 3'b000));
                logic fwd_hot_load_candidate;
                assign fwd_hot_load_candidate =
                    current_is_load &&
                    !fwd_hot_misaligned_load &&
                    !(ENABLE_A && dec_info_bus_i[`DECINFO_MEM_AMO]);

                assign current_fwd_hot_load_candidate[hot_fwd_id] =
                    fwd_hot_load_candidate;
                assign current_fwd_hot_hit_candidate[hot_fwd_id] =
                    current_fwd_hot_load_candidate[hot_fwd_id] &&
                    fwd_hot_match;
                assign current_fwd_hot_way_candidate[hot_fwd_id] =
                    fwd_hot_match1 && !fwd_hot_match0;
                for (genvar meta_lane = 0;
                     meta_lane < HOT_META_LANES;
                     meta_lane++) begin : gen_current_meta_collision_match
                    assign current_fwd_hot_idx_match
                        [meta_lane][hot_fwd_id] =
                        fwd_hot_load_candidate &&
                        (meta_collision_idx[meta_lane] == fwd_hot_idx);
                end

                // 被保持的读可以由任意保留 AGU 结果来源唤醒
                // 依赖有效位在偏移加法器和热缓存标签读取前选择 agu_forward_data，并使用保存的立即数并行检查每个来源
                // 只有有效位和编号同时匹配时才采用命中结果
                logic [`REG_DATA_WIDTH-1:0] wait_fwd_hot_i_imm;
                assign wait_fwd_hot_i_imm =
                    {{(`REG_DATA_WIDTH-12){wait_inst[31]}}, wait_inst[31:20]};
                logic [`DTCM_ADDR_WIDTH-1:0] wait_fwd_hot_base_offset;
                assign wait_fwd_hot_base_offset =
                    agu_forward_data[hot_fwd_id][`DTCM_ADDR_WIDTH-1:0];
                logic [`DTCM_ADDR_WIDTH-1:0] wait_fwd_hot_offset;
                assign wait_fwd_hot_offset =
                    wait_fwd_hot_base_offset +
                    wait_fwd_hot_i_imm[`DTCM_ADDR_WIDTH-1:0];
                logic wait_fwd_hot_offset_wrap;
                assign wait_fwd_hot_offset_wrap =
                    wait_fwd_hot_i_imm[`REG_DATA_WIDTH-1] ?
                        (wait_fwd_hot_offset > wait_fwd_hot_base_offset) :
                        (wait_fwd_hot_offset < wait_fwd_hot_base_offset);
                logic wait_fwd_hot_cacheable;
                assign wait_fwd_hot_cacheable =
                    !wait_fwd_hot_offset_wrap &&
                    (agu_forward_data[hot_fwd_id][
                        `BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                     HOT_CACHE_DTCM_TAG);
                logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] wait_fwd_hot_beat;
                assign wait_fwd_hot_beat =
                    wait_fwd_hot_offset[
                        `DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
                logic [HOT_CACHE_IDX_WIDTH-1:0] wait_fwd_hot_idx;
                logic [HOT_CACHE_TAG_WIDTH-1:0] wait_fwd_hot_tag;

                if (HOT_CACHE_INDEX_BITS == 0) begin : gen_wait_single_entry_index
                    assign wait_fwd_hot_idx = {HOT_CACHE_IDX_WIDTH{1'b0}};
                    assign wait_fwd_hot_tag = wait_fwd_hot_beat;
                end else begin : gen_wait_multi_entry_index
                    assign wait_fwd_hot_idx =
                        wait_fwd_hot_beat[HOT_CACHE_INDEX_BITS-1:0];
                    assign wait_fwd_hot_tag =
                        wait_fwd_hot_beat[
                            HOT_CACHE_OFFSET_BEAT_WIDTH-1:HOT_CACHE_INDEX_BITS];
                end

                logic wait_fwd_hot_match0;
                logic wait_fwd_hot_match1;
                hot_cache_pending_match #(
                    .TAG_WIDTH(HOT_CACHE_TAG_WIDTH),
                    .IDX_WIDTH(HOT_CACHE_IDX_WIDTH),
                    .WAYS(HOT_CACHE_WAYS)
                ) u_wait_fwd_hot_pending_match (
                    .lookup_cacheable_i(wait_fwd_hot_cacheable),
                    .lookup_idx_i(wait_fwd_hot_idx),
                    .lookup_tag_i(wait_fwd_hot_tag),
                    .stored_valid0_i(hot_valid0[wait_fwd_hot_idx]),
                    .stored_tag0_i(fwd_hot_tag0[wait_fwd_hot_idx]),
                    .stored_valid1_i(hot_valid1[wait_fwd_hot_idx]),
                    .stored_tag1_i(fwd_hot_tag1[wait_fwd_hot_idx]),
                    .pending_valid_i(hot_meta_event_valid_q),
                    .pending_clear_i(hot_meta_event_clear_q),
                    .pending_full_i(hot_meta_event_full_q),
                    .pending_idx_i(hot_meta_event_idx_q),
                    .pending_tag_i(hot_meta_event_tag_q),
                    .pending_way_i(hot_meta_event_way_q),
                    .match0_o(wait_fwd_hot_match0),
                    .match1_o(wait_fwd_hot_match1)
                );
                logic wait_fwd_hot_match;
                assign wait_fwd_hot_match =
                    wait_fwd_hot_match0 || wait_fwd_hot_match1;
                logic wait_fwd_hot_misaligned_load;
                assign wait_fwd_hot_misaligned_load =
                    (wait_dec_info_bus[`DECINFO_MEM_LW] &&
                     (wait_fwd_hot_offset[1:0] != 2'b00)) ||
                    ((wait_dec_info_bus[`DECINFO_MEM_LH] ||
                      wait_dec_info_bus[`DECINFO_MEM_LHU]) &&
                     wait_fwd_hot_offset[0]) ||
                    (ENABLE_RV64 && wait_dec_info_bus[`DECINFO_MEM_LWU] &&
                     (wait_fwd_hot_offset[1:0] != 2'b00)) ||
                    (ENABLE_RV64 && wait_dec_info_bus[`DECINFO_MEM_LD] &&
                     (wait_fwd_hot_offset[2:0] != 3'b000));
                logic wait_fwd_hot_load_eligible;
                assign wait_fwd_hot_load_eligible =
                    wait_is_load &&
                    !wait_fwd_hot_misaligned_load &&
                    !(ENABLE_A && wait_dec_info_bus[`DECINFO_MEM_AMO]);

                assign wait_fwd_hot_load_candidate[hot_fwd_id] =
                    wait_fwd_hot_load_eligible;
                assign wait_fwd_hot_hit_candidate[hot_fwd_id] =
                    wait_fwd_hot_load_eligible && wait_fwd_hot_match;
                assign wait_fwd_hot_way_candidate[hot_fwd_id] =
                    wait_fwd_hot_match1 && !wait_fwd_hot_match0;
                for (genvar meta_lane = 0;
                     meta_lane < HOT_META_LANES;
                     meta_lane++) begin : gen_wait_meta_collision_match
                    assign wait_fwd_hot_idx_match
                        [meta_lane][hot_fwd_id] =
                        wait_fwd_hot_load_eligible &&
                        (meta_collision_idx[meta_lane] == wait_fwd_hot_idx);
                end

            // 等待槽对应的热缓存更新事件在本地保存，后续填充或失效不会依赖外部宽控制信号
                always_ff @(posedge clk) begin
                    if (hot_meta_event_valid_q &&
                        !hot_meta_event_clear_q) begin
                        if (hot_meta_event_way_q) begin
                            fwd_hot_tag1[hot_meta_event_idx_q] <=
                                hot_meta_event_tag_q;
                        end else begin
                            fwd_hot_tag0[hot_meta_event_idx_q] <=
                                hot_meta_event_tag_q;
                        end
                    end
                end
            end

            // 已解析操作数的查询与上方保存的 AGU 结果总线独立
            // 因此唤醒有效位不能选择送入该加法器或标签 RAM 的地址
            logic wait_hot_base_ready;
            assign wait_hot_base_ready =
                wait_rs1_ready;
            logic [`REG_DATA_WIDTH-1:0] wait_hot_i_imm;
            assign wait_hot_i_imm =
                {{(`REG_DATA_WIDTH-12){wait_inst[31]}}, wait_inst[31:20]};
            logic [`BUS_ADDR_WIDTH-1:0] wait_hot_base;
            assign wait_hot_base =
                wait_rs1_rdata[`BUS_ADDR_WIDTH-1:0];
            logic [`DTCM_ADDR_WIDTH-1:0] wait_hot_base_offset;
            assign wait_hot_base_offset =
                wait_hot_base[`DTCM_ADDR_WIDTH-1:0];
            logic [`DTCM_ADDR_WIDTH-1:0] wait_hot_offset;
            assign wait_hot_offset =
                wait_hot_base_offset +
                wait_hot_i_imm[`DTCM_ADDR_WIDTH-1:0];
            logic wait_hot_offset_wrap;
            assign wait_hot_offset_wrap =
                wait_hot_i_imm[`REG_DATA_WIDTH-1] ?
                    (wait_hot_offset > wait_hot_base_offset) :
                    (wait_hot_offset < wait_hot_base_offset);
            logic wait_hot_cacheable;
            assign wait_hot_cacheable =
                wait_hot_base_ready && !wait_hot_offset_wrap &&
                (wait_hot_base[`BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                 HOT_CACHE_DTCM_TAG);
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] wait_hot_beat;
            assign wait_hot_beat =
                wait_hot_offset[`DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
            logic [HOT_CACHE_IDX_WIDTH-1:0] wait_hot_idx;
            logic [HOT_CACHE_TAG_WIDTH-1:0] wait_hot_tag;

            if (HOT_CACHE_INDEX_BITS == 0) begin : gen_wait_hot_single_entry_index
                assign wait_hot_idx = {HOT_CACHE_IDX_WIDTH{1'b0}};
                assign wait_hot_tag = wait_hot_beat;
            end else begin : gen_wait_hot_multi_entry_index
                assign wait_hot_idx = wait_hot_beat[HOT_CACHE_INDEX_BITS-1:0];
                assign wait_hot_tag =
                    wait_hot_beat[HOT_CACHE_OFFSET_BEAT_WIDTH-1:HOT_CACHE_INDEX_BITS];
            end

            logic wait_hot_match0;
            logic wait_hot_match1;
            hot_cache_pending_match #(
                .TAG_WIDTH(HOT_CACHE_TAG_WIDTH),
                .IDX_WIDTH(HOT_CACHE_IDX_WIDTH),
                .WAYS(HOT_CACHE_WAYS)
            ) u_wait_hot_pending_match (
                .lookup_cacheable_i(wait_hot_cacheable),
                .lookup_idx_i(wait_hot_idx),
                .lookup_tag_i(wait_hot_tag),
                .stored_valid0_i(hot_valid0[wait_hot_idx]),
                .stored_tag0_i(hot_tag0[wait_hot_idx]),
                .stored_valid1_i(hot_valid1[wait_hot_idx]),
                .stored_tag1_i(hot_tag1[wait_hot_idx]),
                .pending_valid_i(hot_meta_event_valid_q),
                .pending_clear_i(hot_meta_event_clear_q),
                .pending_full_i(hot_meta_event_full_q),
                .pending_idx_i(hot_meta_event_idx_q),
                .pending_tag_i(hot_meta_event_tag_q),
                .pending_way_i(hot_meta_event_way_q),
                .match0_o(wait_hot_match0),
                .match1_o(wait_hot_match1)
            );
            logic wait_hot_match;
            assign wait_hot_match = wait_hot_match0 || wait_hot_match1;
            logic wait_hot_way;
            assign wait_hot_way = wait_hot_match1 && !wait_hot_match0;
            logic wait_hot_misaligned;
            assign wait_hot_misaligned =
                (wait_dec_info_bus[`DECINFO_MEM_LW] &&
                 (wait_hot_offset[1:0] != 2'b00)) ||
                ((wait_dec_info_bus[`DECINFO_MEM_LH] ||
                  wait_dec_info_bus[`DECINFO_MEM_LHU]) &&
                 wait_hot_offset[0]) ||
                (ENABLE_RV64 && wait_dec_info_bus[`DECINFO_MEM_LWU] &&
                 (wait_hot_offset[1:0] != 2'b00)) ||
                (ENABLE_RV64 && wait_dec_info_bus[`DECINFO_MEM_LD] &&
                 (wait_hot_offset[2:0] != 3'b000));
            logic wait_hot_load_candidate;
            assign wait_hot_load_candidate =
                wait_is_load &&
                !wait_hot_misaligned &&
                !(ENABLE_A && wait_dec_info_bus[`DECINFO_MEM_AMO]);
            // P4/P5 等待槽读指令在 rs1 未就绪时仅由 AGU 转发唤醒，直接以 !wait_rs1_ready 选择热缓存候选
            logic wait_hot_fwd_selected;
            assign wait_hot_fwd_selected = (PIPELINE_STAGES != 3) && !wait_rs1_ready;
            logic wait_hot_load_candidate_selected;
            assign wait_hot_load_candidate_selected =
                wait_hot_fwd_selected ?
                    wait_fwd_hot_load_candidate[wait_rs1_dep_id] :
                    wait_hot_load_candidate;
            logic wait_hot_hit_candidate;
            assign wait_hot_hit_candidate =
                wait_hot_fwd_selected ?
                    wait_fwd_hot_hit_candidate[wait_rs1_dep_id] :
                    (wait_hot_load_candidate && wait_hot_match);
            logic wait_hot_way_candidate;
            assign wait_hot_way_candidate =
                wait_hot_fwd_selected ?
                    wait_fwd_hot_way_candidate[wait_rs1_dep_id] :
                    wait_hot_way;
            logic current_rf_hot_load_hit_candidate;
            assign current_rf_hot_load_hit_candidate =
                current_hot_load_candidate &&
                current_hot_match;
            logic current_gpr_hot_load_candidate;
            assign current_gpr_hot_load_candidate =
                current_gpr_write_through ?
                    commit_hot_load_candidate :
                    (current_gpr_raw_selected && current_hot_load_candidate);
            logic current_gpr_hot_load_hit_candidate;
            assign current_gpr_hot_load_hit_candidate =
                current_gpr_write_through ?
                    commit_hot_load_hit_candidate :
                    (current_gpr_raw_selected &&
                     current_rf_hot_load_hit_candidate);
            logic current_gpr_hot_way_candidate;
            assign current_gpr_hot_way_candidate =
                current_gpr_write_through ?
                    commit_hot_way : current_hot_way;
            logic [HOT_META_LANES-1:0] current_gpr_hot_idx_match;
            for (genvar meta_lane = 0;
                 meta_lane < HOT_META_LANES;
                 meta_lane++) begin : gen_current_gpr_meta_collision_match
                assign current_gpr_hot_idx_match[meta_lane] =
                    current_gpr_write_through ?
                        commit_hot_idx_match[meta_lane] :
                        (current_hot_load_candidate &&
                         (meta_collision_idx[meta_lane] == current_hot_idx));
            end
            logic current_hot_load_candidate_selected;
            assign current_hot_load_candidate_selected =
                current_rs1_agu_forward_candidate ?
                    current_fwd_hot_load_candidate[hdu_rs1_dep_id] :
                    current_gpr_hot_load_candidate;
            logic current_hot_load_hit_candidate;
            assign current_hot_load_hit_candidate =
                current_rs1_agu_forward_candidate ?
                    current_fwd_hot_hit_candidate[hdu_rs1_dep_id] :
                    current_gpr_hot_load_hit_candidate;
            logic current_hot_way_candidate;
            assign current_hot_way_candidate =
                current_rs1_agu_forward_candidate ?
                    current_fwd_hot_way_candidate[hdu_rs1_dep_id] :
                    current_gpr_hot_way_candidate;
            logic [HOT_META_LANES-1:0]
                current_hot_idx_match_selected;
            for (genvar meta_lane = 0;
                 meta_lane < HOT_META_LANES;
                 meta_lane++) begin : gen_current_meta_collision_select
                assign current_hot_idx_match_selected[meta_lane] =
                    current_rs1_agu_forward_candidate ?
                        current_fwd_hot_idx_match[meta_lane]
                            [hdu_rs1_dep_id] :
                        current_gpr_hot_idx_match[meta_lane];
            end
            logic [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] pipe_hot_beat;
            assign pipe_hot_beat =
                mem_addr_o[`DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
            logic [HOT_CACHE_IDX_WIDTH-1:0] pipe_hot_idx;
            if (HOT_CACHE_INDEX_BITS == 0) begin : gen_token_pipe_hot_single_entry_index
                assign pipe_hot_idx = {HOT_CACHE_IDX_WIDTH{1'b0}};
            end else begin : gen_token_pipe_hot_multi_entry_index
                assign pipe_hot_idx = pipe_hot_beat[HOT_CACHE_INDEX_BITS-1:0];
            end

            // issue_lsu_hot_hit 表示读请求可使用热缓存，不是单纯的标签匹配结果
            // LSU 的替换、填充和清除控制不会使用该命中位或路号
            // 发射结果在并行查询结束后才选择，接收和完成信号不参与地址加法或标签 RAM 读取
            // dispatch_pipe 仅在最终的单比特命中结果上加入发射有效条件
            assign issue_lsu_hot_hit =
                issue_from_wait ? wait_hot_hit_candidate :
                                  current_hot_load_hit_candidate;
            assign issue_lsu_hot_way =
                issue_from_wait ?
                    (wait_hot_hit_candidate && wait_hot_way_candidate) :
                    (current_hot_load_hit_candidate &&
                     current_hot_way_candidate);

            // 原始 GPR 查询从异步寄存器堆读取开始，是当前发射来源的独立路径
            // 为该路径提供独立的发射寄存有效位，避免先经过等待、AGU 转发和 WBU 来源选择器
            // 两路保持互斥，并在触发器后重新合并
            logic current_raw_hot_selected;
            assign current_raw_hot_selected =
                !issue_from_wait &&
                !current_rs1_agu_forward_candidate &&
                current_gpr_raw_selected;
            assign issue_lsu_hot_raw_hit =
                current_raw_hot_selected &&
                current_hot_load_candidate && current_hot_match;
            assign issue_lsu_hot_raw_way =
                issue_lsu_hot_raw_hit && current_hot_way;

            logic current_nonraw_gpr_hot_hit;
            assign current_nonraw_gpr_hot_hit =
                current_gpr_write_through &&
                commit_hot_load_hit_candidate;
            logic current_nonraw_gpr_hot_way;
            assign current_nonraw_gpr_hot_way =
                current_nonraw_gpr_hot_hit && commit_hot_way;
            logic current_nonraw_hot_hit;
            assign current_nonraw_hot_hit =
                current_rs1_agu_forward_candidate ?
                    current_fwd_hot_hit_candidate[hdu_rs1_dep_id] :
                    current_nonraw_gpr_hot_hit;
            logic current_nonraw_hot_way;
            assign current_nonraw_hot_way =
                current_rs1_agu_forward_candidate ?
                    (current_fwd_hot_hit_candidate[hdu_rs1_dep_id] &&
                     current_fwd_hot_way_candidate[hdu_rs1_dep_id]) :
                    current_nonraw_gpr_hot_way;
            assign issue_lsu_hot_nonraw_hit =
                issue_from_wait ? wait_hot_hit_candidate :
                                  current_nonraw_hot_hit;
            assign issue_lsu_hot_nonraw_way =
                issue_from_wait ?
                    (wait_hot_hit_candidate && wait_hot_way_candidate) :
                    current_nonraw_hot_way;
            assign issue_lsu_hot_cache_epoch =
                {LSU_HOT_CACHE_EPOCH_WIDTH{1'b0}};

            // 热缓存地址、标签和失效状态在发射级寄存器中保存，标签查询仍叠加 hot_meta_event_*_q，因此结果可以看到更新事件后的内容
            // 已经进入或正在级内保持的热读命中状态，必须在采样 LSU 原始变化的时钟沿取消
            // 分别比较每个 LSU 写回通道与该时钟沿后级内保存的地址，只寄存冲突结果的或值
            // 因此写回编号、地址选择和 hot_meta_event_idx_q 不经过热缓存命中唤醒逻辑
            // 这些信号也不经过 HDU stall 后的等待槽清除控制或宽发射控制
            logic pipe_payload_update;
            assign pipe_payload_update =
                !dispatch_pipe_stall_flag[`CU_STALL_DISPATCH];
            logic [HOT_META_LANES-1:0]
                wait_hot_idx_match_selected;
            logic [HOT_META_LANES-1:0] incoming_hot_idx_match;
            logic [HOT_META_LANES-1:0] pipe_hot_idx_match;
            for (genvar meta_lane = 0;
                 meta_lane < HOT_META_LANES;
                 meta_lane++) begin : gen_pipe_meta_collision_select
                assign wait_hot_idx_match_selected[meta_lane] =
                    wait_hot_fwd_selected ?
                        wait_fwd_hot_idx_match[meta_lane]
                            [wait_rs1_dep_id] :
                        (wait_hot_load_candidate &&
                         (meta_collision_idx[meta_lane] == wait_hot_idx));
                assign incoming_hot_idx_match[meta_lane] =
                    issue_from_wait ?
                        wait_hot_idx_match_selected[meta_lane] :
                        current_hot_idx_match_selected[meta_lane];
                assign pipe_hot_idx_match[meta_lane] =
                    pipe_payload_update ?
                        incoming_hot_idx_match[meta_lane] :
                        (meta_collision_idx[meta_lane] == pipe_hot_idx);
            end
            logic raw_hot_meta_full_clear;
            assign raw_hot_meta_full_clear = meta_hot_event_full_clear;
            logic pipe_hot_meta_conflict_q;

            // 热缓存地址冲突标志在时钟沿取样，供下一拍屏蔽可能过期的命中结果
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    pipe_hot_meta_conflict_q <= 1'b0;
                end else begin
                    pipe_hot_meta_conflict_q <=
                        raw_hot_meta_full_clear ||
                        (|(meta_collision_valid & pipe_hot_idx_match));
                end
            end

            assign pipe_lsu_hot_cache_meta_conflict =
                pipe_hot_meta_conflict_q;
            // dispatch_pipe 负责本地有效位、MEM 请求和冲突条件
            // 本层只转送已稳定的热缓存命中结果
            logic pipe_lsu_hot_cache_load_hit;
            assign pipe_lsu_hot_cache_load_hit =
                pipe_lsu_hot_cache_hit;
            assign lsu_hot_cache_way_o =
                pipe_lsu_hot_cache_load_hit && pipe_lsu_hot_cache_way;
            assign lsu_hot_cache_hit_o = pipe_lsu_hot_cache_load_hit;


            // 标签有效位阵列只随填充和全表失效变化，读取不会改变有效位或标签内容
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    hot_valid0 <= {HOT_CACHE_SETS{1'b0}};
                    hot_valid1 <= {HOT_CACHE_SETS{1'b0}};
                end else begin
                    if (hot_meta_event_full_q) begin
                        hot_valid0 <= {HOT_CACHE_SETS{1'b0}};
                        hot_valid1 <= {HOT_CACHE_SETS{1'b0}};
                    end else if (hot_meta_event_valid_q &&
                                 hot_meta_event_clear_q) begin
                        hot_valid0[hot_meta_event_idx_q] <= 1'b0;
                        hot_valid1[hot_meta_event_idx_q] <= 1'b0;
                    end else if (hot_meta_event_valid_q) begin
                        if ((HOT_CACHE_WAYS == 2) &&
                            hot_meta_event_way_q) begin
                            hot_valid1[hot_meta_event_idx_q] <= 1'b1;
                        end else begin
                            hot_valid0[hot_meta_event_idx_q] <= 1'b1;
                        end
                    end
                end
            end

            always_ff @(posedge clk) begin
                if (hot_meta_event_valid_q &&
                    !hot_meta_event_clear_q) begin
                    if (hot_meta_event_way_q) begin
                        hot_tag1[hot_meta_event_idx_q] <=
                            hot_meta_event_tag_q;
                    end else begin
                        hot_tag0[hot_meta_event_idx_q] <=
                            hot_meta_event_tag_q;
                    end
                end
            end

        end else begin : gen_no_dispatch_lsu_hot_cache
            assign dtcm_early_re_o    = 1'b0;
            assign dtcm_early_raddr_o = {`DTCM_ADDR_WIDTH{1'b0}};
            assign issue_lsu_hot_hit = 1'b0;
            assign issue_lsu_hot_way = 1'b0;
            assign issue_lsu_hot_nonraw_hit = 1'b0;
            assign issue_lsu_hot_nonraw_way = 1'b0;
            assign issue_lsu_hot_raw_hit = 1'b0;
            assign issue_lsu_hot_raw_way = 1'b0;
            assign issue_lsu_hot_cache_epoch =
                {LSU_HOT_CACHE_EPOCH_WIDTH{1'b0}};
            assign pipe_lsu_hot_cache_meta_conflict = 1'b0;
            assign lsu_hot_cache_hit_o = 1'b0;
            assign lsu_hot_cache_way_o = 1'b0;
        end
    endgenerate

    assign hazard_stall_o = queue_stall;

    // 发射级根据 BRU 的最终结果发出跳转地址修正，并取消输入侧已保存的接收状态
    // 该状态直接由单比特事件寄存器清除，不必先经过第二层有效位控制
    // 直连三级结果来源在就绪握手成功前需要保持请求有效，带寄存配置只接收已经确认的状态
    // 四级配置也保留发射和 EX 之间的寄存位置
    logic issue_inst_valid;
    assign issue_inst_valid =
        (PIPELINE_STAGES == 3) ? stage3_request_valid : issue_hdu_accept;
    logic [`DECINFO_WIDTH-1:0] issue_dec_info_bus;
    assign issue_dec_info_bus =
        issue_from_wait ? wait_dec_info_bus : dec_info_bus_i;
    logic [`REG_DATA_WIDTH-1:0] issue_dec_imm;
    assign issue_dec_imm =
        issue_from_wait ? wait_dec_imm :
        dec_imm_i;
    logic [`INST_ADDR_WIDTH-1:0] issue_dec_pc;
    assign issue_dec_pc =
        issue_from_wait ? wait_dec_pc :
        dec_pc_i;
    // 仅增强分支预测配置预计算分支目标地址；默认配置由 dispatch_logic 内部加法器计算
    logic [`INST_ADDR_WIDTH-1:0] issue_bjp_addr_precomputed;
    generate
        if ((PIPELINE_STAGES == 5) || ENABLE_BPU_ENHANCED) begin : gen_precomp_bjp_addr
            logic [`INST_ADDR_WIDTH-1:0] wait_bjp_addr_r;
            logic [`INST_ADDR_WIDTH-1:0] current_bjp_addr_precomputed;

            // P5 分支目标预计算采用 4-bit 进位选择 + Kogge-Stone 并行前缀加法器，压缩 6-LUT 级数
            localparam int BJP_BLK_W    = 4;
            localparam int BJP_NUM_BLK  = `INST_ADDR_WIDTH / BJP_BLK_W;
            localparam int BJP_TREE_LVL = $clog2(BJP_NUM_BLK);

            logic [BJP_BLK_W-1:0] bjp_csa_sum0 [0:BJP_NUM_BLK-1];
            logic [BJP_BLK_W-1:0] bjp_csa_sum1 [0:BJP_NUM_BLK-1];
            logic                 bjp_csa_g    [0:BJP_TREE_LVL][0:BJP_NUM_BLK-1];
            logic                 bjp_csa_p    [0:BJP_TREE_LVL][0:BJP_NUM_BLK-1];

            for (genvar blk = 0; blk < BJP_NUM_BLK; blk = blk + 1) begin : g_bjp_csa_blk
                logic [BJP_BLK_W-1:0] blk_a;
                logic [BJP_BLK_W-1:0] blk_b;
                logic [BJP_BLK_W:0]   blk_res0;
                logic [BJP_BLK_W:0]   blk_res1;

                assign blk_a             = dec_pc_i[blk*BJP_BLK_W +: BJP_BLK_W];
                assign blk_b             = dec_imm_i[blk*BJP_BLK_W +: BJP_BLK_W];
                assign blk_res0          = {1'b0, blk_a} + {1'b0, blk_b};
                assign blk_res1          = {1'b0, blk_a} + {1'b0, blk_b} + {{BJP_BLK_W{1'b0}}, 1'b1};
                assign bjp_csa_sum0[blk] = blk_res0[BJP_BLK_W-1:0];
                assign bjp_csa_sum1[blk] = blk_res1[BJP_BLK_W-1:0];
                assign bjp_csa_g[0][blk] = blk_res0[BJP_BLK_W];
                assign bjp_csa_p[0][blk] = blk_res1[BJP_BLK_W];
            end

            for (genvar lvl = 0; lvl < BJP_TREE_LVL; lvl = lvl + 1) begin : g_bjp_csa_lvl
                localparam int STRIDE = 1 << lvl;
                for (genvar blk = 0; blk < BJP_NUM_BLK; blk = blk + 1) begin : g_bjp_csa_node
                    if (blk >= STRIDE) begin : g_combine
                        assign bjp_csa_g[lvl+1][blk] = bjp_csa_g[lvl][blk] | (bjp_csa_p[lvl][blk] & bjp_csa_g[lvl][blk-STRIDE]);
                        assign bjp_csa_p[lvl+1][blk] = bjp_csa_p[lvl][blk] & bjp_csa_p[lvl][blk-STRIDE];
                    end else begin : g_pass
                        assign bjp_csa_g[lvl+1][blk] = bjp_csa_g[lvl][blk];
                        assign bjp_csa_p[lvl+1][blk] = bjp_csa_p[lvl][blk];
                    end
                end
            end

            assign current_bjp_addr_precomputed[BJP_BLK_W-1:0] = bjp_csa_sum0[0];
            for (genvar blk = 1; blk < BJP_NUM_BLK; blk = blk + 1) begin : g_bjp_csa_mux
                assign current_bjp_addr_precomputed[blk*BJP_BLK_W +: BJP_BLK_W] =
                    bjp_csa_g[BJP_TREE_LVL][blk-1] ? bjp_csa_sum1[blk] : bjp_csa_sum0[blk];
            end
            assign wait_bjp_addr_q              = wait_bjp_addr_r;
            assign issue_bjp_addr_precomputed   = issue_from_wait ? wait_bjp_addr_r :
                                                                    current_bjp_addr_precomputed;

            always_ff @(posedge clk) begin
                if (wait_payload_local_update) begin
                    wait_bjp_addr_r <= current_bjp_addr_precomputed;
                end
            end
        end else begin : gen_no_precomp_bjp_addr
            assign wait_bjp_addr_q            = {`INST_ADDR_WIDTH{1'b0}};
            assign issue_bjp_addr_precomputed = {`INST_ADDR_WIDTH{1'b0}};
        end
    endgenerate
    // CSR 读预译码函数：按高 8 位地址组与低 4 位偏移两级并行译码
    function automatic logic [`CSR_READ_SEL_WIDTH-1:0] encode_csr_read_sel(
        input logic [`CSR_ADDR_WIDTH-1:0] csr_addr
    );
        logic [7:0]                     hi;
        logic [3:0]                     lo;
        logic [`CSR_READ_SEL_WIDTH-1:0] sel_30;
        logic [`CSR_READ_SEL_WIDTH-1:0] sel_34;
        logic [`CSR_READ_SEL_WIDTH-1:0] sel_f1;
        logic [`CSR_READ_SEL_WIDTH-1:0] sel_b0;
        logic [`CSR_READ_SEL_WIDTH-1:0] sel_b8;
        logic [`CSR_READ_SEL_WIDTH-1:0] sel_c0;
        logic [`CSR_READ_SEL_WIDTH-1:0] sel_c8;
        logic [`CSR_READ_SEL_WIDTH-1:0] sel_32;
        begin
            hi = csr_addr[11:4];
            lo = csr_addr[3:0];

            case (lo)
                4'h0:    sel_30 = `CSR_READ_MSTATUS;
                4'h1:    sel_30 = `CSR_READ_MISA;
                4'h2:    sel_30 = `CSR_READ_MEDELEG;
                4'h3:    sel_30 = `CSR_READ_MIDELEG;
                4'h4:    sel_30 = `CSR_READ_MIE;
                4'h5:    sel_30 = `CSR_READ_MTVEC;
                4'h6:    sel_30 = `CSR_READ_MCOUNTEREN;
                default: sel_30 = `CSR_READ_NONE;
            endcase

            case (lo)
                4'h0:    sel_34 = `CSR_READ_MSCRATCH;
                4'h1:    sel_34 = `CSR_READ_MEPC;
                4'h2:    sel_34 = `CSR_READ_MCAUSE;
                4'h3:    sel_34 = `CSR_READ_MTVAL;
                4'h4:    sel_34 = `CSR_READ_MIP;
                default: sel_34 = `CSR_READ_NONE;
            endcase

            case (lo)
                4'h1:    sel_f1 = `CSR_READ_MVENDORID;
                4'h2:    sel_f1 = `CSR_READ_MARCHID;
                4'h3:    sel_f1 = `CSR_READ_MIMPID;
                4'h4:    sel_f1 = `CSR_READ_MHARTID;
                default: sel_f1 = `CSR_READ_NONE;
            endcase

            sel_b0 = (lo == 4'h0) ? `CSR_READ_MCYCLE :
                     (lo == 4'h2) ? `CSR_READ_MINSTRET : `CSR_READ_NONE;
            sel_b8 = (lo == 4'h0) ? `CSR_READ_MCYCLEH :
                     (lo == 4'h2) ? `CSR_READ_MINSTRETH : `CSR_READ_NONE;
            sel_c0 = (lo == 4'h0) ? `CSR_READ_CYCLE :
                     (lo == 4'h1) ? `CSR_READ_TIME : `CSR_READ_NONE;
            sel_c8 = (lo == 4'h0) ? `CSR_READ_CYCLEH :
                     (lo == 4'h1) ? `CSR_READ_TIMEH : `CSR_READ_NONE;
            sel_32 = (lo == 4'h0) ? `CSR_READ_MCOUNTINHIBIT : `CSR_READ_NONE;

            encode_csr_read_sel =
                ({`CSR_READ_SEL_WIDTH{hi == 8'h30}} & sel_30) |
                ({`CSR_READ_SEL_WIDTH{hi == 8'h32}} & sel_32) |
                ({`CSR_READ_SEL_WIDTH{hi == 8'h34}} & sel_34) |
                ({`CSR_READ_SEL_WIDTH{hi == 8'hB0}} & sel_b0) |
                ({`CSR_READ_SEL_WIDTH{hi == 8'hB8}} & sel_b8) |
                ({`CSR_READ_SEL_WIDTH{hi == 8'hC0}} & sel_c0) |
                ({`CSR_READ_SEL_WIDTH{hi == 8'hC8}} & sel_c8) |
                ({`CSR_READ_SEL_WIDTH{hi == 8'hF1}} & sel_f1);
        end
    endfunction

    // 将 CSR 读预译码前移至 issue_from_wait 之前，等待槽仅额外寄存 5-bit 预译码结果，
    // 消除 issue_from_wait -> issue_inst -> 6 级预译码 -> csr_read_sel_q 的串行关键路径
    logic [`CSR_READ_SEL_WIDTH-1:0] issue_csr_read_sel;
    generate
        if (`ENABLE_CSR_READ_PREDECODE) begin : gen_csr_read_predecode
            logic [`CSR_READ_SEL_WIDTH-1:0] current_csr_read_sel;
            logic [`CSR_READ_SEL_WIDTH-1:0] wait_csr_read_sel_q;

            assign current_csr_read_sel = encode_csr_read_sel(inst_i[31:20]);

            always_ff @(posedge clk) begin
                if (wait_payload_local_update) begin
                    wait_csr_read_sel_q <= current_csr_read_sel;
                end
            end

            assign issue_csr_read_sel =
                issue_from_wait ? wait_csr_read_sel_q : current_csr_read_sel;
        end else begin : gen_no_csr_read_predecode
            assign issue_csr_read_sel = `CSR_READ_NONE;
        end
    endgenerate

    logic [`INST_DATA_WIDTH-1:0] issue_inst;
    assign issue_inst =
        issue_from_wait ? wait_inst :
        inst_i;
    logic issue_inst_len_2;

    // 启用 C 扩展时，等待槽保存指令长度
    // 固定宽度配置直接使用 32 位指令长度
    generate
        if (ENABLE_C) begin : gen_c_issue_len
            logic wait_inst_len_2;

            assign issue_inst_len_2 = issue_from_wait ? wait_inst_len_2 : inst_len_2_i;

            always_ff @(posedge clk) begin
                if (wait_payload_local_update) begin
                    wait_inst_len_2 <= inst_len_2_i;
                end
            end
        end else begin : gen_no_c_issue_len
            assign issue_inst_len_2 = 1'b0;
        end
    endgenerate
    logic [`DECINFO_WIDTH-1:0] issue_data_dec_info_bus;
    assign issue_data_dec_info_bus = issue_dec_info_bus;
    logic issue_group_alu;
    assign issue_group_alu = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_GRP_ALU] : current_group_alu;
    logic issue_group_bjp;
    assign issue_group_bjp = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_GRP_BJP] : current_group_bjp;
    logic issue_group_muldiv;
    assign issue_group_muldiv = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_GRP_MULDIV] : current_group_muldiv;
    logic issue_group_csr;
    assign issue_group_csr = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_GRP_CSR] : current_group_csr;
    logic issue_group_mem;
    assign issue_group_mem = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_GRP_MEM] : current_group_mem;
    logic issue_group_sys;
    assign issue_group_sys = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_GRP_SYS] : current_group_sys;
    logic issue_is_mem_fast;
    assign issue_is_mem_fast = issue_group_mem;
    logic issue_data_exu_local_op_pre;
    assign issue_data_exu_local_op_pre =
        issue_group_alu || issue_group_bjp;

    // alu_result_sel[0] 是 P5 发射寄存器中的两个关键控制点
    // 原实现先选择当前项或等待项的完整译码，再从 39 位 ALU 控制字编码五位结果选择
    // 这里仅对最低位保留两份独立译码，最后根据 issue_from_wait 选择
    // 这样可以切断等待唤醒控制到完整编码器的串行逻辑路径，X/Z 选择值仍回退到原始已选择控制字的表达式
    logic logic_alu_result_sel_lsb;
    assign logic_alu_result_sel_lsb =
        logic_alu_op_info[`ALU_OP_ADD] |
        logic_alu_op_info[`ALU_OP_SUB] |
        logic_alu_op_info[`ALU_OP_AUIPC] |
        logic_alu_op_info[`ALU_OP_JUMP] |
        logic_alu_op_info[`ALU_OP_SH1ADD] |
        logic_alu_op_info[`ALU_OP_SH2ADD] |
        logic_alu_op_info[`ALU_OP_SH3ADD] |
        logic_alu_op_info[`ALU_OP_SLT] |
        logic_alu_op_info[`ALU_OP_XOR] |
        logic_alu_op_info[`ALU_OP_SRA] |
        logic_alu_op_info[`ALU_OP_AND] |
        logic_alu_op_info[`ALU_OP_ANDN] |
        logic_alu_op_info[`ALU_OP_MAX] |
        logic_alu_op_info[`ALU_OP_MAXU] |
        logic_alu_op_info[`ALU_OP_ZEXT_H] |
        logic_alu_op_info[`ALU_OP_BEXT] |
        logic_alu_op_info[`ALU_OP_BINV] |
        logic_alu_op_info[`ALU_OP_XNOR] |
        logic_alu_op_info[`ALU_OP_CTZ] |
        logic_alu_op_info[`ALU_OP_SEXT_B] |
        logic_alu_op_info[`ALU_OP_REV8] |
        logic_alu_op_info[`ALU_OP_ROR];
    logic issue_alu_result_sel_lsb;

    generate
        if (PIPELINE_STAGES == 5) begin : gen_p5_parallel_alu_result_sel_lsb
            logic current_alu_add;
            assign current_alu_add =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_ADD];
            logic current_alu_sub;
            assign current_alu_sub =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_SUB];
            logic current_alu_auipc;
            assign current_alu_auipc =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_AUIPC];
            logic current_alu_sh1add;
            assign current_alu_sh1add =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_SH1ADD];
            logic current_alu_sh2add;
            assign current_alu_sh2add =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_SH2ADD];
            logic current_alu_sh3add;
            assign current_alu_sh3add =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_SH3ADD];
            logic current_alu_slt;
            assign current_alu_slt =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_SLT];
            logic current_alu_xor;
            assign current_alu_xor =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_XOR];
            logic current_alu_sra;
            assign current_alu_sra =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_SRA];
            logic current_alu_and;
            assign current_alu_and =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_AND];
            logic current_alu_andn;
            assign current_alu_andn =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_ANDN];
            logic current_alu_max;
            assign current_alu_max =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_MAX];
            logic current_alu_maxu;
            assign current_alu_maxu =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_MAXU];
            logic current_alu_zext_h;
            assign current_alu_zext_h =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_ZEXT_H];
            logic current_alu_bext;
            assign current_alu_bext =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_BEXT];
            logic current_alu_binv;
            assign current_alu_binv =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_BINV];
            logic p5_cur_bjp_jump;
            logic p5_cur_bjp_beq;
            logic p5_cur_bjp_bne;
            logic p5_cur_bjp_blt;
            logic p5_cur_bjp_bge;
            logic p5_cur_bjp_cond;
            logic current_bjp_eq_compare;
            logic current_bjp_signed_compare;

            assign p5_cur_bjp_jump = current_group_bjp & dec_info_bus_i[`DECINFO_BJP_JUMP];
            assign p5_cur_bjp_beq  = current_group_bjp & dec_info_bus_i[`DECINFO_BJP_BEQ];
            assign p5_cur_bjp_bne  = current_group_bjp & dec_info_bus_i[`DECINFO_BJP_BNE];
            assign p5_cur_bjp_blt  = current_group_bjp & dec_info_bus_i[`DECINFO_BJP_BLT];
            assign p5_cur_bjp_bge  = current_group_bjp & dec_info_bus_i[`DECINFO_BJP_BGE];
            assign p5_cur_bjp_cond = current_group_bjp && !p5_cur_bjp_jump;
            assign current_bjp_eq_compare     = p5_cur_bjp_cond && (p5_cur_bjp_beq | p5_cur_bjp_bne);
            assign current_bjp_signed_compare = p5_cur_bjp_cond && (p5_cur_bjp_blt | p5_cur_bjp_bge);

            logic wait_group_alu;
            assign wait_group_alu = wait_class_ctrl_q[WAIT_CTRL_GRP_ALU];
            logic wait_group_bjp;
            assign wait_group_bjp = wait_class_ctrl_q[WAIT_CTRL_GRP_BJP];
            logic wait_alu_add;
            assign wait_alu_add =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_ADD];
            logic wait_alu_sub;
            assign wait_alu_sub =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SUB];
            logic wait_alu_auipc;
            assign wait_alu_auipc =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_AUIPC];
            logic wait_alu_sh1add;
            assign wait_alu_sh1add =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SH1ADD];
            logic wait_alu_sh2add;
            assign wait_alu_sh2add =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SH2ADD];
            logic wait_alu_sh3add;
            assign wait_alu_sh3add =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SH3ADD];
            logic wait_alu_slt;
            assign wait_alu_slt =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SLT];
            logic wait_alu_xor;
            assign wait_alu_xor =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_XOR];
            logic wait_alu_sra;
            assign wait_alu_sra =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SRA];
            logic wait_alu_and;
            assign wait_alu_and =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_AND];
            logic wait_alu_andn;
            assign wait_alu_andn =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_ANDN];
            logic wait_alu_max;
            assign wait_alu_max =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_MAX];
            logic wait_alu_maxu;
            assign wait_alu_maxu =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_MAXU];
            logic wait_alu_zext_h;
            assign wait_alu_zext_h =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_ZEXT_H];
            logic wait_alu_bext;
            assign wait_alu_bext =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_BEXT];
            logic wait_alu_binv;
            assign wait_alu_binv =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_BINV];
            logic wait_bjp_jump;
            assign wait_bjp_jump =
                wait_group_bjp & wait_dec_info_bus[`DECINFO_BJP_JUMP];
            logic wait_bjp_beq;
            assign wait_bjp_beq =
                wait_group_bjp & wait_dec_info_bus[`DECINFO_BJP_BEQ];
            logic wait_bjp_bne;
            assign wait_bjp_bne =
                wait_group_bjp & wait_dec_info_bus[`DECINFO_BJP_BNE];
            logic wait_bjp_blt;
            assign wait_bjp_blt =
                wait_group_bjp & wait_dec_info_bus[`DECINFO_BJP_BLT];
            logic wait_bjp_bge;
            assign wait_bjp_bge =
                wait_group_bjp & wait_dec_info_bus[`DECINFO_BJP_BGE];
            logic wait_bjp_cond;
            assign wait_bjp_cond = wait_group_bjp && !wait_bjp_jump;
            logic wait_bjp_eq_compare;
            assign wait_bjp_eq_compare = wait_bjp_cond &&
                (wait_bjp_beq | wait_bjp_bne);
            logic wait_bjp_signed_compare;
            assign wait_bjp_signed_compare = wait_bjp_cond &&
                (wait_bjp_blt | wait_bjp_bge);

            logic current_bjp_eq_compare_alu;
            logic current_bjp_signed_compare_alu;
            logic wait_bjp_eq_compare_alu;
            logic wait_bjp_signed_compare_alu;
            if (ENABLE_RV64) begin : gen_rv64_branch_result_lsb
                assign current_bjp_eq_compare_alu = 1'b0;
                assign current_bjp_signed_compare_alu = 1'b0;
                assign wait_bjp_eq_compare_alu = 1'b0;
                assign wait_bjp_signed_compare_alu = 1'b0;
            end else begin : gen_rv32_branch_result_lsb
                assign current_bjp_eq_compare_alu = current_bjp_eq_compare;
                assign current_bjp_signed_compare_alu = current_bjp_signed_compare;
                assign wait_bjp_eq_compare_alu = wait_bjp_eq_compare;
                assign wait_bjp_signed_compare_alu = wait_bjp_signed_compare;
            end

            logic current_zbb_result_sel_lsb;
            logic wait_zbb_result_sel_lsb;
            if (ENABLE_ZBB) begin : gen_zbb_result_lsb
                assign current_zbb_result_sel_lsb =
                    (current_group_alu & dec_info_bus_i[`DECINFO_ALU_XNOR]) |
                    (current_group_alu & dec_info_bus_i[`DECINFO_ALU_CTZ]) |
                    (current_group_alu & dec_info_bus_i[`DECINFO_ALU_SEXT_B]) |
                    (current_group_alu & dec_info_bus_i[`DECINFO_ALU_REV8]) |
                    (current_group_alu & dec_info_bus_i[`DECINFO_ALU_ROR]);
                assign wait_zbb_result_sel_lsb =
                    (wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_XNOR]) |
                    (wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_CTZ]) |
                    (wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SEXT_B]) |
                    (wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_REV8]) |
                    (wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_ROR]);
            end else begin : gen_no_zbb_result_lsb
                assign current_zbb_result_sel_lsb = 1'b0;
                assign wait_zbb_result_sel_lsb = 1'b0;
            end

            logic current_alu_result_sel_lsb;
            assign current_alu_result_sel_lsb =
                current_alu_add | current_alu_sub | current_alu_auipc |
                p5_cur_bjp_jump |
                current_alu_sh1add | current_alu_sh2add | current_alu_sh3add |
                current_alu_slt | current_bjp_signed_compare_alu |
                current_alu_xor | current_alu_sra | current_alu_and |
                current_alu_andn | current_alu_max | current_alu_maxu |
                current_alu_zext_h | current_alu_bext | current_alu_binv |
                current_bjp_eq_compare_alu | current_zbb_result_sel_lsb;
            logic wait_alu_result_sel_lsb;
            assign wait_alu_result_sel_lsb =
                wait_alu_add | wait_alu_sub | wait_alu_auipc |
                wait_bjp_jump |
                wait_alu_sh1add | wait_alu_sh2add | wait_alu_sh3add |
                wait_alu_slt | wait_bjp_signed_compare_alu |
                wait_alu_xor | wait_alu_sra | wait_alu_and |
                wait_alu_andn | wait_alu_max | wait_alu_maxu |
                wait_alu_zext_h | wait_alu_bext | wait_alu_binv |
                wait_bjp_eq_compare_alu | wait_zbb_result_sel_lsb;
            logic p5_issue_alu_result_sel_lsb;
            always_comb begin
                case (issue_from_wait)
                    1'b0: p5_issue_alu_result_sel_lsb =
                        current_alu_result_sel_lsb;
                    1'b1: p5_issue_alu_result_sel_lsb =
                        wait_alu_result_sel_lsb;
                    default: p5_issue_alu_result_sel_lsb =
                        logic_alu_result_sel_lsb;
                endcase
            end
            assign issue_alu_result_sel_lsb = p5_issue_alu_result_sel_lsb;
        end else begin : gen_non_p5_parallel_alu_result_sel_lsb
            assign issue_alu_result_sel_lsb = logic_alu_result_sel_lsb;
        end
    endgenerate
    logic current_rs1_lsu_normal_bypass_now;
    assign current_rs1_lsu_normal_bypass_now =
        !issue_from_wait && exu_lsu_normal_bypass_valid_q &&
        hdu_rs1_dep_valid &&
        (hdu_rs1_dep_id == exu_lsu_normal_bypass_commit_id_q) &&
        (hdu_bypass_src_op1 == `BYPASS_SRC_LSU);
    logic current_rs2_lsu_normal_bypass_now;
    assign current_rs2_lsu_normal_bypass_now =
        !issue_from_wait && exu_lsu_normal_bypass_valid_q &&
        hdu_rs2_dep_valid &&
        (hdu_rs2_dep_id == exu_lsu_normal_bypass_commit_id_q) &&
        (hdu_bypass_src_op2 == `BYPASS_SRC_LSU);
    logic wait_rs1_lsu_normal_bypass_now;
    assign wait_rs1_lsu_normal_bypass_now =
        issue_from_wait && exu_lsu_normal_bypass_valid_q &&
        wait_rs1_lsu_issue_bypass_now &&
        (wait_rs1_dep_id == exu_lsu_normal_bypass_commit_id_q);
    logic wait_rs2_lsu_normal_bypass_now;
    assign wait_rs2_lsu_normal_bypass_now =
        issue_from_wait && exu_lsu_normal_bypass_valid_q &&
        wait_rs2_lsu_issue_bypass_now &&
        (wait_rs2_dep_id == exu_lsu_normal_bypass_commit_id_q);
    logic issue_rs1_lsu_normal_bypass;
    assign issue_rs1_lsu_normal_bypass =
        (PIPELINE_STAGES != 3) &&
        (current_rs1_lsu_normal_bypass_now || wait_rs1_lsu_normal_bypass_now);
    logic issue_rs2_lsu_normal_bypass;
    assign issue_rs2_lsu_normal_bypass =
        (PIPELINE_STAGES != 3) &&
        (current_rs2_lsu_normal_bypass_now || wait_rs2_lsu_normal_bypass_now);
    logic [`REG_DATA_WIDTH-1:0] issue_rs1_rdata_base;
    assign issue_rs1_rdata_base =
        issue_from_wait ? (issue_data_exu_local_op_pre ? wait_rs1_rdata_exu_fast :
                           wait_rs1_rdata_fast) :
        current_rs1_capture_data;
    logic [`REG_DATA_WIDTH-1:0] issue_rs1_rdata;
    assign issue_rs1_rdata =
        issue_rs1_lsu_normal_bypass ? exu_lsu_bypass_bank_data_i :
        issue_rs1_rdata_base;
    // 访存地址依赖保持到 GPR 或等待槽数值可用，LSU 结果旁路只服务 ALU、MUL 和条件分支接收端
    // 如果保留不可能使用的旁路选择器，读完成有效位会反向进入 AGU 的进位路径
    logic [`BUS_ADDR_WIDTH-1:0] issue_mem_rs1_rdata;
    assign issue_mem_rs1_rdata =
        (!issue_is_mem_fast && (PIPELINE_STAGES != 5)) ?
            {`BUS_ADDR_WIDTH{1'b0}} :
        issue_from_wait ? wait_rs1_rdata_mem_fast :
        current_rs1_mem_addr_data;
    logic [`BUS_ADDR_WIDTH-1:0] issue_mem_addr_precomputed;
    assign issue_mem_addr_precomputed =
        issue_from_wait ? wait_mem_addr_sum : current_mem_addr_sum;
    logic [`REG_DATA_WIDTH-1:0] issue_rs2_rdata_base;
    assign issue_rs2_rdata_base =
        issue_from_wait ? (issue_data_exu_local_op_pre ? wait_rs2_rdata_exu_fast :
                           wait_rs2_rdata_fast) :
        current_rs2_capture_data;
    logic [`REG_DATA_WIDTH-1:0] issue_rs2_rdata;
    assign issue_rs2_rdata =
        issue_rs2_lsu_normal_bypass ? exu_lsu_bypass_bank_data_i :
        issue_rs2_rdata_base;
    logic issue_data_op_alu;
    assign issue_data_op_alu = issue_group_alu;
    logic issue_data_op_bjp;
    assign issue_data_op_bjp = issue_group_bjp;
    logic [`DECINFO_WIDTH-1:0] issue_data_alu_info;
    assign issue_data_alu_info =
        {`DECINFO_WIDTH{issue_data_op_alu}} & issue_data_dec_info_bus;
    logic [`DECINFO_WIDTH-1:0] issue_data_bjp_info;
    assign issue_data_bjp_info =
        {`DECINFO_WIDTH{issue_data_op_bjp}} & issue_data_dec_info_bus;
    logic issue_data_bjp_wb_req;
    assign issue_data_bjp_wb_req = issue_data_bjp_info[`DECINFO_BJP_JUMP];
    logic issue_data_bjp_cond_req;
    assign issue_data_bjp_cond_req = issue_data_op_bjp && !issue_data_bjp_wb_req;
    logic [`REG_DATA_WIDTH-1:0] issue_link_offset;
    assign issue_link_offset =
        issue_inst_len_2 ? `REG_DATA_WIDTH'd2 : `REG_DATA_WIDTH'd4;
    logic [`BYPASS_SRC_WIDTH-1:0] issue_bypass_src_op1_raw;
    assign issue_bypass_src_op1_raw =
        issue_rs1_lsu_normal_bypass ? `BYPASS_SRC_NONE :
        (issue_from_wait ? wait_bypass_src_op1 : hdu_bypass_src_op1);
    logic [`BYPASS_SRC_WIDTH-1:0] issue_bypass_src_op2_raw;
    assign issue_bypass_src_op2_raw =
        issue_rs2_lsu_normal_bypass ? `BYPASS_SRC_NONE :
        (issue_from_wait ? wait_bypass_src_op2 : hdu_bypass_src_op2);
    logic issue_bypass_bank_op1_raw;
    assign issue_bypass_bank_op1_raw =
        issue_from_wait ? wait_bypass_bank_op1 : hdu_bypass_bank_op1;
    logic issue_bypass_bank_op2_raw;
    assign issue_bypass_bank_op2_raw =
        issue_from_wait ? wait_bypass_bank_op2 : hdu_bypass_bank_op2;
    // 等待槽已保存这些掩码，发射级无需在旁路寄存器前再次汇合指令类别和细节控制
    logic issue_bypass_op1_used;
    assign issue_bypass_op1_used = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_BYPASS_OP1] :
        current_class_ctrl[WAIT_CTRL_BYPASS_OP1];
    logic issue_bypass_op2_used;
    assign issue_bypass_op2_used = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_BYPASS_OP2] :
        current_class_ctrl[WAIT_CTRL_BYPASS_OP2];
    logic [`BYPASS_SRC_WIDTH-1:0] issue_bypass_src_op1;
    assign issue_bypass_src_op1 =
        issue_bypass_op1_used ? issue_bypass_src_op1_raw : `BYPASS_SRC_NONE;
    logic [`BYPASS_SRC_WIDTH-1:0] issue_bypass_src_op2;
    assign issue_bypass_src_op2 =
        issue_bypass_op2_used ? issue_bypass_src_op2_raw : `BYPASS_SRC_NONE;
    logic issue_bypass_bank_op1;
    assign issue_bypass_bank_op1 =
        issue_bypass_op1_used &&
        (issue_bypass_src_op1_raw == `BYPASS_SRC_ALU) ?
        issue_bypass_bank_op1_raw : 1'b0;
    logic issue_bypass_bank_op2;
    assign issue_bypass_bank_op2 =
        issue_bypass_op2_used &&
        (issue_bypass_src_op2_raw == `BYPASS_SRC_ALU) ?
        issue_bypass_bank_op2_raw : 1'b0;
    logic issue_alu_result_bank;
    assign issue_alu_result_bank = hdu_alu_result_bank;
    logic [`REG_DATA_WIDTH-1:0] issue_pipe_rs1_rdata;
    assign issue_pipe_rs1_rdata = issue_rs1_rdata;
    logic [`REG_DATA_WIDTH-1:0] issue_pipe_rs2_rdata;
    assign issue_pipe_rs2_rdata = issue_rs2_rdata;
    logic [`REG_DATA_WIDTH-1:0] issue_alu_op1_fast;
    assign issue_alu_op1_fast =
        (issue_data_alu_info[`DECINFO_ALU_OP1PC] || issue_data_bjp_wb_req) ? issue_dec_pc :
        issue_data_alu_info[`DECINFO_ALU_LUI] ? `ZeroWord :
        issue_rs1_rdata;
    logic [`REG_DATA_WIDTH-1:0] issue_alu_op2_fast;
    assign issue_alu_op2_fast =
        issue_data_bjp_wb_req ? issue_link_offset :
        issue_data_bjp_cond_req ? issue_rs2_rdata :
        issue_data_op_alu ? (issue_data_alu_info[`DECINFO_ALU_OP2IMM] ? issue_dec_imm : issue_rs2_rdata) :
        `ZeroWord;
    logic [`REG_ADDR_WIDTH-1:0] issue_reg_waddr;
    assign issue_reg_waddr =
        issue_from_wait ? wait_reg_waddr :
        reg_waddr_i;
    logic issue_reg_we_raw;
    assign issue_reg_we_raw =
        issue_from_wait ? wait_reg_we : reg_we_i;
    // reg_we 是发射寄存器保存的控制字段，并由级内有效位限定
    // issue_accept 不进入该 D 输入，避免跳转地址修正反馈扇出到宽寄存器
    logic issue_reg_we;
    assign issue_reg_we = issue_reg_we_raw;
    logic issue_csr_we;
    assign issue_csr_we =
        issue_accept && !issue_from_wait && csr_we_i;
    logic [`EX_INFO_BUS_WIDTH-1:0] issue_ex_info_bus;
    assign issue_ex_info_bus =
        issue_from_wait ? wait_ex_info_bus :
        ex_info_bus_i;
    logic issue_is_pred_branch;
    assign issue_is_pred_branch =
        issue_from_wait ? 1'b0 :
        is_pred_branch_i;
    logic issue_is_pred_jalr;
    assign issue_is_pred_jalr =
        issue_from_wait ? 1'b0 :
        is_pred_jalr_i;
    logic issue_pred_taken;
    assign issue_pred_taken =
        (issue_from_wait || !ENABLE_BPU_ENHANCED) ? 1'b0 :
        pred_taken_i;
    logic [`INST_ADDR_WIDTH-1:0] issue_pred_target;
    assign issue_pred_target =
        issue_from_wait ? {`INST_ADDR_WIDTH{1'b0}} :
        pred_target_i;
    logic issue_illegal_inst;
    assign issue_illegal_inst =
        issue_inst_valid && !issue_from_wait && illegal_inst_i;

    assign mem_commit_id_o = commit_id_o;
    assign mul_commit_id_o = commit_id_o;
    assign div_commit_id_o = commit_id_o;

    // IDU 的 reg_we 已在唯一译码边界排除 x0；等待槽只保存并回放该位。
    // 直接复用它可保留“x0 不分配”语义，并避免在 HDU 分配入口再次建立
    // 五位零比较，把写回编号反馈到全部记分牌状态端点。
    logic issue_scoreboard_we;
    assign issue_scoreboard_we = issue_reg_we_raw;
    // P3 将译码请求直接送入 EXU，即使记分牌发射条件为真，异常或较早跳转修正也可能在当前周期取消请求
    // 因此不能为 EXU 未接收的操作保留传输编号有效状态
    // 当前 JAL 和 JALR 是例外，它们自身的非异常跳转修正在当前周期置位，链接结果必须保留分配
    // 同步异常另行处理，例如未对齐 JAL 或 JALR 会将 EXU 写地址置为 x0，因此不能消耗已分配编号
    logic stage3_allocation_killed;
    assign stage3_allocation_killed =
        (PIPELINE_STAGES == 3) &&
        (stage3_sync_trap_i || int_assert_i ||
         (stall_flag_i[`CU_FLUSH] &&
          // JAL/JALR 可由 RAW 等待槽发射；其自身跳转修正不能抑制延迟链接结果的分配
          !issue_data_bjp_wb_req));
    // HDU 和 WBU 只接收已经被发射级确认的分配
    // CLINT 原始事件和下一拍的清除请求都会阻止确认，因此两种周期均不会留下新的目的寄存器占用状态
    // 非 P5 配置中的 issue_hdu_accept 与先前条件等价，保持原有行为
    // 按等待槽发射/当前发射拆分记分牌分配条件，避免 issue_valid_pre 与 issue_reg_we_raw 串行汇合
    logic issue_accept_gate;
    assign issue_accept_gate =
        stage3_issue_available &&
        !stall_flag_i[`CU_STALL_DISPATCH] &&
        !p5_retire_issue_hold &&
        !stage3_allocation_killed;
    logic hdu_alloc_wait_gate;
    assign hdu_alloc_wait_gate = issue_accept_gate && wait_reg_we;
    // 写 rd 指令非条件分支，复用无 HDU 冒险的常规发射窗口，末级单层 LUT6 合并 WAW/RAW 阻塞
    logic hdu_alloc_cur_gate_no_waw;
    assign hdu_alloc_cur_gate_no_waw =
        issue_accept_gate &&
        current_can_issue_no_bjp_no_hdu &&
        !current_struct_blocked &&
        !hdu_barrier_hazard &&
        reg_we_i;
    assign hdu_alloc_accept =
        issue_from_wait ? hdu_alloc_wait_gate :
                          (!current_rs1_dep_blocked && !current_rs2_dep_blocked &&
                           !current_waw_blocked && hdu_alloc_cur_gate_no_waw);
    assign hdu_inst_we_en = hdu_alloc_accept;
    assign wb_alloc_valid_o = hdu_inst_we_en;
    assign wb_alloc_waddr_o = issue_reg_waddr;
    assign wb_alloc_commit_id_o = hdu_long_inst_id;
    assign wb_alloc_rollback_o =
        hdu_flush_rollback || p5_retire_hdu_rollback;
    assign wb_alloc_rollback_commit_id_o = p5_retire_hdu_rollback ?
        p5_retire_hdu_rollback_commit_id : hdu_alloc_commit_id_q;
    assign wb_alloc_prewrite_inhibit_o = p5_wb_alloc_prewrite_inhibit;
    assign wb_alloc_prewrite_inhibit_commit_id_o =
        p5_wb_alloc_prewrite_inhibit_commit_id;

    // 将 WAW/结构阻塞移至 wait_retire_event_q 末级 LUT4，避免与 capture_window_if_wait 串行共享
    logic wait_retire_base;
    assign wait_retire_base =
        issue_from_wait && !stall_flag_i[`CU_STALL_DISPATCH] && !p5_retire_issue_hold;
    logic wait_retire_blocked_no_hdu;
    assign wait_retire_blocked_no_hdu =
        capture_window_if_wait_no_hdu && (current_raw_blocked || current_dep_wait_queue);

    // 等待槽寄存器在接收新指令时整体更新，异常和 flush 会撤销其有效位
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dispatch_flush_event_q <= 1'b0;
            dispatch_int_event_q <= 1'b0;
            dispatch_flush_preserve_q <= 1'b0;
            wait_retire_event_q <= 1'b0;
            hdu_alloc_event_q <= 1'b0;
            hdu_alloc_commit_id_q <= {`COMMIT_ID_WIDTH{1'b0}};
            agu_forward_realloc_mask_q <= {AGU_FORWARD_DEPTH{1'b0}};
            preserve_wait_on_flush <= 1'b0;
        end else begin
    // EXU 跳转修正先在原始一位事件寄存器中登记，下一周期所有等待槽判断使用寄存后的本地状态
    // 并行快照保留分配状态，使分支绕过等待槽和 HDU 回滚行为保持周期级一致
            dispatch_flush_event_q <= stall_flag_i[`CU_FLUSH];
            dispatch_int_event_q <= int_assert_i;
            dispatch_flush_preserve_q <= preserve_wait_payload;
            wait_retire_event_q <=
                wait_retire_base &&
                (current_waw_blocked || current_struct_blocked || !wait_retire_blocked_no_hdu);
            hdu_alloc_event_q <= hdu_inst_we_en;
            if (hdu_inst_we_en) begin
                hdu_alloc_commit_id_q <= hdu_long_inst_id;
            end
            if ((PIPELINE_STAGES != 3) && hdu_inst_we_en) begin
                agu_forward_realloc_mask_q <= (AGU_FORWARD_ID_ZERO << hdu_long_inst_id);
            end else begin
                agu_forward_realloc_mask_q <= {AGU_FORWARD_DEPTH{1'b0}};
            end
            preserve_wait_on_flush <= issue_current_bjp_over_wait_early;
        end
    end

    // 旁路有效标志打拍保存，延迟到达的执行结果不会直接驱动发射级相关性控制
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            agu_forward_valid <= {AGU_FORWARD_DEPTH{1'b0}};
        end else begin
            // 分配后的第一个可见周期由 agu_forward_valid_live 立即屏蔽旧值，
            // 此处再以寄存后的编号清除状态；若新结果恰在本周期返回，置位优先级更高。
            for (int slot_idx = 0; slot_idx < AGU_FORWARD_DEPTH; slot_idx = slot_idx + 1) begin
                if ((agu_lsu_wr_en && (exu_lsu_bypass_commit_id_i == `COMMIT_ID_WIDTH'(slot_idx))) ||
                    (agu_alu_wr_en && (exu_alu_bypass_commit_id_i == `COMMIT_ID_WIDTH'(slot_idx)))) begin
                    agu_forward_valid[slot_idx] <= 1'b1;
                end else if ((commit_valid_i && (commit_id_i == `COMMIT_ID_WIDTH'(slot_idx))) ||
                             agu_forward_realloc_mask_q[slot_idx]) begin
                    agu_forward_valid[slot_idx] <= 1'b0;
                end
            end
        end
    end

    // 按槽位展开旁路数据写入（保留 LSU 覆盖 ALU 的原有优先级），避免生成宽桶形移位器
    assign agu_alu_wr_en = exu_alu_agu_forward_valid_i &&
                           !(commit_valid_i && (commit_id_i == exu_alu_bypass_commit_id_i));
    assign agu_lsu_wr_en = exu_lsu_bypass_valid_i &&
                           !(commit_valid_i && (commit_id_i == exu_lsu_bypass_commit_id_i));

    always_ff @(posedge clk) begin
        for (int slot_idx = 0; slot_idx < AGU_FORWARD_DEPTH; slot_idx = slot_idx + 1) begin
            if (agu_lsu_wr_en && (exu_lsu_bypass_commit_id_i == `COMMIT_ID_WIDTH'(slot_idx))) begin
                agu_forward_data[slot_idx] <= exu_lsu_bypass_data_i;
            end else if (agu_alu_wr_en && (exu_alu_bypass_commit_id_i == `COMMIT_ID_WIDTH'(slot_idx))) begin
                agu_forward_data[slot_idx] <= exu_alu_agu_forward_data_i;
            end
        end
    end

    // 实例化HDU模块
    hdu_select #(
        .PIPELINE_STAGES(PIPELINE_STAGES),
        .ENABLE_BPU_ENHANCED(ENABLE_BPU_ENHANCED),
        // 集成 WBU 在该寄存位置捕获 LSU 完成状态，响应周期使用当前完成信息，随后使用 WBU 提交转发
        // 因此下一周期无需再次保存写回编号表
        .LSU_BYPASS_COMMITS_NEXT_CYCLE(1'b1)
    ) u_hdu (
        .clk(clk),
        .rst_n(rst_n),
        .rd_we_valid(hdu_alloc_accept),
        .alloc_cancel_i     (1'b0),
        .flush_pop_i         (int_assert_i || hdu_flush_rollback),
        .id_payload_advance_i(id_payload_advance),
        .next_rs1_addr_i(next_reg1_raddr_i),
        .next_rs2_addr_i(next_reg2_raddr_i),
        .held_rs1_alloc_match_i(current_rs1_dep_wait_queue),
        .held_rs2_alloc_match_i(current_rs2_dep_wait_queue),
        .rd_addr(reg_waddr_i),
        .rs1_addr_i(reg1_raddr_i),
        .rs2_addr_i(reg2_raddr_i),
        .rs1_re(rs1_re_i),
        .rs2_re(rs2_re_i),
        .rd_we(reg_we_i),
        .ex_info_bus(ex_info_bus_i),  // 连接到hdu
        .inst_valid_i(current_inst_valid),
        .is_mem_inst_i(current_is_mem_inst),
        .is_mem_store_i(current_is_store),
        .bjp_cond_compare_i(current_bjp_cond_compare),
        .full_barrier_i(current_full_barrier),
        .agu_forward_valid_i(agu_forward_valid_live),
        .lsu_load_bypass_i(exu_lsu_bypass_valid_timing),
        .lsu_load_bypass_commit_now_i(lsu_load_bypass_commit_now),
        .lsu_load_bypass_id_i(exu_lsu_bypass_commit_id_timing),
        .mul_bypass_i(exu_mul_bypass_valid_timing),
        .mul_bypass_id_i(exu_mul_bypass_commit_id_timing),
        .alloc_rd_addr_i(issue_reg_waddr),
        .alloc_rd_we_i(issue_reg_we_raw),
        .alloc_ex_info_bus_i(issue_ex_info_bus),
        .commit_valid_i(commit_valid_i),
        .commit_id_i(commit_id_i),
        .commit_reg_we_i(commit_reg_we_i),
        .commit_reg_waddr_i(commit_reg_waddr_i),
        .stage3_tag_query_valid_i(stage3_tag_query_valid_i),
        .stage3_tag_query_id_i(stage3_tag_query_id_i),
        .commit_id_o(hdu_long_inst_id),
        .long_inst_atom_lock_o(long_inst_atom_lock_o),
        .non_alu_busy_o(hdu_non_alu_busy),
        .bypass_src_op1_o(hdu_bypass_src_op1),
        .bypass_src_op2_o(hdu_bypass_src_op2),
        .bypass_bank_op1_o(hdu_bypass_bank_op1),
        .bypass_bank_op2_o(hdu_bypass_bank_op2),
        .alu_result_bank_o(hdu_alu_result_bank),
        .waw_hazard_o(unused_hdu_waw_hazard),
        .waw_blocked_o(hdu_waw_blocked),
        .fifo_full_o(hdu_fifo_full),
        .stage3_arch_live_o(stage3_arch_live_o),
        .stage3_tag_valid_o(stage3_tag_valid_o),
        .stage3_tag_waddr_o(stage3_tag_waddr_o),
        .struct_hazard_o(hdu_struct_hazard),
        .barrier_hazard_o(hdu_barrier_hazard),
        .raw_hazard_o(unused_hdu_raw_hazard),
        .hazard_blocked_o(unused_hdu_hazard_blocked),
        .rs1_dep_blocked_o(hdu_rs1_dep_blocked),
        .rs2_dep_blocked_o(hdu_rs2_dep_blocked),
        .agu_forward_op1_o(hdu_agu_forward_op1),
        .agu_forward_candidate_op1_o(hdu_agu_forward_candidate_op1),
        .rs1_dep_valid_o(hdu_rs1_dep_valid),
        .rs1_dep_id_o(hdu_rs1_dep_id),
        .rs1_dep_has_older_o(unused_hdu_rs1_dep_has_older),
        .rs2_dep_valid_o(hdu_rs2_dep_valid),
        .rs2_dep_id_o(hdu_rs2_dep_id),
        .rs2_dep_has_older_o(unused_hdu_rs2_dep_has_older)
    );

    // 等待指令被提交结果唤醒时，仅更新对应源操作数的就绪状态和旁路数据
    always_ff @(posedge clk) begin
        if (wait_valid_live && commit_wait_wakeup) begin
            if (!wait_rs1_ready && (wait_rs1_dep_id == commit_id_i)) begin
                wait_rs1_rdata <= commit_reg_wdata_i;
            end
            if (!wait_rs2_ready && (wait_rs2_dep_id == commit_id_i)) begin
                wait_rs2_rdata <= commit_reg_wdata_i;
            end
        end

        if (wait_data_capture_update) begin
            wait_rs1_rdata <= current_rs1_wait_capture_data;
            wait_rs2_rdata <= current_rs2_wait_capture_data;
        end
    end

    // 等待槽有效位由事件失效标志统一清除，避免多个异步控制条件直接驱动宽寄存器
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wait_valid <= 1'b0;
        end else begin
            // 已寄存事件掩码使取消或退休的槽在当前周期不可见
            // wait_valid 写入逻辑修正物理状态，同时允许阻塞指令在同一时钟沿重新填充该槽而不增加发射气泡
            if (wait_invalidate_event) begin
                wait_valid <= 1'b0;
            end
            if (wait_capture_update) begin
                wait_valid <= 1'b1;
            end
        end
    end

    // P4/P5 中 id_payload_advance 有效时恒满足 !CU_STALL_DISPATCH 与 !current_nonraw_blocked，
    // 数据选择端无需重复经过 WAW/结构阻塞和全局停顿
    logic current_wait_match_use_cur;
    assign current_wait_match_use_cur =
        (PIPELINE_STAGES == 3) ? wait_capture_update : capture_current_pre_no_hdu;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            current_wait_rs1_match_q <= 1'b0;
            current_wait_rs2_match_q <= 1'b0;
            current_wait_rd_match_q <= 1'b0;
        end else if (id_payload_advance) begin
            current_wait_rs1_match_q <=
                current_wait_match_use_cur ? next_rs1_eq_cur_rd : next_rs1_eq_wait_rd;
            current_wait_rs2_match_q <=
                current_wait_match_use_cur ? next_rs2_eq_cur_rd : next_rs2_eq_wait_rd;
            current_wait_rd_match_q <=
                current_wait_match_use_cur ? next_rd_eq_cur_rd : next_rd_eq_wait_rd;
        end
    end

    always_ff @(posedge clk) begin
        // 只有真实的 wait_capture_update 才会更新等待槽的就绪状态
        // 槽被置为有效时，提前计算的就绪值与预测刷新状态等价；其他情况下这些输入不会被使用
        if (wait_payload_local_update) begin
            wait_rs1_ready <= current_rs1_capture_ready;
            wait_rs2_ready <= current_rs2_capture_ready;
        end else if (wait_valid_live && commit_wait_wakeup) begin
            if (!wait_rs1_ready && (wait_rs1_dep_id == commit_id_i)) begin
                wait_rs1_ready <= 1'b1;
            end
            if (!wait_rs2_ready && (wait_rs2_dep_id == commit_id_i)) begin
                wait_rs2_ready <= 1'b1;
            end
        end

        if (wait_payload_local_update) begin
            wait_rs1_dep_id <= current_rs1_capture_dep_id;
            wait_rs2_dep_id <= current_rs2_capture_dep_id;
        end
    end

    always_ff @(posedge clk) begin
        if (wait_payload_local_update) begin
            wait_dec_info_bus <= dec_info_bus_i;
            wait_class_ctrl_q <= current_class_ctrl;
            wait_dec_imm <= dec_imm_i;
            wait_dec_pc <= dec_pc_i;

            wait_inst <= inst_i;
            wait_reg_waddr <= reg_waddr_i;
            wait_reg_we <= reg_we_i;
            wait_rs1_re <= rs1_re_i;
            wait_ex_info_bus <= ex_info_bus_i;
        end
    end

    // 实例化dispatch_logic模块
    dispatch_logic #(
        .USE_SPLIT_ADDR_ADDERS(PIPELINE_STAGES == 5),
        .ENABLE_RV64(ENABLE_RV64),
        .ENABLE_ZBA (ENABLE_ZBA),
        .ENABLE_ZBB (ENABLE_ZBB),
        .ENABLE_ZBS (ENABLE_ZBS),
        .ENABLE_A   (ENABLE_A),
        .ENABLE_MISALIGNED_DATA(ENABLE_MISALIGNED_DATA),
        .ENABLE_BPU_ENHANCED(ENABLE_BPU_ENHANCED),
        .USE_PRECOMP_MEM_ADDR((PIPELINE_STAGES == 5) || ENABLE_BPU_ENHANCED)
    ) u_dispatch_logic (
        .dec_info_bus_i(issue_dec_info_bus),
        .op_alu_i      (issue_group_alu),
        .op_bjp_i      (issue_group_bjp),
        .op_muldiv_i   (issue_group_muldiv),
        .op_csr_i      (issue_group_csr),
        .op_mem_i      (issue_group_mem),
        .op_sys_i      (issue_group_sys),
        .dec_imm_i     (issue_dec_imm),
        .dec_pc_i      (issue_dec_pc),
        .bjp_addr_precomputed_i(issue_bjp_addr_precomputed),
        .rs1_rdata_i   (issue_rs1_rdata),
        .mem_rs1_rdata_i(issue_mem_rs1_rdata),
        .mem_addr_precomputed_i(issue_mem_addr_precomputed),

        // ALU信号
        .req_alu_o    (logic_req_alu),
        .alu_op_info_o(logic_alu_op_info),

        // BJP信号
        .req_bjp_o            (logic_req_bjp),
        .bjp_op_jal_o         (logic_bjp_op_jal),
        .bjp_op_beq_o         (logic_bjp_op_beq),
        .bjp_op_bne_o         (logic_bjp_op_bne),
        .bjp_op_blt_o         (logic_bjp_op_blt),
        .bjp_op_bltu_o        (logic_bjp_op_bltu),
        .bjp_op_bge_o         (logic_bjp_op_bge),
        .bjp_op_bgeu_o        (logic_bjp_op_bgeu),
        .bjp_op_jalr_o        (logic_bjp_op_jalr),
        .bjp_adder_result_o   (logic_bjp_adder_result),

        // MUL信号
        .req_mul_o      (logic_req_mul),
        .mul_op_mul_o   (logic_mul_op_mul),
        .mul_op_mulh_o  (logic_mul_op_mulh),
        .mul_op_mulhsu_o(logic_mul_op_mulhsu),
        .mul_op_mulhu_o (logic_mul_op_mulhu),
        .mul_op_clmul_o (logic_mul_op_clmul),
        .mul_op_clmulh_o(logic_mul_op_clmulh),
        .mul_op_clmulr_o(logic_mul_op_clmulr),

        // DIV信号
        .req_div_o    (logic_req_div),
        .div_op_div_o (logic_div_op_div),
        .div_op_divu_o(logic_div_op_divu),
        .div_op_rem_o (logic_div_op_rem),
        .div_op_remu_o(logic_div_op_remu),
        .div_op_word_o(logic_div_op_word),

        // CSR信号
        .req_csr_o  (logic_req_csr),
        .csr_csrrw_o(logic_csr_csrrw),
        .csr_csrrs_o(logic_csr_csrrs),
        .csr_csrrc_o(logic_csr_csrrc),

        // MEM信号
        .req_mem_o     (logic_req_mem),
        .mem_op_lb_o   (logic_mem_op_lb),
        .mem_op_lh_o   (logic_mem_op_lh),
        .mem_op_lw_o   (logic_mem_op_lw),
        .mem_op_lbu_o  (logic_mem_op_lbu),
        .mem_op_lhu_o  (logic_mem_op_lhu),
        .mem_op_lwu_o  (logic_mem_op_lwu),
        .mem_op_ld_o   (logic_mem_op_ld),
        .mem_op_load_o (logic_mem_op_load),
        .mem_op_store_o(logic_mem_op_store),
        .mem_op_sb_o   (logic_mem_op_sb),
        .mem_op_sh_o   (logic_mem_op_sh),
        .mem_op_sw_o   (logic_mem_op_sw),
        .mem_op_sd_o   (logic_mem_op_sd),
        .mem_op_amo_o  (logic_mem_op_amo),
        .mem_amo_op_o  (logic_mem_amo_op),
        .mem_op_amo_d_o(logic_mem_op_amo_d),
        .mem_addr_o    (logic_mem_addr),
        .mem_wmask_o   (logic_mem_wmask),
        .misaligned_load_o(logic_mem_misaligned_load),
        .misaligned_store_o(logic_mem_misaligned_store),

        // SYS信号
        .sys_op_nop_o   (logic_sys_op_nop),
        .sys_op_mret_o  (logic_sys_op_mret),
        .sys_op_ecall_o (logic_sys_op_ecall),
        .sys_op_ebreak_o(logic_sys_op_ebreak),
        .sys_op_fence_o (logic_sys_op_fence),
        .sys_op_dret_o  (logic_sys_op_dret)
    );



    // 实例化dispatch_pipe模块
	    dispatch_pipe #(
	        .PIPELINE_STAGES(PIPELINE_STAGES),
	        .ENABLE_RV64(ENABLE_RV64),
	        .ENABLE_C   (ENABLE_C),
	        .ENABLE_A   (ENABLE_A),
	        .ENABLE_BPU_ENHANCED(ENABLE_BPU_ENHANCED),
	        .ENABLE_LSU_HOT_CACHE(ENABLE_LSU_HOT_CACHE),
	        .LSU_HOT_CACHE_EPOCH_WIDTH(LSU_HOT_CACHE_EPOCH_WIDTH)
	    ) u_dispatch_pipe (
	        .clk         (clk),
	        .rst_n       (rst_n),
	        .stall_flag_i(dispatch_pipe_stall_flag),

        .inst_valid_i(issue_inst_valid),
        .inst_addr_i (issue_dec_pc),
        .inst_i      (issue_inst),
        .inst_len_2_i(issue_inst_len_2),
        .commit_id_i (hdu_long_inst_id),
        .stage3_issue_ticket_valid_i(hdu_inst_we_en),

        // 额外的IDU信号输入
        .reg_we_i        (issue_reg_we),
        .reg_waddr_i     (issue_reg_waddr),
        .csr_we_i        (issue_csr_we),
        // 寄存rs1/rs2数据
        .rs1_rdata_i     (issue_pipe_rs1_rdata),
        .rs2_rdata_i     (issue_pipe_rs2_rdata),
        .pred_taken_i    (issue_pred_taken),
        .is_pred_branch_i(issue_is_pred_branch),  // 连接预测分支信号输入
        .is_pred_jalr_i  (issue_is_pred_jalr),
        .pred_target_i   (issue_pred_target),
        // 非法指令信号输入
        .illegal_inst_i  (issue_illegal_inst),

        // ALU信号输入
        .req_alu_i     (logic_req_alu),
        .alu_op1_i     (issue_alu_op1_fast),
        .alu_op2_i     (issue_alu_op2_fast),
        .alu_op_info_i (logic_alu_op_info),
        .alu_result_sel_lsb_i(issue_alu_result_sel_lsb),
        .bypass_src_op1_i(issue_bypass_src_op1),
        .bypass_src_op2_i(issue_bypass_src_op2),
        .bypass_bank_op1_i(issue_bypass_bank_op1),
        .bypass_bank_op2_i(issue_bypass_bank_op2),
        .alu_result_bank_i(issue_alu_result_bank),

        // BJP信号输入
        .req_bjp_i            (logic_req_bjp),
        .bjp_op_jal_i         (logic_bjp_op_jal),
        .bjp_op_beq_i         (logic_bjp_op_beq),
        .bjp_op_bne_i         (logic_bjp_op_bne),
        .bjp_op_blt_i         (logic_bjp_op_blt),
        .bjp_op_bltu_i        (logic_bjp_op_bltu),
        .bjp_op_bge_i         (logic_bjp_op_bge),
        .bjp_op_bgeu_i        (logic_bjp_op_bgeu),
        .bjp_op_jalr_i        (logic_bjp_op_jalr),
        .bjp_adder_result_i   (logic_bjp_adder_result),

        // MUL信号输入
        .req_mul_i      (logic_req_mul),
        .mul_op_mul_i   (logic_mul_op_mul),
        .mul_op_mulh_i  (logic_mul_op_mulh),
        .mul_op_mulhsu_i(logic_mul_op_mulhsu),
        .mul_op_mulhu_i (logic_mul_op_mulhu),
        .mul_op_clmul_i (logic_mul_op_clmul),
        .mul_op_clmulh_i(logic_mul_op_clmulh),
        .mul_op_clmulr_i(logic_mul_op_clmulr),

        // DIV信号输入
        .req_div_i    (logic_req_div),
        .div_op_div_i (logic_div_op_div),
        .div_op_divu_i(logic_div_op_divu),
        .div_op_rem_i (logic_div_op_rem),
        .div_op_remu_i(logic_div_op_remu),
        .div_op_word_i(logic_div_op_word),

        // CSR信号输入
        .req_csr_i     (logic_req_csr),
        .csr_read_sel_i(issue_csr_read_sel),
        .csr_csrrw_i   (logic_csr_csrrw),
        .csr_csrrs_i(logic_csr_csrrs),
        .csr_csrrc_i(logic_csr_csrrc),

	        // MEM信号输入
        .req_mem_i     (logic_req_mem),
        .mem_op_lb_i   (logic_mem_op_lb),
        .mem_op_lh_i   (logic_mem_op_lh),
        .mem_op_lw_i   (logic_mem_op_lw),
        .mem_op_lbu_i  (logic_mem_op_lbu),
        .mem_op_lhu_i  (logic_mem_op_lhu),
        .mem_op_lwu_i  (logic_mem_op_lwu),
        .mem_op_ld_i   (logic_mem_op_ld),
        .mem_op_load_i (logic_mem_op_load),
        .mem_op_store_i(logic_mem_op_store),
        .mem_op_sb_i   (logic_mem_op_sb),
        .mem_op_sh_i   (logic_mem_op_sh),
        .mem_op_sw_i   (logic_mem_op_sw),
        .mem_op_sd_i   (logic_mem_op_sd),
        .mem_op_amo_i  (logic_mem_op_amo),
        .mem_amo_op_i  (logic_mem_amo_op),
        .mem_op_amo_d_i(logic_mem_op_amo_d),
	        .mem_addr_i    (logic_mem_addr),
        .mem_wmask_i   (logic_mem_wmask),
        .mem_misaligned_load_i(logic_mem_misaligned_load),
        .mem_misaligned_store_i(logic_mem_misaligned_store),
        .lsu_hot_cache_hit_i(issue_lsu_hot_nonraw_hit),
        .lsu_hot_cache_way_i(issue_lsu_hot_nonraw_way),
        .lsu_hot_cache_raw_hit_i(issue_lsu_hot_raw_hit),
        .lsu_hot_cache_raw_way_i(issue_lsu_hot_raw_way),
        .lsu_hot_cache_epoch_i(issue_lsu_hot_cache_epoch),
        .lsu_hot_cache_meta_update_i(pipe_lsu_hot_cache_meta_conflict),

        // SYS信号输入
        .sys_op_nop_i   (logic_sys_op_nop),
        .sys_op_mret_i  (logic_sys_op_mret),
        .sys_op_ecall_i (logic_sys_op_ecall),
        .sys_op_ebreak_i(logic_sys_op_ebreak),
        .sys_op_fence_i (logic_sys_op_fence),
        .sys_op_dret_i  (logic_sys_op_dret),

        // 指令地址和ID输出
        .inst_addr_o   (pipe_inst_addr_o),
        .inst_o        (pipe_inst_o),
        .inst_len_2_o  (pipe_inst_len_2_o),
        .commit_id_o   (commit_id_o),
        .inst_valid_o  (pipe_inst_valid_o),
        .stage3_issue_ticket_valid_o(pipe_stage3_ticket_valid_o),
        // 额外的IDU信号输出
        .reg_we_o      (pipe_reg_we_o),
        .reg_waddr_o   (pipe_reg_waddr_o),
        .csr_we_o      (pipe_csr_we_o),
        // 寄存rs1/rs2数据
        .rs1_rdata_o   (pipe_rs1_rdata_o),

        // ALU信号输出
        .req_alu_o     (req_alu_o),
        .alu_op1_o     (alu_op1_o),
        .alu_op2_o     (alu_op2_o),
        .alu_op_info_o (alu_op_info_o),
        .alu_result_sel_o(alu_result_sel_o),
        .bypass_src_op1_o(bypass_src_op1_o),
        .bypass_src_op2_o(bypass_src_op2_o),
        .bypass_bank_op1_o(bypass_bank_op1_o),
        .bypass_bank_op2_o(bypass_bank_op2_o),
        .alu_result_bank_o(alu_result_bank_o),
        // BJP信号输出
        .req_bjp_o            (req_bjp_o),
        .bjp_op_jal_o         (bjp_op_jal_o),
        .bjp_op_beq_o         (bjp_op_beq_o),
        .bjp_op_bne_o         (bjp_op_bne_o),
        .bjp_op_blt_o         (bjp_op_blt_o),
        .bjp_op_bltu_o        (bjp_op_bltu_o),
        .bjp_op_bge_o         (bjp_op_bge_o),
        .bjp_op_bgeu_o        (bjp_op_bgeu_o),
        .bjp_op_jalr_o        (bjp_op_jalr_o),
        .bjp_adder_result_o   (bjp_adder_result_o),
        .bpu_cond_recovery_pc_o(bpu_cond_recovery_pc_o),

        // MUL信号输出
        .req_mul_o      (req_mul_o),
        .mul_op1_o      (mul_op1_o),
        .mul_op2_o      (mul_op2_o),
        .mul_op_mul_o   (mul_op_mul_o),
        .mul_op_mulh_o  (mul_op_mulh_o),
        .mul_op_mulhsu_o(mul_op_mulhsu_o),
        .mul_op_mulhu_o (mul_op_mulhu_o),
        .mul_op_clmul_o (mul_op_clmul_o),
        .mul_op_clmulh_o(mul_op_clmulh_o),
        .mul_op_clmulr_o(mul_op_clmulr_o),

        // DIV信号输出
        .req_div_o    (req_div_o),
        .div_op1_o    (div_op1_o),
        .div_op2_o    (div_op2_o),
        .div_op_div_o (div_op_div_o),
        .div_op_divu_o(div_op_divu_o),
        .div_op_rem_o (div_op_rem_o),
        .div_op_remu_o(div_op_remu_o),
        .div_op_word_o(div_op_word_o),

        // 乘法和除法信号分别从对应执行单元输出

        // CSR信号输出
        .req_csr_o     (req_csr_o),
        .csr_addr_o    (csr_addr_o),
        .csr_read_sel_o(csr_read_sel_o),
        .csr_op1_o     (csr_op1_o),
        .csr_csrrw_o(csr_csrrw_o),
        .csr_csrrs_o(csr_csrrs_o),
        .csr_csrrc_o(csr_csrrc_o),

        // MEM信号输出
        .req_mem_o     (req_mem_o),
        .mem_op_lb_o   (mem_op_lb_o),
        .mem_op_lh_o   (mem_op_lh_o),
        .mem_op_lw_o   (mem_op_lw_o),
        .mem_op_lbu_o  (mem_op_lbu_o),
        .mem_op_lhu_o  (mem_op_lhu_o),
        .mem_op_lwu_o  (mem_op_lwu_o),
        .mem_op_ld_o   (mem_op_ld_o),
        .mem_op_load_o (mem_op_load_o),
        .mem_op_store_o(mem_op_store_o),
        .mem_op_sb_o   (mem_op_sb_o),
        .mem_op_sh_o   (mem_op_sh_o),
        .mem_op_sw_o   (mem_op_sw_o),
        .mem_op_sd_o   (mem_op_sd_o),
        .mem_op_amo_o  (mem_op_amo_o),
        .mem_amo_op_o  (mem_amo_op_o),
        .mem_op_amo_d_o(mem_op_amo_d_o),
        .mem_addr_o    (mem_addr_o),
        .mem_wdata_o   (mem_wdata_o),
        .mem_wmask_o   (mem_wmask_o),
        .mem_misaligned_load_o(mem_misaligned_load_o),
        .mem_misaligned_store_o(mem_misaligned_store_o),
        .lsu_hot_cache_hit_o(pipe_lsu_hot_cache_hit),
        .lsu_hot_cache_way_o(pipe_lsu_hot_cache_way),
        .lsu_hot_cache_epoch_o(pipe_lsu_hot_cache_epoch),
        // SYS信号输出
        .sys_op_nop_o      (sys_op_nop_o),
        .sys_op_mret_o     (sys_op_mret_o),
        .sys_op_ecall_o    (sys_op_ecall_o),
        .sys_op_ebreak_o   (sys_op_ebreak_o),
        .sys_op_fence_o    (sys_op_fence_o),
        .sys_op_dret_o     (sys_op_dret_o),
        .pred_taken_o      (pred_taken_o),
        .is_pred_branch_o  (is_pred_branch_o),    // 连接预测分支信号输出
        .is_pred_jalr_o    (is_pred_jalr_o),
        .pred_target_o     (pred_target_o),
        .illegal_inst_o    (illegal_inst_o)       // 非法指令信号输出
    );

endmodule
