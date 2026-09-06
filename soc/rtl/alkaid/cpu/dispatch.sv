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
    parameter bit ENABLE_BPU_ENHANCED    = 1'b0,
    parameter int BPU_GHR_BITS           = 2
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
    input wire [BPU_GHR_BITS-1:0]     pred_ghr_i,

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
    output wire [BPU_GHR_BITS-1:0]     bpu_cond_recovery_ghr_o,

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
    output wire [BPU_GHR_BITS-1:0] pred_ghr_o,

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

    wire [`COMMIT_ID_WIDTH-1:0] hdu_long_inst_id;

    // 各执行类别的请求和子操作位在此集中声明，便于统一进入发射流水
    wire                        logic_req_alu;
    wire [   `ALU_OP_WIDTH-1:0] logic_alu_op_info;

    wire                        logic_req_bjp;
    wire                        logic_bjp_op_jal;
    wire                        logic_bjp_op_beq;
    wire                        logic_bjp_op_bne;
    wire                        logic_bjp_op_blt;
    wire                        logic_bjp_op_bltu;
    wire                        logic_bjp_op_bge;
    wire                        logic_bjp_op_bgeu;
    wire                        logic_bjp_op_jalr;
    wire [`INST_ADDR_WIDTH-1:0] logic_bjp_adder_result;
    wire                        logic_mul_op_mul;
    wire                        logic_mul_op_mulh;
    wire                        logic_mul_op_mulhsu;
    wire                        logic_mul_op_mulhu;
    wire                        logic_mul_op_clmul;
    wire                        logic_mul_op_clmulh;
    wire                        logic_mul_op_clmulr;

    wire                        logic_req_mul;

    wire                        logic_div_op_div;
    wire                        logic_div_op_divu;
    wire                        logic_div_op_rem;
    wire                        logic_div_op_remu;
    wire                        logic_div_op_word;

    wire                        logic_req_div;

    wire                        logic_req_csr;
    wire                        logic_csr_csrrw;
    wire                        logic_csr_csrrs;
    wire                        logic_csr_csrrc;

    wire                        logic_req_mem;
    wire                        logic_mem_op_lb;
    wire                        logic_mem_op_lh;
    wire                        logic_mem_op_lw;
    wire                        logic_mem_op_lbu;
    wire                        logic_mem_op_lhu;
    wire                        logic_mem_op_lwu;
    wire                        logic_mem_op_ld;
    wire                        logic_mem_op_load;
    wire                        logic_mem_op_store;
    wire                        logic_mem_op_sb;
    wire                        logic_mem_op_sh;
    wire                        logic_mem_op_sw;
    wire                        logic_mem_op_sd;
    wire                        logic_mem_op_amo;
    wire [`AMO_OP_WIDTH-1:0]     logic_mem_amo_op;
    wire                        logic_mem_op_amo_d;
    wire [`BUS_ADDR_WIDTH-1:0]  logic_mem_addr;
    wire [(`BUS_DATA_WIDTH/8)-1:0] logic_mem_wmask;
    wire                        logic_mem_misaligned_load;
    wire                        logic_mem_misaligned_store;

    wire                        logic_sys_op_nop;
    wire                        logic_sys_op_mret;
    wire                        logic_sys_op_ecall;
    wire                        logic_sys_op_ebreak;
    wire                        logic_sys_op_fence;
    wire                        logic_sys_op_dret;

    wire hdu_alloc_accept;
    wire hdu_inst_we_en;

    // 等待槽保存因相关性未满足而暂时不能发射的一条指令，wait_valid 是唯一的占用标志
    // 跳转地址修正和退休事件先寄存为单比特事件，下一拍立即屏蔽等待槽
    // 随后本块更新 wait_valid，避免 EXU 较晚给出的跳转控制直接参与等待槽状态计算
    reg wait_valid;
    reg dispatch_flush_event_q;
    reg dispatch_int_event_q;
    reg dispatch_flush_preserve_q;
    reg wait_retire_event_q;
    reg hdu_alloc_event_q;
    reg [`COMMIT_ID_WIDTH-1:0] hdu_alloc_commit_id_q;
    // 等待槽同时保存译码、操作数、目的寄存器和依赖编号，唤醒后可直接重试发射
    reg [`DECINFO_WIDTH-1:0] wait_dec_info_bus;
    reg [`REG_DATA_WIDTH-1:0] wait_dec_imm;
    reg [`INST_ADDR_WIDTH-1:0] wait_dec_pc;
    // PC 相对目标与等待载荷在同一接收沿预计算并保存。等待项被唤醒时，
    // 就绪/仲裁选择只经过窄选择器，不再重新穿过 32 位地址加法器。
    reg [`INST_ADDR_WIDTH-1:0] wait_bjp_addr_q;
    reg [`INST_DATA_WIDTH-1:0] wait_inst;
    reg [`REG_DATA_WIDTH-1:0] wait_rs1_rdata;
    reg [`REG_DATA_WIDTH-1:0] wait_rs2_rdata;
    reg [`REG_ADDR_WIDTH-1:0] wait_reg_waddr;
    reg wait_reg_we;
    reg wait_rs1_re;
    reg [`EX_INFO_BUS_WIDTH-1:0] wait_ex_info_bus;
    reg wait_rs1_ready;
    reg wait_rs2_ready;
    reg [`COMMIT_ID_WIDTH-1:0] wait_rs1_dep_id;
    reg [`COMMIT_ID_WIDTH-1:0] wait_rs2_dep_id;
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
    reg [WAIT_CTRL_WIDTH-1:0] wait_class_ctrl_q;
    // 与活动等待目的寄存器的相等比较结果和译码地址属于同一组 ID 状态，并在同一推进时刻寄存
    // 这样可避免地址译码和等待槽寄存器共同驱动当前周期的队列 stall 控制
    reg current_wait_rs1_match_q;
    reg current_wait_rs2_match_q;
    reg current_wait_rd_match_q;
    reg preserve_wait_on_flush;
    // 带寄存器的配置中，跳转修正可能在较晚指令已经分配后到达，因此延迟刷新的回滚有效位需要撤销该分配
    // 三级配置直接处理当前 IF 响应，跳转修正到达 IF 前没有更晚指令可以分配
    // 如果在三级配置中撤销，会误删分支或 JAL 自身的目的寄存器，使后续写回清除已经复用的记分牌槽
    wire hdu_flush_rollback =
        (PIPELINE_STAGES != 3) &&
        dispatch_flush_event_q && hdu_alloc_event_q;

    wire p5_retire_issue_hold;
    wire p5_retire_hdu_rollback;
    wire [`COMMIT_ID_WIDTH-1:0] p5_retire_hdu_rollback_commit_id;
    wire p5_wb_alloc_prewrite_inhibit;
    wire [`COMMIT_ID_WIDTH-1:0]
        p5_wb_alloc_prewrite_inhibit_commit_id;

    // 退休事件仅在启用增强预测的五级配置生成本地回滚有效位，其余配置固定为无操作
    // 增强预测五级配置把退休回滚编号寄存，避免原始异常信号跨发射模块传播
    generate
        if ((PIPELINE_STAGES == 5) && ENABLE_BPU_ENHANCED) begin : gen_p5_perf_retire_boundary
            reg retire_rollback_valid_q;
            reg [`COMMIT_ID_WIDTH-1:0] retire_rollback_commit_id_q;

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
    wire wait_invalidate_event =
        dispatch_int_event_q ||
        (dispatch_flush_event_q && !dispatch_flush_preserve_q) ||
        (wait_retire_event_q && !dispatch_flush_event_q);
    wire wait_valid_live = wait_valid && !wait_invalidate_event;

    // 当前类别先解出为窄布尔量，后续仲裁和冒险判断不必反复比较整个控制字
    wire [`DECINFO_GRP_WIDTH-1:0] current_grp = dec_info_bus_i[`DECINFO_GRP_BUS];
    wire current_group_alu = (current_grp == `DECINFO_GRP_ALU);
    wire current_group_bjp = (current_grp == `DECINFO_GRP_BJP);
    wire current_group_muldiv = (current_grp == `DECINFO_GRP_MULDIV);
    wire current_group_csr = (current_grp == `DECINFO_GRP_CSR);
    wire current_group_mem = (current_grp == `DECINFO_GRP_MEM);
    wire current_group_sys = (current_grp == `DECINFO_GRP_SYS);
    wire current_mul_op = current_group_muldiv &&
                          dec_info_bus_i[`DECINFO_MULDIV_OP_MUL];
    wire current_bjp_jump = current_group_bjp &&
                            dec_info_bus_i[`DECINFO_BJP_JUMP];
    wire current_bjp_cond = current_group_bjp && !current_bjp_jump;
    wire current_mem_store = current_group_mem &&
                             dec_info_bus_i[`DECINFO_MEM_OP_STORE];
    wire [WAIT_CTRL_WIDTH-1:0] current_class_ctrl = {
        current_group_alu || current_bjp_cond || current_mul_op ||
            current_mem_store,
        current_group_alu || current_bjp_cond || current_mul_op,
        current_group_alu || current_mul_op,
        current_group_sys,
        current_group_mem,
        current_group_csr,
        current_group_muldiv,
        current_group_bjp,
        current_group_alu
    };
    wire current_inst_valid = inst_valid_i && ((current_grp != `DECINFO_GRP_NONE) || illegal_inst_i);
    wire current_is_mem_inst = current_group_mem;
    wire current_is_bjp_inst = current_group_bjp;
    wire current_is_load = current_is_mem_inst && dec_info_bus_i[`DECINFO_MEM_OP_LOAD];
    wire current_is_store = current_is_mem_inst && dec_info_bus_i[`DECINFO_MEM_OP_STORE];
    wire current_is_mul_inst = current_mul_op;
    wire current_bjp_jalr = current_is_bjp_inst && dec_info_bus_i[`DECINFO_BJP_OP1RS1];
    wire current_bjp_cond_compare =
        current_is_bjp_inst && !current_bjp_jalr && !dec_info_bus_i[`DECINFO_BJP_JUMP];
    wire current_bjp_backward =
        current_bjp_cond_compare && dec_imm_i[`REG_DATA_WIDTH-1];
    wire current_is_barrier = (current_grp == `DECINFO_GRP_BJP) ||
                              (current_grp == `DECINFO_GRP_CSR) ||
                              (current_grp == `DECINFO_GRP_SYS) ||
                              current_is_store ||
                              illegal_inst_i;

    wire wait_is_mem_inst = wait_class_ctrl_q[WAIT_CTRL_GRP_MEM];
    wire wait_is_load = wait_is_mem_inst && wait_dec_info_bus[`DECINFO_MEM_OP_LOAD];

    wire hdu_waw_blocked;
    wire hdu_fifo_full;
    wire hdu_struct_hazard;
    wire hdu_barrier_hazard;
    wire hdu_rs1_dep_blocked;
    wire hdu_rs2_dep_blocked;
    wire hdu_agu_forward_op1;
    wire hdu_agu_forward_candidate_op1;
    wire hdu_non_alu_busy;
    wire hdu_rs1_dep_valid;
    wire hdu_rs2_dep_valid;
    wire [`COMMIT_ID_WIDTH-1:0] hdu_rs1_dep_id;
    wire [`COMMIT_ID_WIDTH-1:0] hdu_rs2_dep_id;
    wire [`BYPASS_SRC_WIDTH-1:0] hdu_bypass_src_op1;
    wire [`BYPASS_SRC_WIDTH-1:0] hdu_bypass_src_op2;
    wire hdu_bypass_bank_op1;
    wire hdu_bypass_bank_op2;
    wire hdu_alu_result_bank;

    wire issue_lsu_hot_hit;
    wire issue_lsu_hot_way;
    wire issue_lsu_hot_nonraw_hit;
    wire issue_lsu_hot_nonraw_way;
    wire issue_lsu_hot_raw_hit;
    wire issue_lsu_hot_raw_way;
    wire pipe_lsu_hot_cache_hit;
    wire pipe_lsu_hot_cache_way;
    wire [LSU_HOT_CACHE_EPOCH_WIDTH-1:0] issue_lsu_hot_cache_epoch;
    wire [LSU_HOT_CACHE_EPOCH_WIDTH-1:0] pipe_lsu_hot_cache_epoch;
    wire pipe_lsu_hot_cache_meta_conflict;
    // 普通读响应先在本地寄存为旁路有效标志，避免 AXI 的 RVALID 信号直接驱动多个控制单元
    // AXI RVALID 到达较晚，不能直接扇出至 HDU、发射、IRS 与 WBU 控制
    // 普通读完成在本地保存为结果有效位
    // 同一时刻，EXU 的 LSU 旁路数据总线已保存读数据，复用该数据可避免增加第二个 32 位响应寄存器
    // 热缓存表命中仍可保持同拍旁路
    reg exu_lsu_normal_bypass_valid_q;
    reg [`COMMIT_ID_WIDTH-1:0] exu_lsu_normal_bypass_commit_id_q;
    reg exu_lsu_dtcm_bypass_valid_q;
    reg [`COMMIT_ID_WIDTH-1:0] exu_lsu_dtcm_bypass_commit_id_q;
    wire exu_lsu_normal_bypass_raw =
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
    wire lsu_hot_bypass_valid_local =
        ENABLE_LSU_HOT_CACHE && lsu_hot_cache_hit_o &&
        lsu_hot_cache_ready_i && !int_assert_i &&
        pipe_stage3_ticket_valid_o;

    // DTCM 和普通响应保留原有优先级；热命中只在两者都不存在时成为
    // 本拍的 LSU 旁路来源，提交编号选择和有效位使用同一优先顺序，避免
    // 热结果与已寄存响应在 HDU 控制逻辑中被并列合并
    wire lsu_bypass_prior_valid =
        exu_lsu_dtcm_bypass_valid_q ||
        exu_lsu_normal_bypass_valid_q;
    wire lsu_hot_bypass_selected =
        lsu_hot_bypass_valid_local && !lsu_bypass_prior_valid;
    wire exu_lsu_bypass_valid_timing =
        lsu_bypass_prior_valid || lsu_hot_bypass_selected;
    wire [`COMMIT_ID_WIDTH-1:0] exu_lsu_bypass_commit_id_timing =
        exu_lsu_dtcm_bypass_valid_q ?
        exu_lsu_dtcm_bypass_commit_id_q :
        exu_lsu_normal_bypass_valid_q ?
        exu_lsu_normal_bypass_commit_id_q :
        commit_id_o;
    // 只有已寄存的普通 AXI 或 DTCM 完成才会在当前 WBU 周期提交
    // 热缓存结果仍保留本拍操作数旁路，并在下一拍写回，因此不能作为当前提交项
    wire lsu_load_bypass_commit_now = lsu_bypass_prior_valid;


    wire exu_mul_bypass_valid_timing = exu_mul_bypass_valid_i;
    wire [`COMMIT_ID_WIDTH-1:0] exu_mul_bypass_commit_id_timing =
        exu_mul_bypass_commit_id_i;
    // P3 不使用 EXU 结果旁路，被阻塞的操作数只能由已寄存的 WBU 完成结果唤醒
    // 该门控只在本地生效，避免完成有效位变化后错误使用 P3 EXU 未生成的数据选择器唤醒等待槽
    wire wait_exu_bypass_allowed =
        (PIPELINE_STAGES != 3) &&
        wait_class_ctrl_q[WAIT_CTRL_EXU_BYPASS];
    wire wait_rs1_alu_bypass_now = wait_valid_live && !wait_rs1_ready &&
                                    exu_alu_bypass_valid_i &&
                                    (wait_rs1_dep_id == exu_alu_bypass_commit_id_i);
    wire wait_rs2_alu_bypass_now = wait_valid_live && !wait_rs2_ready &&
                                    exu_alu_bypass_valid_i &&
                                    (wait_rs2_dep_id == exu_alu_bypass_commit_id_i);
    wire wait_rs1_alu_issue_bypass_now =
        wait_exu_bypass_allowed && wait_rs1_alu_bypass_now;
    wire wait_rs2_alu_issue_bypass_now =
        wait_exu_bypass_allowed && wait_rs2_alu_bypass_now;
    wire wait_rs1_lsu_bypass_now = wait_valid_live && !wait_rs1_ready &&
                                    exu_lsu_bypass_valid_timing &&
                                    (wait_rs1_dep_id == exu_lsu_bypass_commit_id_timing);
    wire wait_rs2_lsu_bypass_now = wait_valid_live && !wait_rs2_ready &&
                                    exu_lsu_bypass_valid_timing &&
                                    (wait_rs2_dep_id == exu_lsu_bypass_commit_id_timing);
    wire wait_rs1_lsu_issue_bypass_now =
        wait_exu_bypass_allowed && wait_rs1_lsu_bypass_now;
    wire wait_rs2_lsu_issue_bypass_now =
        wait_exu_bypass_allowed && wait_rs2_lsu_bypass_now;
    wire wait_rs1_mul_bypass_now = wait_valid_live && !wait_rs1_ready &&
                                    exu_mul_bypass_valid_timing &&
                                    (wait_rs1_dep_id == exu_mul_bypass_commit_id_timing);
    wire wait_rs2_mul_bypass_now = wait_valid_live && !wait_rs2_ready &&
                                    exu_mul_bypass_valid_timing &&
                                    (wait_rs2_dep_id == exu_mul_bypass_commit_id_timing);
    // P5 在此只提供普通整数乘法完成有效位；Zbc 结果已在 exu_mul 的响应输出处过滤
    // 保留已寄存的普通乘法唤醒可恢复原有读后计算依赖吞吐，且不将 Zbc 响应数据、目的寄存器和 commit_id 重新接入发射模块
    wire wait_rs1_mul_issue_bypass_now =
        wait_exu_bypass_allowed && wait_rs1_mul_bypass_now;
    wire wait_rs2_mul_issue_bypass_now =
        wait_exu_bypass_allowed && wait_rs2_mul_bypass_now;
    wire [`BYPASS_SRC_WIDTH-1:0] wait_bypass_src_op1 = {
        wait_rs1_lsu_issue_bypass_now || wait_rs1_mul_issue_bypass_now,
        !wait_rs1_lsu_issue_bypass_now &&
            (wait_rs1_mul_issue_bypass_now || wait_rs1_alu_issue_bypass_now)
    };
    wire [`BYPASS_SRC_WIDTH-1:0] wait_bypass_src_op2 = {
        wait_rs2_lsu_issue_bypass_now || wait_rs2_mul_issue_bypass_now,
        !wait_rs2_lsu_issue_bypass_now &&
            (wait_rs2_mul_issue_bypass_now || wait_rs2_alu_issue_bypass_now)
    };
    wire wait_bypass_bank_op1 =
        (wait_rs1_lsu_issue_bypass_now || wait_rs1_mul_issue_bypass_now) ? 1'b0 :
        exu_alu_bypass_bank_i;
    wire wait_bypass_bank_op2 =
        (wait_rs2_lsu_issue_bypass_now || wait_rs2_mul_issue_bypass_now) ? 1'b0 :
        exu_alu_bypass_bank_i;
    localparam int AGU_FORWARD_DEPTH = (1 << `COMMIT_ID_WIDTH);
    reg [AGU_FORWARD_DEPTH-1:0] agu_forward_valid;
    reg [AGU_FORWARD_DEPTH-1:0][`BUS_ADDR_WIDTH-1:0] agu_forward_data;
    localparam logic [AGU_FORWARD_DEPTH-1:0] AGU_FORWARD_ID_ZERO =
        {{(AGU_FORWARD_DEPTH-1){1'b0}}, 1'b1};
    // 深流水分配事件已经在本模块边界寄存。新编号获得者可见的整个周期内
    // 先屏蔽旧 AGU 地址，并在周期末清除保存位，从而避免将 WBU 提交、
    // HDU 分配和四个动态索引寄存器的 CE 串成一条组合路径。
    wire [AGU_FORWARD_DEPTH-1:0] agu_forward_realloc_mask =
        ((PIPELINE_STAGES != 3) && hdu_alloc_event_q) ?
        (AGU_FORWARD_ID_ZERO << hdu_alloc_commit_id_q) :
        {AGU_FORWARD_DEPTH{1'b0}};
    wire [AGU_FORWARD_DEPTH-1:0] agu_forward_valid_live =
        agu_forward_valid & ~agu_forward_realloc_mask;
    wire current_rs1_agu_forward_hold = hdu_agu_forward_op1;
    // 从稳定的记分牌状态选择由结果来源编号保存的地址，agu_forward_valid 仍决定指令能否发射
    // 该选择不再位于发射周期保存的地址和标签数据之前
    wire current_rs1_agu_forward_candidate =
        (PIPELINE_STAGES == 3) ? 1'b0 : hdu_agu_forward_candidate_op1;
    // 在每个操作数来源旁并行形成可能的访存地址
    // HDU 依赖选择和 GPR x0、当前周期写回选择只决定已完成的加法结果，不进入 32 位进位链
    // 加法结果的低位同时供热缓存表查询使用，因此复用已有偏移加法器而不重复实例化
    wire current_gpr_write_through =
        commit_reg_we_i &&
        (reg1_raddr_i != `ZeroReg) &&
        (reg1_raddr_i == commit_reg_waddr_i);
    wire current_gpr_raw_selected =
        (reg1_raddr_i != `ZeroReg) &&
        !current_gpr_write_through;
    wire [`BUS_ADDR_WIDTH-1:0] current_raw_mem_addr_sum =
        rs1_raw_rdata_i[`BUS_ADDR_WIDTH-1:0] +
        dec_imm_i[`BUS_ADDR_WIDTH-1:0];
    wire [`BUS_ADDR_WIDTH-1:0] current_commit_mem_addr_sum =
        commit_reg_wdata_i[`BUS_ADDR_WIDTH-1:0] +
        dec_imm_i[`BUS_ADDR_WIDTH-1:0];
    wire [AGU_FORWARD_DEPTH-1:0][`BUS_ADDR_WIDTH-1:0]
        current_fwd_mem_addr_sum;
    for (genvar mem_fwd_id = 0;
         mem_fwd_id < AGU_FORWARD_DEPTH;
         mem_fwd_id = mem_fwd_id + 1) begin : gen_current_fwd_mem_addr
        assign current_fwd_mem_addr_sum[mem_fwd_id] =
            agu_forward_data[mem_fwd_id] +
            dec_imm_i[`BUS_ADDR_WIDTH-1:0];
    end
    wire [`BUS_ADDR_WIDTH-1:0] current_gpr_mem_addr_sum =
        (reg1_raddr_i == `ZeroReg) ?
            dec_imm_i[`BUS_ADDR_WIDTH-1:0] :
        current_gpr_write_through ? current_commit_mem_addr_sum :
                                    current_raw_mem_addr_sum;
    wire [`BUS_ADDR_WIDTH-1:0] current_mem_addr_sum =
        current_rs1_agu_forward_candidate ?
            current_fwd_mem_addr_sum[hdu_rs1_dep_id] :
            current_gpr_mem_addr_sum;
    // WAW 过滤可能抑制较早结果来源对寄存器堆的写入，但等待槽接收端仍需要其完成数据
    wire commit_wait_wakeup =
        commit_valid_i &&
        (commit_reg_we_i || (commit_reg_waddr_i != `ZeroReg));
    wire wait_rs1_agu_bypass_hold_now =
        (PIPELINE_STAGES != 3) &&
        wait_valid_live && wait_is_mem_inst && wait_rs1_re && !wait_rs1_ready &&
        agu_forward_valid_live[wait_rs1_dep_id];
    // WBU 是三级配置的寄存位置，完成数据在下一个完整周期内稳定
    // 因此可以像 GPR 当前周期写回一样唤醒等待槽的操作数
    wire stage3_wait_rs1_commit_now =
        (PIPELINE_STAGES == 3) && wait_valid_live && !wait_rs1_ready &&
        commit_wait_wakeup && (wait_rs1_dep_id == commit_id_i);
    wire stage3_wait_rs2_commit_now =
        (PIPELINE_STAGES == 3) && wait_valid_live && !wait_rs2_ready &&
        commit_wait_wakeup && (wait_rs2_dep_id == commit_id_i);
    wire wait_rs1_ready_fast = wait_rs1_ready ||
                               (|wait_bypass_src_op1) ||
                               wait_rs1_agu_bypass_hold_now ||
                               stage3_wait_rs1_commit_now;
    wire wait_rs2_ready_fast = wait_rs2_ready ||
                               (|wait_bypass_src_op2) ||
                               stage3_wait_rs2_commit_now;
    wire [`REG_DATA_WIDTH-1:0] wait_rs1_rdata_fast =
        stage3_wait_rs1_commit_now ? commit_reg_wdata_i : wait_rs1_rdata;
    wire [`BUS_ADDR_WIDTH-1:0] wait_rs1_rdata_mem_fast =
        stage3_wait_rs1_commit_now ?
            commit_reg_wdata_i[`BUS_ADDR_WIDTH-1:0] :
        wait_rs1_agu_bypass_hold_now ?
            agu_forward_data[wait_rs1_dep_id] :
            wait_rs1_rdata[`BUS_ADDR_WIDTH-1:0];
    wire [`BUS_ADDR_WIDTH-1:0] wait_mem_addr_sum =
        wait_rs1_rdata_mem_fast +
        wait_dec_imm[`BUS_ADDR_WIDTH-1:0];
    wire [`REG_DATA_WIDTH-1:0] wait_rs1_rdata_exu_fast =
        wait_rs1_rdata_fast;
    wire [`REG_DATA_WIDTH-1:0] wait_rs2_rdata_fast =
        stage3_wait_rs2_commit_now ? commit_reg_wdata_i : wait_rs2_rdata;
    wire [`REG_DATA_WIDTH-1:0] wait_rs2_rdata_exu_fast =
        wait_rs2_rdata_fast;

    wire wait_ready = wait_valid_live && wait_rs1_ready_fast && wait_rs2_ready_fast;
    // 带寄存配置使用与 ID 级指令对齐的相等比较结果和有效位，直连配置没有该寄存器，
    // 因而直接将活动 IF 响应与等待目的寄存器比较
    wire current_wait_rs1_match =
        (PIPELINE_STAGES == 3) ?
            (reg1_raddr_i == wait_reg_waddr) :
            current_wait_rs1_match_q;
    wire current_wait_rs2_match =
        (PIPELINE_STAGES == 3) ?
            (reg2_raddr_i == wait_reg_waddr) :
            current_wait_rs2_match_q;
    wire current_wait_rd_match =
        (PIPELINE_STAGES == 3) ?
            (reg_waddr_i == wait_reg_waddr) :
            current_wait_rd_match_q;
    wire current_rs1_dep_wait_queue = wait_valid_live && wait_reg_we && rs1_re_i &&
                                      current_wait_rs1_match;
    wire current_rs2_dep_wait_queue = wait_valid_live && wait_reg_we && rs2_re_i &&
                                      current_wait_rs2_match;
    wire current_dep_wait_queue = current_rs1_dep_wait_queue || current_rs2_dep_wait_queue;
    wire current_waw_wait_queue = wait_valid_live && wait_reg_we && reg_we_i &&
                                  current_wait_rd_match;
    wire wait_struct_blocked = wait_ready && wait_reg_we && hdu_fifo_full;
    wire issue_wait_pre = wait_ready && !wait_struct_blocked;
    wire current_rs1_dep_blocked = hdu_rs1_dep_blocked;
    wire current_rs2_dep_blocked = hdu_rs2_dep_blocked;
    // HDU 汇总 RAW 输出会向两个操作数条件加入 current_inst_valid
    // 下游使用点已经由 current_inst_valid 或 current_queueable 限定，因此保留较早的操作数结果，避免重复加入有效位
    wire current_raw_blocked = current_rs1_dep_blocked ||
                               current_rs2_dep_blocked;
    wire current_waw_blocked = hdu_waw_blocked;
    wire current_full_barrier = (current_grp == `DECINFO_GRP_SYS) ||
                                illegal_inst_i;
    wire current_struct_blocked = hdu_struct_hazard;
    wire current_nonraw_blocked = current_waw_blocked ||
                                  current_struct_blocked ||
                                  hdu_barrier_hazard;
    // 紧凑默认配置只使用一个等待槽并按顺序发射，从而减少状态和比较器数量
    // 性能配置保留等待槽绕行和同拍结果来源旁路功能
    wire wait_blocks_current_order = 1'b0;
    wire current_bjp_can_pass_wait =
        (PIPELINE_STAGES != 3) &&
        wait_valid_live && !wait_ready && current_bjp_cond_compare &&
        !current_bjp_backward &&
        !current_dep_wait_queue && !current_waw_wait_queue;
    wire current_blocked_by_wait = wait_valid_live && !wait_ready &&
                                   (wait_blocks_current_order || current_is_barrier ||
                                    current_dep_wait_queue || current_waw_wait_queue) &&
                                   !current_bjp_can_pass_wait;
    wire current_can_ooo_issue =
        ((!current_is_barrier && !wait_blocks_current_order) ||
         current_bjp_can_pass_wait) &&
        !current_dep_wait_queue &&
        !current_waw_wait_queue;
    wire current_issue_window =
        (!wait_valid_live || current_can_ooo_issue) &&
        !current_blocked_by_wait;
    wire current_can_issue_if_raw_ready =
        current_inst_valid && !current_nonraw_blocked &&
        current_issue_window;
    wire issue_current_if_raw_ready =
        !issue_wait_pre && current_can_issue_if_raw_ready;
    wire issue_current_pre = !current_raw_blocked &&
                             issue_current_if_raw_ready;
    wire issue_valid_pre = issue_wait_pre || issue_current_pre;
    wire issue_from_wait = issue_wait_pre;
    wire issue_from_current = issue_current_pre;
    wire wait_slot_available = !wait_valid_live || issue_wait_pre;
    // 条件分支可以绕过更早但被阻塞的等待槽指令
    // preserve_wait_on_flush 寄存等待槽的保留条件
    // 因此跳转地址修正或刷新信号在当前周期到达时，不会直接驱动全部等待槽寄存器
    // issue_current_bjp_over_wait_early 不使用当前跳转地址修正，已寄存的保留条件会与下一拍采样的跳转事件配合
    // 因此刷新周期出现的错误路径分支不会在下一拍留在等待槽中
    wire preserve_wait_payload =
        preserve_wait_on_flush && !dispatch_flush_event_q && wait_valid_live;
    wire current_queueable = current_inst_valid &&
                             !current_is_barrier &&
                             !current_waw_blocked &&
                             !current_struct_blocked;
    // 四级流水配置按顺序处理仍在执行的 commit_id，相关指令会使 ID 级 stall
    // ALU、LSU 和 MUL 的完成编号、数据和有效位到达发射级后，相关指令仍可通过 EXU 本地旁路发射
    wire current_capture_window =
        (PIPELINE_STAGES == 4) ? 1'b0 :
        (wait_slot_available &&
         !preserve_wait_payload &&
         current_queueable);
    wire capture_current_if_raw_ready =
        current_capture_window && issue_wait_pre &&
        current_dep_wait_queue;
    wire capture_current_pre = current_capture_window &&
                               (current_raw_blocked ||
                                (issue_wait_pre && current_dep_wait_queue));
    // RAW 未满足的指令只能进入捕获窗口，RAW 已满足的指令使用独立计算的发射或捕获条件
    // queue_stall 先按 RAW 状态分开计算，避免发射和捕获条件在同一条控制路径上重复判断
    // 该改写不改变发射和捕获的有效条件，也不改变寄存器之间的可见时刻
    wire queue_stall_if_raw_blocked =
        current_inst_valid && !current_capture_window;
    wire queue_stall_if_raw_ready =
        current_inst_valid && !issue_current_if_raw_ready &&
        !capture_current_if_raw_ready;
    wire queue_stall = current_raw_blocked ?
                       queue_stall_if_raw_blocked :
                       queue_stall_if_raw_ready;
    wire dispatch_wait_update_blocked = stall_flag_i[`CU_STALL_DISPATCH] ||
                                        (queue_stall && !issue_wait_pre);
    wire wait_capture_update = !dispatch_wait_update_blocked &&
                               capture_current_pre;
    // 真实捕获会填充空槽，或替换当前周期已发射的等待指令
    // 因此目的寄存器在时钟沿后会随下一条 ID 级指令一同生效
    wire [`REG_ADDR_WIDTH-1:0] post_edge_wait_waddr =
        wait_capture_update ? reg_waddr_i : wait_reg_waddr;
    // P4/P5 的 ID 停顿恰好是 EX 停顿与本地 queue_stall 的或。
    // 这些 sidecar 寄存器只需该本地等价握手，避免 LSU 唤醒经 core_top
    // 和 ctrl 往返后再作为本地时钟使能。P3 仍保留其全局 ID 停顿，
    // 因为其 trap/IRS 保持语义不同。
    wire id_payload_advance =
        (PIPELINE_STAGES == 3) ? !stall_flag_i[`CU_STALL_ID] :
        !(stall_flag_i[`CU_STALL_DISPATCH] || queue_stall);
    // 只有 wait_valid 置位时等待槽内容才会被使用
    // 当前周期为空槽，或旧等待指令已经发射并释放槽时，可以预先写入等待槽寄存器
    // 每次真实捕获都位于该窗口内，因此 HDU 较晚给出的判断不驱动宽等待槽寄存器的时钟使能
    wire wait_payload_local_update =
        !wait_valid_live ||
        (issue_wait_pre &&
         !stall_flag_i[`CU_STALL_DISPATCH] &&
         !preserve_wait_payload);
    // 保留具名观察点以兼容既有仿真探针；下方功能接收使用化简后的等价条件
    wire dispatch_blocked = dispatch_wait_update_blocked ||
                            stall_flag_i[`CU_FLUSH];
    // issue_valid_pre 已经包含等待槽发射和当前发射，因此上方队列 stall 项不再参与最终控制
    // 等待槽发射由 !issue_wait_pre 屏蔽，当前发射同时要求 RAW 就绪和 issue_current_if_raw_ready
    // 高扇出接收位置只保留独立的全局发射 stall 条件，dispatch_blocked 只改写布尔表达式，不改变优先级和周期可见性
    // 没有发射寄存器时，请求有效和请求接收必须分离
    // 直连 EXU 请求在结果来源产生背压时保持有效，记分牌分配和请求接收状态只在真正接收时更新
    // 全局 stall 可能让已经接收的 IF 指令继续保持可见，因此各类指令需要保存“已接收”状态
    // 这样 ALU、分支和 CSR 操作不会重复分配或重复执行跳转修正，等待槽发射也不会改变当前 IF 请求状态
    wire stage3_issue_consumed_q;
    wire stage3_issue_available =
        (PIPELINE_STAGES != 3) ||
        issue_from_wait ||
        !stage3_issue_consumed_q;
    wire stage3_request_valid =
        issue_valid_pre && stage3_issue_available;
    // 该条件表示 HDU 和流水寄存器在不考虑异常接管时本可接收当前指令
    // P5 的异常待处理信号必须在当前周期阻止记分牌分配，但不应决定
    // dispatch_pipe 中大数据寄存器是否更新，无效位会将该周期数据作为气泡处理
    // 其他配置的 p5_retire_issue_hold 恒为零，因此两项条件完全相同
    wire issue_hdu_accept_pre_retire =
        stage3_request_valid &&
        !stall_flag_i[`CU_STALL_DISPATCH];
    wire issue_hdu_accept =
        issue_hdu_accept_pre_retire &&
        !p5_retire_issue_hold;
    wire wait_data_capture_pre = wait_slot_available &&
                                 !preserve_wait_payload &&
                                 current_queueable;
    wire wait_data_capture_update = !stall_flag_i[`CU_STALL_DISPATCH] &&
                                    wait_data_capture_pre;
    wire issue_accept = issue_hdu_accept && !stall_flag_i[`CU_FLUSH];
    // 该分支绕过等待槽的已接收标志只在下一周期使用，并取自较早的发射接收结果
    // 当前周期的跳转修正与下方时钟沿前快照独立记录，因此不会产生错误的保留决定
    wire issue_current_bjp_over_wait_early =
        issue_hdu_accept && issue_from_current && current_bjp_can_pass_wait;

    // P3 发射已消费标志只记录当前动作是否已处理，避免将完成信号直接反馈到宽指令寄存器
    generate
        if (PIPELINE_STAGES == 3) begin : gen_stage3_issue_token
            reg stage3_issue_consumed_r;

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
    wire dispatch_pipe_data_advance =
        issue_hdu_accept_pre_retire && !stall_flag_i[`CU_FLUSH];
    wire [`CU_BUS_WIDTH-1:0] dispatch_pipe_stall_flag =
        dispatch_pipe_data_advance ?
        (stall_flag_i & ~CU_STALL_ID_MASK) : stall_flag_i;

    wire [`BUS_ADDR_WIDTH-1:0] current_rs1_mem_addr_data =
        current_rs1_agu_forward_candidate ?
            agu_forward_data[hdu_rs1_dep_id] :
        rs1_rdata_i[`BUS_ADDR_WIDTH-1:0];
    wire [`REG_DATA_WIDTH-1:0] current_rs1_capture_data = rs1_rdata_i;
    wire [`REG_DATA_WIDTH-1:0] current_rs2_capture_data = rs2_rdata_i;
    wire current_rs1_dep_issue_wait = issue_wait_pre && current_rs1_dep_wait_queue;
    wire current_rs2_dep_issue_wait = issue_wait_pre && current_rs2_dep_wait_queue;
    wire current_rs1_alu_pass_dep = hdu_rs1_dep_valid && !current_rs1_dep_blocked;
    wire current_rs2_alu_pass_dep = hdu_rs2_dep_valid && !current_rs2_dep_blocked;
    wire current_rs1_bypass_dep_capture =
        capture_current_pre && current_rs1_alu_pass_dep;
    wire current_rs2_bypass_dep_capture =
        capture_current_pre && current_rs2_alu_pass_dep;
    wire current_rs1_capture_dep_valid =
        current_rs1_dep_issue_wait ||
        current_rs1_dep_blocked ||
        current_rs1_bypass_dep_capture;
    wire current_rs2_capture_dep_valid =
        current_rs2_dep_issue_wait ||
        current_rs2_dep_blocked ||
        current_rs2_bypass_dep_capture;
    wire [`COMMIT_ID_WIDTH-1:0] current_rs1_capture_dep_id =
        current_rs1_dep_issue_wait ? hdu_long_inst_id : hdu_rs1_dep_id;
    wire [`COMMIT_ID_WIDTH-1:0] current_rs2_capture_dep_id =
        current_rs2_dep_issue_wait ? hdu_long_inst_id : hdu_rs2_dep_id;
    // 变延迟读可能在相关指令进入等待槽的时钟沿完成，HDU 在该沿保留 LSU 依赖
    // 因此直接使用已经提交的架构值，不保存可能过期的寄存器堆数据
    // 排除当前时钟沿分配的较早等待指令依赖，因为相同的两位提交编号不代表同一结果来源
    wire current_rs1_commit_wakeup =
        !current_rs1_dep_issue_wait && hdu_rs1_dep_valid &&
        commit_wait_wakeup && (hdu_rs1_dep_id == commit_id_i) &&
        (reg1_raddr_i != `ZeroReg) &&
        (commit_reg_waddr_i == reg1_raddr_i);
    wire current_rs2_commit_wakeup =
        !current_rs2_dep_issue_wait && hdu_rs2_dep_valid &&
        commit_wait_wakeup && (hdu_rs2_dep_id == commit_id_i) &&
        (reg2_raddr_i != `ZeroReg) &&
        (commit_reg_waddr_i == reg2_raddr_i);
    // 每次真实捕获中，阻塞和可旁路是有效 HDU 依赖的互斥分类
    // 就绪条件可以简化为“无依赖”或“依赖较早等待指令”，从而避免较晚的捕获和阻塞结果重新汇合
    wire current_rs1_capture_ready =
        !current_rs1_dep_issue_wait &&
        (!hdu_rs1_dep_valid || current_rs1_commit_wakeup);
    wire current_rs2_capture_ready =
        !current_rs2_dep_issue_wait &&
        (!hdu_rs2_dep_valid || current_rs2_commit_wakeup);
    wire [`REG_DATA_WIDTH-1:0] current_rs1_wait_capture_data =
        current_rs1_commit_wakeup ? commit_reg_wdata_i :
                                    current_rs1_capture_data;
    wire [`REG_DATA_WIDTH-1:0] current_rs2_wait_capture_data =
        current_rs2_commit_wakeup ? commit_reg_wdata_i :
                                    current_rs2_capture_data;

    // 热缓存的有效位、标签比较和旁路只在功能启用时生成，普通发射路径保持原有资源规模
    generate
        if (ENABLE_LSU_HOT_CACHE) begin : gen_dispatch_lsu_hot_cache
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

            reg [HOT_CACHE_SETS-1:0] hot_valid0;
            reg [HOT_CACHE_SETS-1:0] hot_valid1;
            (* ram_style = "distributed" *)
            reg [HOT_CACHE_TAG_WIDTH-1:0] hot_tag0 [0:HOT_CACHE_SETS-1];
            (* ram_style = "distributed" *)
            reg [HOT_CACHE_TAG_WIDTH-1:0] hot_tag1 [0:HOT_CACHE_SETS-1];

            localparam int HOT_META_LANES = 4;
            localparam int HOT_META_LIVE_STORE_LANE = 0;
            localparam int HOT_META_QUEUED_STORE_LANE = 1;
            localparam int HOT_META_SPLIT_STORE_LANE = 2;
            localparam int HOT_META_FILL_LANE = 3;
            wire [HOT_META_LANES-1:0] meta_event_valid = {
                lsu_hot_cache_meta_fill_valid_i,
                lsu_hot_cache_meta_split_store_valid_i,
                lsu_hot_cache_meta_queued_store_valid_i,
                lsu_hot_cache_meta_live_store_valid_i
            };
            // Only the fill event and the pre-handshake store notice can
            // cancel a pipe hot lookup.  Confirmed store events remain in
            // meta_event_valid for directory/data updates, but no longer
            // feed this timing-sensitive cancellation cone.
            wire [HOT_META_LANES-1:0] meta_collision_valid = {
                lsu_hot_cache_meta_fill_valid_i,
                1'b0,
                1'b0,
                lsu_hot_cache_meta_store_pending_valid_i
            };
            // 性能配置在热缓存地址、标签或失效状态变化时生成一次紧凑写入请求，选择过程完全在发射模块内完成
            // 写入请求只携带热缓存索引、标签和有效状态，避免完整 LSU 地址参与待处理更新事件寄存器的更新
            wire [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] compact_meta_hot_beat =
                lsu_hot_cache_meta_live_store_valid_i ?
                    lsu_hot_cache_meta_live_store_beat_i :
                lsu_hot_cache_meta_queued_store_valid_i ?
                    lsu_hot_cache_meta_queued_store_beat_i :
                lsu_hot_cache_meta_split_store_valid_i ?
                    lsu_hot_cache_meta_split_store_beat_i :
                lsu_hot_cache_meta_fill_valid_i ?
                    lsu_hot_cache_meta_fill_beat_i :
                {HOT_CACHE_OFFSET_BEAT_WIDTH{1'b0}};
            wire compact_meta_hot_valid = |meta_event_valid;
            wire [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] meta_hot_beat =
                ((PIPELINE_STAGES == 5) && ENABLE_BPU_ENHANCED) ?
                compact_meta_hot_beat :
                lsu_hot_cache_meta_addr_i[
                    `DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
            wire meta_hot_event_valid =
                ((PIPELINE_STAGES == 5) && ENABLE_BPU_ENHANCED) ?
                compact_meta_hot_valid : lsu_hot_cache_meta_valid_i;
            wire meta_hot_event_full_clear =
                lsu_hot_cache_meta_clear_i && !meta_hot_event_valid;
            wire [HOT_CACHE_IDX_WIDTH-1:0] meta_hot_idx;
            wire [HOT_CACHE_TAG_WIDTH-1:0] meta_hot_tag;
            wire [HOT_META_LANES-1:0][HOT_CACHE_IDX_WIDTH-1:0]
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
            reg hot_meta_event_valid_q;
            reg hot_meta_event_clear_q;
            reg hot_meta_event_full_q;
            reg [HOT_CACHE_IDX_WIDTH-1:0] hot_meta_event_idx_q;
            reg [HOT_CACHE_TAG_WIDTH-1:0] hot_meta_event_tag_q;
            reg hot_meta_event_way_q;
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
            wire [`REG_DATA_WIDTH-1:0] current_hot_i_imm =
                {{(`REG_DATA_WIDTH-12){inst_i[31]}}, inst_i[31:20]};
            wire [`DTCM_ADDR_WIDTH-1:0] current_hot_base_offset =
                rs1_raw_rdata_i[`DTCM_ADDR_WIDTH-1:0];
            wire [`DTCM_ADDR_WIDTH-1:0] current_hot_offset =
                current_hot_base_offset +
                current_hot_i_imm[`DTCM_ADDR_WIDTH-1:0];
            wire current_hot_offset_wrap =
                current_hot_i_imm[`REG_DATA_WIDTH-1] ?
                    (current_hot_offset > current_hot_base_offset) :
                    (current_hot_offset < current_hot_base_offset);
            wire current_hot_cacheable =
                !current_hot_offset_wrap &&
                (rs1_raw_rdata_i[
                    `BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                 HOT_CACHE_DTCM_TAG);
            wire [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] current_hot_beat =
                current_hot_offset[
                    `DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
            wire [HOT_CACHE_IDX_WIDTH-1:0] current_hot_idx;
            wire [HOT_CACHE_TAG_WIDTH-1:0] current_hot_tag;

            if (HOT_CACHE_INDEX_BITS == 0) begin : gen_current_hot_single_entry_index
                assign current_hot_idx = {HOT_CACHE_IDX_WIDTH{1'b0}};
                assign current_hot_tag = current_hot_beat;
            end else begin : gen_current_hot_multi_entry_index
                assign current_hot_idx = current_hot_beat[HOT_CACHE_INDEX_BITS-1:0];
                assign current_hot_tag =
                    current_hot_beat[HOT_CACHE_OFFSET_BEAT_WIDTH-1:HOT_CACHE_INDEX_BITS];
            end

            wire current_hot_match0;
            wire current_hot_match1;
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
            wire current_hot_match = current_hot_match0 || current_hot_match1;
            wire current_hot_way = current_hot_match1 && !current_hot_match0;

            wire current_hot_misaligned_load =
                (dec_info_bus_i[`DECINFO_MEM_LW] &&
                 (current_hot_offset[1:0] != 2'b00)) ||
                ((dec_info_bus_i[`DECINFO_MEM_LH] ||
                  dec_info_bus_i[`DECINFO_MEM_LHU]) &&
                 current_hot_offset[0]) ||
                (ENABLE_RV64 && dec_info_bus_i[`DECINFO_MEM_LWU] &&
                 (current_hot_offset[1:0] != 2'b00)) ||
                (ENABLE_RV64 && dec_info_bus_i[`DECINFO_MEM_LD] &&
                 (current_hot_offset[2:0] != 3'b000));
            wire current_hot_load_candidate =
                current_is_load &&
                !current_hot_misaligned_load &&
                !(ENABLE_A && dec_info_bus_i[`DECINFO_MEM_AMO]);

            // GPR 读值依次选择 x0、当前周期 WBU 写回数据和原始 RAM 字
            // WBU 数据来源选择器如果位于地址加法器和热缓存标签查询之前会延长控制路径
    // 本块先独立检查每路已寄存 WBU 写回数据，再根据三个单比特查询结果选择来源
            wire [7:0] commit_src_hot_load_candidate;
            wire [7:0] commit_src_hot_hit_candidate;
            wire [7:0] commit_src_hot_way_candidate;
            wire [HOT_META_LANES-1:0][7:0]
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
                wire [`REG_DATA_WIDTH-1:0] commit_src_wdata =
                    commit_reg_wdata_candidates_i[commit_hot_src];
                // 该查询只有在对齐的普通加载指令下才会使用，因此地址立即数固定取译码指令的 I 型立即数字段
                // 直接在本地提取该字段，可以避免通用多格式立即数译码同时驱动所有并行 WBU 来源查询
                wire [`REG_DATA_WIDTH-1:0] commit_hot_i_imm =
                    {{(`REG_DATA_WIDTH-12){inst_i[31]}}, inst_i[31:20]};
                wire [`DTCM_ADDR_WIDTH-1:0] commit_hot_base_offset =
                    commit_src_wdata[`DTCM_ADDR_WIDTH-1:0];
                wire [`DTCM_ADDR_WIDTH-1:0] commit_hot_offset =
                    commit_hot_base_offset +
                    commit_hot_i_imm[`DTCM_ADDR_WIDTH-1:0];
                wire commit_hot_offset_wrap =
                    commit_hot_i_imm[`REG_DATA_WIDTH-1] ?
                        (commit_hot_offset > commit_hot_base_offset) :
                        (commit_hot_offset < commit_hot_base_offset);
                wire commit_hot_cacheable =
                    !commit_hot_offset_wrap &&
                    (commit_src_wdata[
                        `BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                     HOT_CACHE_DTCM_TAG);
                wire [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] commit_hot_beat =
                    commit_hot_offset[
                        `DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
                wire [HOT_CACHE_IDX_WIDTH-1:0] commit_hot_idx;
                wire [HOT_CACHE_TAG_WIDTH-1:0] commit_hot_tag;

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

                wire commit_hot_match0;
                wire commit_hot_match1;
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
                wire commit_hot_match =
                    commit_hot_match0 || commit_hot_match1;
                wire commit_hot_misaligned_load =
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

            wire commit_hot_load_candidate =
                commit_src_hot_load_candidate[commit_reg_wdata_src_sel_i];
            wire commit_hot_load_hit_candidate =
                commit_src_hot_hit_candidate[commit_reg_wdata_src_sel_i];
            wire commit_hot_way =
                commit_src_hot_way_candidate[commit_reg_wdata_src_sel_i];
            wire [HOT_META_LANES-1:0] commit_hot_idx_match;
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
            wire [AGU_FORWARD_DEPTH-1:0] current_fwd_hot_load_candidate;
            wire [AGU_FORWARD_DEPTH-1:0] current_fwd_hot_hit_candidate;
            wire [AGU_FORWARD_DEPTH-1:0] current_fwd_hot_way_candidate;
            wire [HOT_META_LANES-1:0][AGU_FORWARD_DEPTH-1:0]
                current_fwd_hot_idx_match;
            wire [AGU_FORWARD_DEPTH-1:0] wait_fwd_hot_load_candidate;
            wire [AGU_FORWARD_DEPTH-1:0] wait_fwd_hot_hit_candidate;
            wire [AGU_FORWARD_DEPTH-1:0] wait_fwd_hot_way_candidate;
            wire [HOT_META_LANES-1:0][AGU_FORWARD_DEPTH-1:0]
                wait_fwd_hot_idx_match;
            // 转发侧以源操作数为单位并行查询热缓存，避免串行选择后再访问标签
            for (genvar hot_fwd_id = 0;
                 hot_fwd_id < AGU_FORWARD_DEPTH;
                 hot_fwd_id = hot_fwd_id + 1) begin : gen_current_fwd_hot_lookup
                wire [`REG_DATA_WIDTH-1:0] current_fwd_hot_i_imm =
                    {{(`REG_DATA_WIDTH-12){inst_i[31]}}, inst_i[31:20]};
                wire [`DTCM_ADDR_WIDTH-1:0] fwd_hot_base_offset =
                    agu_forward_data[hot_fwd_id][`DTCM_ADDR_WIDTH-1:0];
                wire [`DTCM_ADDR_WIDTH-1:0] fwd_hot_offset =
                    fwd_hot_base_offset +
                    current_fwd_hot_i_imm[`DTCM_ADDR_WIDTH-1:0];
                wire fwd_hot_offset_wrap =
                    current_fwd_hot_i_imm[`REG_DATA_WIDTH-1] ?
                        (fwd_hot_offset > fwd_hot_base_offset) :
                        (fwd_hot_offset < fwd_hot_base_offset);
                wire fwd_hot_cacheable =
                    !fwd_hot_offset_wrap &&
                    (agu_forward_data[hot_fwd_id][
                        `BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                     HOT_CACHE_DTCM_TAG);
                wire [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] fwd_hot_beat =
                    fwd_hot_offset[
                        `DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
                wire [HOT_CACHE_IDX_WIDTH-1:0] fwd_hot_idx;
                wire [HOT_CACHE_TAG_WIDTH-1:0] fwd_hot_tag;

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

                (* ram_style = "distributed" *)
                reg [HOT_CACHE_TAG_WIDTH-1:0]
                    fwd_hot_tag0 [0:HOT_CACHE_SETS-1];
                (* ram_style = "distributed" *)
                reg [HOT_CACHE_TAG_WIDTH-1:0]
                    fwd_hot_tag1 [0:HOT_CACHE_SETS-1];

                wire fwd_hot_match0;
                wire fwd_hot_match1;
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
                wire fwd_hot_match = fwd_hot_match0 || fwd_hot_match1;
                wire fwd_hot_misaligned_load =
                    (dec_info_bus_i[`DECINFO_MEM_LW] &&
                     (fwd_hot_offset[1:0] != 2'b00)) ||
                    ((dec_info_bus_i[`DECINFO_MEM_LH] ||
                      dec_info_bus_i[`DECINFO_MEM_LHU]) &&
                     fwd_hot_offset[0]) ||
                    (ENABLE_RV64 && dec_info_bus_i[`DECINFO_MEM_LWU] &&
                     (fwd_hot_offset[1:0] != 2'b00)) ||
                    (ENABLE_RV64 && dec_info_bus_i[`DECINFO_MEM_LD] &&
                     (fwd_hot_offset[2:0] != 3'b000));
                wire fwd_hot_load_candidate =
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
                wire [`REG_DATA_WIDTH-1:0] wait_fwd_hot_i_imm =
                    {{(`REG_DATA_WIDTH-12){wait_inst[31]}}, wait_inst[31:20]};
                wire [`DTCM_ADDR_WIDTH-1:0] wait_fwd_hot_base_offset =
                    agu_forward_data[hot_fwd_id][`DTCM_ADDR_WIDTH-1:0];
                wire [`DTCM_ADDR_WIDTH-1:0] wait_fwd_hot_offset =
                    wait_fwd_hot_base_offset +
                    wait_fwd_hot_i_imm[`DTCM_ADDR_WIDTH-1:0];
                wire wait_fwd_hot_offset_wrap =
                    wait_fwd_hot_i_imm[`REG_DATA_WIDTH-1] ?
                        (wait_fwd_hot_offset > wait_fwd_hot_base_offset) :
                        (wait_fwd_hot_offset < wait_fwd_hot_base_offset);
                wire wait_fwd_hot_cacheable =
                    !wait_fwd_hot_offset_wrap &&
                    (agu_forward_data[hot_fwd_id][
                        `BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                     HOT_CACHE_DTCM_TAG);
                wire [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] wait_fwd_hot_beat =
                    wait_fwd_hot_offset[
                        `DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
                wire [HOT_CACHE_IDX_WIDTH-1:0] wait_fwd_hot_idx;
                wire [HOT_CACHE_TAG_WIDTH-1:0] wait_fwd_hot_tag;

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

                wire wait_fwd_hot_match0;
                wire wait_fwd_hot_match1;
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
                wire wait_fwd_hot_match =
                    wait_fwd_hot_match0 || wait_fwd_hot_match1;
                wire wait_fwd_hot_misaligned_load =
                    (wait_dec_info_bus[`DECINFO_MEM_LW] &&
                     (wait_fwd_hot_offset[1:0] != 2'b00)) ||
                    ((wait_dec_info_bus[`DECINFO_MEM_LH] ||
                      wait_dec_info_bus[`DECINFO_MEM_LHU]) &&
                     wait_fwd_hot_offset[0]) ||
                    (ENABLE_RV64 && wait_dec_info_bus[`DECINFO_MEM_LWU] &&
                     (wait_fwd_hot_offset[1:0] != 2'b00)) ||
                    (ENABLE_RV64 && wait_dec_info_bus[`DECINFO_MEM_LD] &&
                     (wait_fwd_hot_offset[2:0] != 3'b000));
                wire wait_fwd_hot_load_eligible =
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
            wire wait_hot_base_ready =
                wait_rs1_ready;
            wire [`REG_DATA_WIDTH-1:0] wait_hot_i_imm =
                {{(`REG_DATA_WIDTH-12){wait_inst[31]}}, wait_inst[31:20]};
            wire [`BUS_ADDR_WIDTH-1:0] wait_hot_base =
                wait_rs1_rdata[`BUS_ADDR_WIDTH-1:0];
            wire [`DTCM_ADDR_WIDTH-1:0] wait_hot_base_offset =
                wait_hot_base[`DTCM_ADDR_WIDTH-1:0];
            wire [`DTCM_ADDR_WIDTH-1:0] wait_hot_offset =
                wait_hot_base_offset +
                wait_hot_i_imm[`DTCM_ADDR_WIDTH-1:0];
            wire wait_hot_offset_wrap =
                wait_hot_i_imm[`REG_DATA_WIDTH-1] ?
                    (wait_hot_offset > wait_hot_base_offset) :
                    (wait_hot_offset < wait_hot_base_offset);
            wire wait_hot_cacheable =
                wait_hot_base_ready && !wait_hot_offset_wrap &&
                (wait_hot_base[`BUS_ADDR_WIDTH-1:`DTCM_ADDR_WIDTH] ==
                 HOT_CACHE_DTCM_TAG);
            wire [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] wait_hot_beat =
                wait_hot_offset[`DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
            wire [HOT_CACHE_IDX_WIDTH-1:0] wait_hot_idx;
            wire [HOT_CACHE_TAG_WIDTH-1:0] wait_hot_tag;

            if (HOT_CACHE_INDEX_BITS == 0) begin : gen_wait_hot_single_entry_index
                assign wait_hot_idx = {HOT_CACHE_IDX_WIDTH{1'b0}};
                assign wait_hot_tag = wait_hot_beat;
            end else begin : gen_wait_hot_multi_entry_index
                assign wait_hot_idx = wait_hot_beat[HOT_CACHE_INDEX_BITS-1:0];
                assign wait_hot_tag =
                    wait_hot_beat[HOT_CACHE_OFFSET_BEAT_WIDTH-1:HOT_CACHE_INDEX_BITS];
            end

            wire wait_hot_match0;
            wire wait_hot_match1;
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
            wire wait_hot_match = wait_hot_match0 || wait_hot_match1;
            wire wait_hot_way = wait_hot_match1 && !wait_hot_match0;
            wire wait_hot_misaligned =
                (wait_dec_info_bus[`DECINFO_MEM_LW] &&
                 (wait_hot_offset[1:0] != 2'b00)) ||
                ((wait_dec_info_bus[`DECINFO_MEM_LH] ||
                  wait_dec_info_bus[`DECINFO_MEM_LHU]) &&
                 wait_hot_offset[0]) ||
                (ENABLE_RV64 && wait_dec_info_bus[`DECINFO_MEM_LWU] &&
                 (wait_hot_offset[1:0] != 2'b00)) ||
                (ENABLE_RV64 && wait_dec_info_bus[`DECINFO_MEM_LD] &&
                 (wait_hot_offset[2:0] != 3'b000));
            wire wait_hot_load_candidate =
                wait_is_load &&
                !wait_hot_misaligned &&
                !(ENABLE_A && wait_dec_info_bus[`DECINFO_MEM_AMO]);
            wire wait_hot_fwd_selected = wait_rs1_agu_bypass_hold_now;
            wire wait_hot_load_candidate_selected =
                wait_hot_fwd_selected ?
                    wait_fwd_hot_load_candidate[wait_rs1_dep_id] :
                    wait_hot_load_candidate;
            wire wait_hot_hit_candidate =
                wait_hot_fwd_selected ?
                    wait_fwd_hot_hit_candidate[wait_rs1_dep_id] :
                    (wait_hot_load_candidate && wait_hot_match);
            wire wait_hot_way_candidate =
                wait_hot_fwd_selected ?
                    wait_fwd_hot_way_candidate[wait_rs1_dep_id] :
                    wait_hot_way;
            wire current_rf_hot_load_hit_candidate =
                current_hot_load_candidate &&
                current_hot_match;
            wire current_gpr_hot_load_candidate =
                current_gpr_write_through ?
                    commit_hot_load_candidate :
                    (current_gpr_raw_selected && current_hot_load_candidate);
            wire current_gpr_hot_load_hit_candidate =
                current_gpr_write_through ?
                    commit_hot_load_hit_candidate :
                    (current_gpr_raw_selected &&
                     current_rf_hot_load_hit_candidate);
            wire current_gpr_hot_way_candidate =
                current_gpr_write_through ?
                    commit_hot_way : current_hot_way;
            wire [HOT_META_LANES-1:0] current_gpr_hot_idx_match;
            for (genvar meta_lane = 0;
                 meta_lane < HOT_META_LANES;
                 meta_lane++) begin : gen_current_gpr_meta_collision_match
                assign current_gpr_hot_idx_match[meta_lane] =
                    current_gpr_write_through ?
                        commit_hot_idx_match[meta_lane] :
                        (current_hot_load_candidate &&
                         (meta_collision_idx[meta_lane] == current_hot_idx));
            end
            wire current_hot_load_candidate_selected =
                current_rs1_agu_forward_candidate ?
                    current_fwd_hot_load_candidate[hdu_rs1_dep_id] :
                    current_gpr_hot_load_candidate;
            wire current_hot_load_hit_candidate =
                current_rs1_agu_forward_candidate ?
                    current_fwd_hot_hit_candidate[hdu_rs1_dep_id] :
                    current_gpr_hot_load_hit_candidate;
            wire current_hot_way_candidate =
                current_rs1_agu_forward_candidate ?
                    current_fwd_hot_way_candidate[hdu_rs1_dep_id] :
                    current_gpr_hot_way_candidate;
            wire [HOT_META_LANES-1:0]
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
            wire [HOT_CACHE_OFFSET_BEAT_WIDTH-1:0] pipe_hot_beat =
                mem_addr_o[`DTCM_ADDR_WIDTH-1:HOT_CACHE_BYTE_BITS];
            wire [HOT_CACHE_IDX_WIDTH-1:0] pipe_hot_idx;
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
            wire current_raw_hot_selected =
                !issue_from_wait &&
                !current_rs1_agu_forward_candidate &&
                current_gpr_raw_selected;
            assign issue_lsu_hot_raw_hit =
                current_raw_hot_selected &&
                current_hot_load_candidate && current_hot_match;
            assign issue_lsu_hot_raw_way =
                issue_lsu_hot_raw_hit && current_hot_way;

            wire current_nonraw_gpr_hot_hit =
                current_gpr_write_through &&
                commit_hot_load_hit_candidate;
            wire current_nonraw_gpr_hot_way =
                current_nonraw_gpr_hot_hit && commit_hot_way;
            wire current_nonraw_hot_hit =
                current_rs1_agu_forward_candidate ?
                    current_fwd_hot_hit_candidate[hdu_rs1_dep_id] :
                    current_nonraw_gpr_hot_hit;
            wire current_nonraw_hot_way =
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
            wire pipe_payload_update =
                !dispatch_pipe_stall_flag[`CU_STALL_DISPATCH];
            wire [HOT_META_LANES-1:0]
                wait_hot_idx_match_selected;
            wire [HOT_META_LANES-1:0] incoming_hot_idx_match;
            wire [HOT_META_LANES-1:0] pipe_hot_idx_match;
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
            wire raw_hot_meta_full_clear = meta_hot_event_full_clear;
            reg pipe_hot_meta_conflict_q;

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
            wire pipe_lsu_hot_cache_load_hit =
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
    wire issue_inst_valid =
        (PIPELINE_STAGES == 3) ? stage3_request_valid : issue_hdu_accept;
    wire [`DECINFO_WIDTH-1:0] issue_dec_info_bus =
        issue_from_wait ? wait_dec_info_bus : dec_info_bus_i;
    wire [`REG_DATA_WIDTH-1:0] issue_dec_imm =
        issue_from_wait ? wait_dec_imm :
        dec_imm_i;
    wire [`INST_ADDR_WIDTH-1:0] issue_dec_pc =
        issue_from_wait ? wait_dec_pc :
        dec_pc_i;
    // 当前译码项和等待项各自计算 PC 相对目标地址，再选择本拍实际发射的结果
    // 这样结果选择信号不会穿过 32 位加法器；所有增强预测配置共享此结构
    wire [`INST_ADDR_WIDTH-1:0] current_bjp_addr_precomputed =
        dec_pc_i + dec_imm_i[`INST_ADDR_WIDTH-1:0];
    wire [`INST_ADDR_WIDTH-1:0] issue_bjp_addr_precomputed =
        issue_from_wait ? wait_bjp_addr_q :
        current_bjp_addr_precomputed;
    wire [`INST_DATA_WIDTH-1:0] issue_inst =
        issue_from_wait ? wait_inst :
        inst_i;
    wire issue_inst_len_2;

    // 启用 C 扩展时，等待槽保存指令长度
    // 固定宽度配置直接使用 32 位指令长度
    generate
        if (ENABLE_C) begin : gen_c_issue_len
            reg wait_inst_len_2;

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
    wire [`DECINFO_WIDTH-1:0] issue_data_dec_info_bus = issue_dec_info_bus;
    wire issue_group_alu = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_GRP_ALU] : current_group_alu;
    wire issue_group_bjp = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_GRP_BJP] : current_group_bjp;
    wire issue_group_muldiv = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_GRP_MULDIV] : current_group_muldiv;
    wire issue_group_csr = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_GRP_CSR] : current_group_csr;
    wire issue_group_mem = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_GRP_MEM] : current_group_mem;
    wire issue_group_sys = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_GRP_SYS] : current_group_sys;
    wire issue_is_mem_fast = issue_group_mem;
    wire issue_data_exu_local_op_pre =
        issue_group_alu || issue_group_bjp;

    // alu_result_sel[0] 是 P5 发射寄存器中的两个关键控制点
    // 原实现先选择当前项或等待项的完整译码，再从 39 位 ALU 控制字编码五位结果选择
    // 这里仅对最低位保留两份独立译码，最后根据 issue_from_wait 选择
    // 这样可以切断等待唤醒控制到完整编码器的串行逻辑路径，X/Z 选择值仍回退到原始已选择控制字的表达式
    wire logic_alu_result_sel_lsb =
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
    wire issue_alu_result_sel_lsb;

    generate
        if (PIPELINE_STAGES == 5) begin : gen_p5_parallel_alu_result_sel_lsb
            wire current_alu_add =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_ADD];
            wire current_alu_sub =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_SUB];
            wire current_alu_auipc =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_AUIPC];
            wire current_alu_sh1add =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_SH1ADD];
            wire current_alu_sh2add =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_SH2ADD];
            wire current_alu_sh3add =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_SH3ADD];
            wire current_alu_slt =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_SLT];
            wire current_alu_xor =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_XOR];
            wire current_alu_sra =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_SRA];
            wire current_alu_and =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_AND];
            wire current_alu_andn =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_ANDN];
            wire current_alu_max =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_MAX];
            wire current_alu_maxu =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_MAXU];
            wire current_alu_zext_h =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_ZEXT_H];
            wire current_alu_bext =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_BEXT];
            wire current_alu_binv =
                current_group_alu & dec_info_bus_i[`DECINFO_ALU_BINV];
            wire current_bjp_jump =
                current_group_bjp & dec_info_bus_i[`DECINFO_BJP_JUMP];
            wire current_bjp_beq =
                current_group_bjp & dec_info_bus_i[`DECINFO_BJP_BEQ];
            wire current_bjp_bne =
                current_group_bjp & dec_info_bus_i[`DECINFO_BJP_BNE];
            wire current_bjp_blt =
                current_group_bjp & dec_info_bus_i[`DECINFO_BJP_BLT];
            wire current_bjp_bge =
                current_group_bjp & dec_info_bus_i[`DECINFO_BJP_BGE];
            wire current_bjp_cond = current_group_bjp && !current_bjp_jump;
            wire current_bjp_eq_compare = current_bjp_cond &&
                (current_bjp_beq | current_bjp_bne);
            wire current_bjp_signed_compare = current_bjp_cond &&
                (current_bjp_blt | current_bjp_bge);

            wire wait_group_alu = wait_class_ctrl_q[WAIT_CTRL_GRP_ALU];
            wire wait_group_bjp = wait_class_ctrl_q[WAIT_CTRL_GRP_BJP];
            wire wait_alu_add =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_ADD];
            wire wait_alu_sub =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SUB];
            wire wait_alu_auipc =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_AUIPC];
            wire wait_alu_sh1add =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SH1ADD];
            wire wait_alu_sh2add =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SH2ADD];
            wire wait_alu_sh3add =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SH3ADD];
            wire wait_alu_slt =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SLT];
            wire wait_alu_xor =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_XOR];
            wire wait_alu_sra =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_SRA];
            wire wait_alu_and =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_AND];
            wire wait_alu_andn =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_ANDN];
            wire wait_alu_max =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_MAX];
            wire wait_alu_maxu =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_MAXU];
            wire wait_alu_zext_h =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_ZEXT_H];
            wire wait_alu_bext =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_BEXT];
            wire wait_alu_binv =
                wait_group_alu & wait_dec_info_bus[`DECINFO_ALU_BINV];
            wire wait_bjp_jump =
                wait_group_bjp & wait_dec_info_bus[`DECINFO_BJP_JUMP];
            wire wait_bjp_beq =
                wait_group_bjp & wait_dec_info_bus[`DECINFO_BJP_BEQ];
            wire wait_bjp_bne =
                wait_group_bjp & wait_dec_info_bus[`DECINFO_BJP_BNE];
            wire wait_bjp_blt =
                wait_group_bjp & wait_dec_info_bus[`DECINFO_BJP_BLT];
            wire wait_bjp_bge =
                wait_group_bjp & wait_dec_info_bus[`DECINFO_BJP_BGE];
            wire wait_bjp_cond = wait_group_bjp && !wait_bjp_jump;
            wire wait_bjp_eq_compare = wait_bjp_cond &&
                (wait_bjp_beq | wait_bjp_bne);
            wire wait_bjp_signed_compare = wait_bjp_cond &&
                (wait_bjp_blt | wait_bjp_bge);

            wire current_bjp_eq_compare_alu;
            wire current_bjp_signed_compare_alu;
            wire wait_bjp_eq_compare_alu;
            wire wait_bjp_signed_compare_alu;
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

            wire current_zbb_result_sel_lsb;
            wire wait_zbb_result_sel_lsb;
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

            wire current_alu_result_sel_lsb =
                current_alu_add | current_alu_sub | current_alu_auipc |
                current_bjp_jump |
                current_alu_sh1add | current_alu_sh2add | current_alu_sh3add |
                current_alu_slt | current_bjp_signed_compare_alu |
                current_alu_xor | current_alu_sra | current_alu_and |
                current_alu_andn | current_alu_max | current_alu_maxu |
                current_alu_zext_h | current_alu_bext | current_alu_binv |
                current_bjp_eq_compare_alu | current_zbb_result_sel_lsb;
            wire wait_alu_result_sel_lsb =
                wait_alu_add | wait_alu_sub | wait_alu_auipc |
                wait_bjp_jump |
                wait_alu_sh1add | wait_alu_sh2add | wait_alu_sh3add |
                wait_alu_slt | wait_bjp_signed_compare_alu |
                wait_alu_xor | wait_alu_sra | wait_alu_and |
                wait_alu_andn | wait_alu_max | wait_alu_maxu |
                wait_alu_zext_h | wait_alu_bext | wait_alu_binv |
                wait_bjp_eq_compare_alu | wait_zbb_result_sel_lsb;
            reg p5_issue_alu_result_sel_lsb;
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
    wire current_rs1_lsu_normal_bypass_now =
        !issue_from_wait && exu_lsu_normal_bypass_valid_q &&
        hdu_rs1_dep_valid &&
        (hdu_rs1_dep_id == exu_lsu_normal_bypass_commit_id_q) &&
        (hdu_bypass_src_op1 == `BYPASS_SRC_LSU);
    wire current_rs2_lsu_normal_bypass_now =
        !issue_from_wait && exu_lsu_normal_bypass_valid_q &&
        hdu_rs2_dep_valid &&
        (hdu_rs2_dep_id == exu_lsu_normal_bypass_commit_id_q) &&
        (hdu_bypass_src_op2 == `BYPASS_SRC_LSU);
    wire wait_rs1_lsu_normal_bypass_now =
        issue_from_wait && exu_lsu_normal_bypass_valid_q &&
        wait_rs1_lsu_issue_bypass_now &&
        (wait_rs1_dep_id == exu_lsu_normal_bypass_commit_id_q);
    wire wait_rs2_lsu_normal_bypass_now =
        issue_from_wait && exu_lsu_normal_bypass_valid_q &&
        wait_rs2_lsu_issue_bypass_now &&
        (wait_rs2_dep_id == exu_lsu_normal_bypass_commit_id_q);
    wire issue_rs1_lsu_normal_bypass =
        (PIPELINE_STAGES != 3) &&
        (current_rs1_lsu_normal_bypass_now || wait_rs1_lsu_normal_bypass_now);
    wire issue_rs2_lsu_normal_bypass =
        (PIPELINE_STAGES != 3) &&
        (current_rs2_lsu_normal_bypass_now || wait_rs2_lsu_normal_bypass_now);
    wire [`REG_DATA_WIDTH-1:0] issue_rs1_rdata_base =
        issue_from_wait ? (issue_data_exu_local_op_pre ? wait_rs1_rdata_exu_fast :
                           wait_rs1_rdata_fast) :
        current_rs1_capture_data;
    wire [`REG_DATA_WIDTH-1:0] issue_rs1_rdata =
        issue_rs1_lsu_normal_bypass ? exu_lsu_bypass_bank_data_i :
        issue_rs1_rdata_base;
    // 访存地址依赖保持到 GPR 或等待槽数值可用，LSU 结果旁路只服务 ALU、MUL 和条件分支接收端
    // 如果保留不可能使用的旁路选择器，读完成有效位会反向进入 AGU 的进位路径
    wire [`BUS_ADDR_WIDTH-1:0] issue_mem_rs1_rdata =
        (!issue_is_mem_fast && (PIPELINE_STAGES != 5)) ?
            {`BUS_ADDR_WIDTH{1'b0}} :
        issue_from_wait ? wait_rs1_rdata_mem_fast :
        current_rs1_mem_addr_data;
    wire [`BUS_ADDR_WIDTH-1:0] issue_mem_addr_precomputed =
        issue_from_wait ? wait_mem_addr_sum : current_mem_addr_sum;
    wire [`REG_DATA_WIDTH-1:0] issue_rs2_rdata_base =
        issue_from_wait ? (issue_data_exu_local_op_pre ? wait_rs2_rdata_exu_fast :
                           wait_rs2_rdata_fast) :
        current_rs2_capture_data;
    wire [`REG_DATA_WIDTH-1:0] issue_rs2_rdata =
        issue_rs2_lsu_normal_bypass ? exu_lsu_bypass_bank_data_i :
        issue_rs2_rdata_base;
    wire issue_data_op_alu = issue_group_alu;
    wire issue_data_op_bjp = issue_group_bjp;
    wire [`DECINFO_WIDTH-1:0] issue_data_alu_info =
        {`DECINFO_WIDTH{issue_data_op_alu}} & issue_data_dec_info_bus;
    wire [`DECINFO_WIDTH-1:0] issue_data_bjp_info =
        {`DECINFO_WIDTH{issue_data_op_bjp}} & issue_data_dec_info_bus;
    wire issue_data_bjp_wb_req = issue_data_bjp_info[`DECINFO_BJP_JUMP];
    wire issue_data_bjp_cond_req = issue_data_op_bjp && !issue_data_bjp_wb_req;
    wire [`REG_DATA_WIDTH-1:0] issue_link_offset =
        issue_inst_len_2 ? `REG_DATA_WIDTH'd2 : `REG_DATA_WIDTH'd4;
    wire [`BYPASS_SRC_WIDTH-1:0] issue_bypass_src_op1_raw =
        issue_rs1_lsu_normal_bypass ? `BYPASS_SRC_NONE :
        (issue_from_wait ? wait_bypass_src_op1 : hdu_bypass_src_op1);
    wire [`BYPASS_SRC_WIDTH-1:0] issue_bypass_src_op2_raw =
        issue_rs2_lsu_normal_bypass ? `BYPASS_SRC_NONE :
        (issue_from_wait ? wait_bypass_src_op2 : hdu_bypass_src_op2);
    wire issue_bypass_bank_op1_raw =
        issue_from_wait ? wait_bypass_bank_op1 : hdu_bypass_bank_op1;
    wire issue_bypass_bank_op2_raw =
        issue_from_wait ? wait_bypass_bank_op2 : hdu_bypass_bank_op2;
    // 等待槽已保存这些掩码，发射级无需在旁路寄存器前再次汇合指令类别和细节控制
    wire issue_bypass_op1_used = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_BYPASS_OP1] :
        current_class_ctrl[WAIT_CTRL_BYPASS_OP1];
    wire issue_bypass_op2_used = issue_from_wait ?
        wait_class_ctrl_q[WAIT_CTRL_BYPASS_OP2] :
        current_class_ctrl[WAIT_CTRL_BYPASS_OP2];
    wire [`BYPASS_SRC_WIDTH-1:0] issue_bypass_src_op1 =
        issue_bypass_op1_used ? issue_bypass_src_op1_raw : `BYPASS_SRC_NONE;
    wire [`BYPASS_SRC_WIDTH-1:0] issue_bypass_src_op2 =
        issue_bypass_op2_used ? issue_bypass_src_op2_raw : `BYPASS_SRC_NONE;
    wire issue_bypass_bank_op1 =
        issue_bypass_op1_used &&
        (issue_bypass_src_op1_raw == `BYPASS_SRC_ALU) ?
        issue_bypass_bank_op1_raw : 1'b0;
    wire issue_bypass_bank_op2 =
        issue_bypass_op2_used &&
        (issue_bypass_src_op2_raw == `BYPASS_SRC_ALU) ?
        issue_bypass_bank_op2_raw : 1'b0;
    wire issue_alu_result_bank = hdu_alu_result_bank;
    wire [`REG_DATA_WIDTH-1:0] issue_pipe_rs1_rdata = issue_rs1_rdata;
    wire [`REG_DATA_WIDTH-1:0] issue_pipe_rs2_rdata = issue_rs2_rdata;
    wire [`REG_DATA_WIDTH-1:0] issue_alu_op1_fast =
        (issue_data_alu_info[`DECINFO_ALU_OP1PC] || issue_data_bjp_wb_req) ? issue_dec_pc :
        issue_data_alu_info[`DECINFO_ALU_LUI] ? `ZeroWord :
        issue_rs1_rdata;
    wire [`REG_DATA_WIDTH-1:0] issue_alu_op2_fast =
        issue_data_bjp_wb_req ? issue_link_offset :
        issue_data_bjp_cond_req ? issue_rs2_rdata :
        issue_data_op_alu ? (issue_data_alu_info[`DECINFO_ALU_OP2IMM] ? issue_dec_imm : issue_rs2_rdata) :
        `ZeroWord;
    wire [`REG_ADDR_WIDTH-1:0] issue_reg_waddr =
        issue_from_wait ? wait_reg_waddr :
        reg_waddr_i;
    wire issue_reg_we_raw =
        issue_from_wait ? wait_reg_we : reg_we_i;
    // reg_we 是发射寄存器保存的控制字段，并由级内有效位限定
    // issue_accept 不进入该 D 输入，避免跳转地址修正反馈扇出到宽寄存器
    wire issue_reg_we = issue_reg_we_raw;
    wire issue_csr_we =
        issue_accept && !issue_from_wait && csr_we_i;
    wire [`EX_INFO_BUS_WIDTH-1:0] issue_ex_info_bus =
        issue_from_wait ? wait_ex_info_bus :
        ex_info_bus_i;
    wire issue_is_pred_branch =
        issue_from_wait ? 1'b0 :
        is_pred_branch_i;
    wire issue_is_pred_jalr =
        issue_from_wait ? 1'b0 :
        is_pred_jalr_i;
    wire issue_pred_taken =
        (issue_from_wait || !ENABLE_BPU_ENHANCED) ? 1'b0 :
        pred_taken_i;
    wire [`INST_ADDR_WIDTH-1:0] issue_pred_target =
        issue_from_wait ? {`INST_ADDR_WIDTH{1'b0}} :
        pred_target_i;
    wire [BPU_GHR_BITS-1:0] issue_pred_ghr =
        (issue_from_wait || !ENABLE_BPU_ENHANCED) ? {BPU_GHR_BITS{1'b0}} :
        pred_ghr_i;
    wire issue_illegal_inst =
        issue_inst_valid && !issue_from_wait && illegal_inst_i;

    assign mem_commit_id_o = commit_id_o;
    assign mul_commit_id_o = commit_id_o;
    assign div_commit_id_o = commit_id_o;

    // IDU 的 reg_we 已在唯一译码边界排除 x0；等待槽只保存并回放该位。
    // 直接复用它可保留“x0 不分配”语义，并避免在 HDU 分配入口再次建立
    // 五位零比较，把写回编号反馈到全部记分牌状态端点。
    wire issue_scoreboard_we = issue_reg_we_raw;
    // P3 将译码请求直接送入 EXU，即使记分牌发射条件为真，异常或较早跳转修正也可能在当前周期取消请求
    // 因此不能为 EXU 未接收的操作保留传输编号有效状态
    // 当前 JAL 和 JALR 是例外，它们自身的非异常跳转修正在当前周期置位，链接结果必须保留分配
    // 同步异常另行处理，例如未对齐 JAL 或 JALR 会将 EXU 写地址置为 x0，因此不能消耗已分配编号
    wire stage3_allocation_killed =
        (PIPELINE_STAGES == 3) &&
        (stage3_sync_trap_i || int_assert_i ||
         (stall_flag_i[`CU_FLUSH] &&
          // JAL/JALR 可由 RAW 等待槽发射；其自身跳转修正不能抑制延迟链接结果的分配
          !issue_data_bjp_wb_req));
    // HDU 和 WBU 只接收已经被发射级确认的分配
    // CLINT 原始事件和下一拍的清除请求都会阻止确认，因此两种周期均不会留下新的目的寄存器占用状态
    // 非 P5 配置中的 issue_hdu_accept 与先前条件等价，保持原有行为
    assign hdu_alloc_accept = issue_hdu_accept &&
                              !stage3_allocation_killed &&
                              issue_scoreboard_we;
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

    // 等待槽寄存器在接收新指令时整体更新，异常和 flush 会撤销其有效位
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dispatch_flush_event_q <= 1'b0;
            dispatch_int_event_q <= 1'b0;
            dispatch_flush_preserve_q <= 1'b0;
            wait_retire_event_q <= 1'b0;
            hdu_alloc_event_q <= 1'b0;
            hdu_alloc_commit_id_q <= {`COMMIT_ID_WIDTH{1'b0}};
            preserve_wait_on_flush <= 1'b0;
        end else begin
    // EXU 跳转修正先在原始一位事件寄存器中登记，下一周期所有等待槽判断使用寄存后的本地状态
    // 并行快照保留分配状态，使分支绕过等待槽和 HDU 回滚行为保持周期级一致
            dispatch_flush_event_q <= stall_flag_i[`CU_FLUSH];
            dispatch_int_event_q <= int_assert_i;
            dispatch_flush_preserve_q <= preserve_wait_payload;
            wait_retire_event_q <=
                issue_hdu_accept && issue_from_wait && !capture_current_pre;
            hdu_alloc_event_q <= hdu_inst_we_en;
            if (hdu_inst_we_en) begin
                hdu_alloc_commit_id_q <= hdu_long_inst_id;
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
            // 此处再以寄存后的编号清除状态。若新结果恰在本周期返回，下面的
            // 结果置位拥有更高优先级，因而不会增加 ALU/LSU 转发延迟。
            if ((PIPELINE_STAGES != 3) && hdu_alloc_event_q) begin
                agu_forward_valid[hdu_alloc_commit_id_q] <= 1'b0;
            end
            if (commit_valid_i) begin
                agu_forward_valid[commit_id_i] <= 1'b0;
            end
            if (exu_alu_agu_forward_valid_i &&
                !(commit_valid_i && (commit_id_i == exu_alu_bypass_commit_id_i))) begin
                agu_forward_valid[exu_alu_bypass_commit_id_i] <= 1'b1;
            end
            if (exu_lsu_bypass_valid_i &&
                !(commit_valid_i && (commit_id_i == exu_lsu_bypass_commit_id_i))) begin
                agu_forward_valid[exu_lsu_bypass_commit_id_i] <= 1'b1;
            end
        end
    end

    // 旁路数据和提交编号只在结果有效时锁存，空闲周期保持原寄存器内容
    always_ff @(posedge clk) begin
        if (exu_alu_agu_forward_valid_i &&
            !(commit_valid_i && (commit_id_i == exu_alu_bypass_commit_id_i))) begin
            agu_forward_data[exu_alu_bypass_commit_id_i] <=
                exu_alu_agu_forward_data_i;
        end
        if (exu_lsu_bypass_valid_i &&
            !(commit_valid_i && (commit_id_i == exu_lsu_bypass_commit_id_i))) begin
            agu_forward_data[exu_lsu_bypass_commit_id_i] <=
                exu_lsu_bypass_data_i;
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
        .waw_hazard_o(),
        .waw_blocked_o(hdu_waw_blocked),
        .fifo_full_o(hdu_fifo_full),
        .stage3_arch_live_o(stage3_arch_live_o),
        .stage3_tag_valid_o(stage3_tag_valid_o),
        .stage3_tag_waddr_o(stage3_tag_waddr_o),
        .struct_hazard_o(hdu_struct_hazard),
        .barrier_hazard_o(hdu_barrier_hazard),
        .raw_hazard_o(),
        .hazard_blocked_o(),
        .rs1_dep_blocked_o(hdu_rs1_dep_blocked),
        .rs2_dep_blocked_o(hdu_rs2_dep_blocked),
        .agu_forward_op1_o(hdu_agu_forward_op1),
        .agu_forward_candidate_op1_o(hdu_agu_forward_candidate_op1),
        .rs1_dep_valid_o(hdu_rs1_dep_valid),
        .rs1_dep_id_o(hdu_rs1_dep_id),
        .rs1_dep_has_older_o(),
        .rs2_dep_valid_o(hdu_rs2_dep_valid),
        .rs2_dep_id_o(hdu_rs2_dep_id),
        .rs2_dep_has_older_o()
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

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            current_wait_rs1_match_q <= 1'b0;
            current_wait_rs2_match_q <= 1'b0;
            current_wait_rd_match_q <= 1'b0;
        end else if (id_payload_advance) begin
            current_wait_rs1_match_q <=
                (next_reg1_raddr_i == post_edge_wait_waddr);
            current_wait_rs2_match_q <=
                (next_reg2_raddr_i == post_edge_wait_waddr);
            current_wait_rd_match_q <=
                (next_reg_waddr_i == post_edge_wait_waddr);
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
            wait_bjp_addr_q <=
                dec_pc_i + dec_imm_i[`INST_ADDR_WIDTH-1:0];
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
        .ENABLE_BPU_ENHANCED(ENABLE_BPU_ENHANCED)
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
	        .BPU_GHR_BITS(BPU_GHR_BITS),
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
        .pred_ghr_i      (issue_pred_ghr),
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
        .req_csr_i  (logic_req_csr),
        .csr_csrrw_i(logic_csr_csrrw),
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
        .bpu_cond_recovery_ghr_o(bpu_cond_recovery_ghr_o),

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
        .pred_ghr_o        (pred_ghr_o),
        .illegal_inst_o    (illegal_inst_o)       // 非法指令信号输出
    );

endmodule
