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

// 执行单元顶层模块
// 执行级汇集 ALU、分支、乘除、CSR 和访存结果，并按提交编号送往写回级
// 快速结果与多周期结果分别暂存，保证完成时间不同也不会改变架构提交次序
// 结果选择优先传递来源编号和窄控制位，宽数据在最后一级选择以减轻控制延迟
module exu #(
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
    parameter bit ENABLE_DTCM_LOAD_LOOKAHEAD = 1'b0,
    parameter int LSU_HOT_CACHE_DEPTH    = 2,
    parameter int LSU_HOT_CACHE_WAYS     = 1,
    parameter bit ENABLE_BPU_LEGACY      = 1'b1,
    parameter bit ENABLE_BPU_ENHANCED    = 1'b0,
    parameter bit ENABLE_PROFILE4_ALU_BRANCH_COMPARE = 1'b0
) (
    input wire clk,
    input wire rst_n,

    // 来自 ID/EX 流水寄存器
    input wire [`INST_ADDR_WIDTH-1:0] inst_addr_i,
    input wire                        inst_len_2_i,
    input wire                        reg_we_i,
    input wire [ `REG_ADDR_WIDTH-1:0] reg_waddr_i,
    input wire                        csr_we_i,
    input wire [ `BUS_ADDR_WIDTH-1:0] csr_waddr_i,
    input wire [ `REG_DATA_WIDTH-1:0] csr_rdata_i,
    input wire                        int_assert_i,
    input wire                        int_jump_i,
    input wire [ `REG_DATA_WIDTH-1:0] dec_imm_i,
    input wire [`COMMIT_ID_WIDTH-1:0] commit_id_i,
    // 与当前指令同代的架构结果分配标签。P3 用于 WBU；P4/P5 也用于完成来源所有权。
    input wire                        stage3_issue_ticket_valid_i,

    input wire alu_wb_ready_i,   // ALU写回握手信号
    input wire mul_wb_ready_i,   // MUL写回握手信号
    input wire div_wb_ready_i,   // DIV写回握手信号
    input wire csr_wb_ready_i,   // CSR写回握手信号
    input wire is_pred_branch_i, // 输入当前指令是否为预测的条件分支
    input wire is_pred_jalr_i,
    input wire [`INST_ADDR_WIDTH-1:0] pred_target_i,
    input wire pred_taken_i,
    input wire [`INST_DATA_WIDTH-1:0] inst_i,

    // 来自通用寄存器堆
    input wire [ `REG_DATA_WIDTH-1:0] reg1_rdata_i,

    input wire hazard_stall_i,  // 来自 HDU 的冒险 stall 信号

    // 从顶层dispatch接收的信号
    // 发射到 ALU
    input wire                       req_alu_i,
    input wire [`REG_DATA_WIDTH-1:0] alu_op1_i,
    input wire [`REG_DATA_WIDTH-1:0] alu_op2_i,
    input wire [  `ALU_OP_WIDTH-1:0] alu_op_info_i,
    input wire [`ALU_RESULT_SEL_WIDTH-1:0] alu_result_sel_i,
    input wire [`BYPASS_SRC_WIDTH-1:0] bypass_src_op1_i,
    input wire [`BYPASS_SRC_WIDTH-1:0] bypass_src_op2_i,
    input wire                         bypass_bank_op1_i,
    input wire                         bypass_bank_op2_i,
    input wire                         alu_result_bank_i,

    // 发射到分支跳转单元
    input wire                        req_bjp_i,
    input wire                        bjp_op_jal_i,
    input wire                        bjp_op_beq_i,
    input wire                        bjp_op_bne_i,
    input wire                        bjp_op_blt_i,
    input wire                        bjp_op_bltu_i,
    input wire                        bjp_op_bge_i,
    input wire                        bjp_op_bgeu_i,
    input wire                        bjp_op_jalr_i,
    input wire [`INST_ADDR_WIDTH-1:0] bjp_adder_result_i,
    // 发射到乘法单元
    input wire [ `REG_DATA_WIDTH-1:0] mul_op1_i,
    input wire [ `REG_DATA_WIDTH-1:0] mul_op2_i,
    input wire                        mul_op_mul_i,
    input wire                        mul_op_mulh_i,
    input wire                        mul_op_mulhsu_i,
    input wire                        mul_op_mulhu_i,
    input wire                        mul_op_clmul_i,
    input wire                        mul_op_clmulh_i,
    input wire                        mul_op_clmulr_i,
    input wire                        req_mul_i,
    input wire [`COMMIT_ID_WIDTH-1:0] mul_commit_id_i,

    // 发射到除法单元
    input wire [ `REG_DATA_WIDTH-1:0] div_op1_i,
    input wire [ `REG_DATA_WIDTH-1:0] div_op2_i,
    input wire                        div_op_div_i,
    input wire                        div_op_divu_i,
    input wire                        div_op_rem_i,
    input wire                        div_op_remu_i,
    input wire                        div_op_word_i,
    input wire                        req_div_i,
    input wire [`COMMIT_ID_WIDTH-1:0] div_commit_id_i,

    // 发射到 CSR 单元
    input wire                       req_csr_i,
    input wire [`REG_DATA_WIDTH-1:0] csr_op1_i,
    input wire                       csr_csrrw_i,
    input wire                       csr_csrrs_i,
    input wire                       csr_csrrc_i,

    // 发射到访存单元
    input wire                           req_mem_i,
    input wire [   `COMMIT_ID_WIDTH-1:0] mem_commit_id_i,
    input wire                           mem_op_lb_i,
    input wire                           mem_op_lh_i,
    input wire                           mem_op_lw_i,
    input wire                           mem_op_lbu_i,
    input wire                           mem_op_lhu_i,
    input wire                           mem_op_lwu_i,
    input wire                           mem_op_ld_i,
    input wire                           mem_op_load_i,
    input wire                           mem_op_store_i,
    input wire                           mem_op_sb_i,
    input wire                           mem_op_sh_i,
    input wire                           mem_op_sw_i,
    input wire                           mem_op_sd_i,
    input wire                           mem_op_amo_i,
    input wire [`AMO_OP_WIDTH-1:0]       mem_amo_op_i,
    input wire                           mem_op_amo_d_i,
    input wire [    `BUS_ADDR_WIDTH-1:0] mem_addr_i,
    input wire [    `REG_DATA_WIDTH-1:0] mem_wdata_i,
    input wire [(`BUS_DATA_WIDTH/8)-1:0] mem_wmask_i,
    input wire                           mem_misaligned_load_i,
    input wire                           mem_misaligned_store_i,
    input wire                           lsu_hot_cache_hit_i,
    input wire                           lsu_hot_cache_way_i,
    input wire [    `BUS_DATA_WIDTH-1:0] dtcm_early_rdata_i,

    // 发射到系统操作单元
    input wire sys_op_nop_i,
    input wire sys_op_mret_i,
    input wire sys_op_ecall_i,
    input wire sys_op_ebreak_i,
    input wire sys_op_fence_i,
    input wire sys_op_dret_i,

    // 访存阻塞信号
    output wire mem_stall_o,

    // 写回到通用寄存器堆
    output wire [ `REG_DATA_WIDTH-1:0] alu_reg_wdata_o,
    output wire                        alu_reg_we_o,
    output wire [ `REG_ADDR_WIDTH-1:0] alu_reg_waddr_o,
    output wire [`COMMIT_ID_WIDTH-1:0] alu_commit_id_o,
    output wire                        alu_ticket_valid_o,
    output wire                        alu_agu_forward_valid_o,
    output wire [`BUS_ADDR_WIDTH-1:0]  alu_agu_forward_data_o,
    // ALU 在地址钳位处生成的窄旁路有效位；WBU 原始写回信号保持独立
    output wire                        alu_bypass_valid_o,
    output wire                        alu_agu_forward_arch_valid_o,

    output wire [ `REG_DATA_WIDTH-1:0] mul_reg_wdata_o,
    output wire                        mul_reg_we_o,
    output wire [ `REG_ADDR_WIDTH-1:0] mul_reg_waddr_o,
    output wire [`COMMIT_ID_WIDTH-1:0] mul_commit_id_o,
    output wire                        mul_ticket_valid_o,

    output wire [ `REG_DATA_WIDTH-1:0] div_reg_wdata_o,
    output wire                        div_reg_we_o,
    output wire [ `REG_ADDR_WIDTH-1:0] div_reg_waddr_o,
    output wire [`COMMIT_ID_WIDTH-1:0] div_commit_id_o,
    output wire                        div_ticket_valid_o,

    output wire [ `REG_DATA_WIDTH-1:0] lsu_reg_wdata_o,
    output wire                        lsu_reg_we_o,
    output wire                        lsu_bypass_hot_valid_o,
    // 与当前 LSU 完成项同代的架构结果分配标签
    output wire                        lsu_bypass_ticket_valid_o,
    output wire [ `REG_ADDR_WIDTH-1:0] lsu_pending_reg_waddr_o,
    output wire [`COMMIT_ID_WIDTH-1:0] lsu_pending_commit_id_o,
    output wire                        lsu_pending_ticket_valid_o,
    output wire [ `REG_ADDR_WIDTH-1:0] lsu_hot_reg_waddr_o,
    output wire [`COMMIT_ID_WIDTH-1:0] lsu_hot_commit_id_o,
    output wire                        lsu_hot_ticket_valid_o,
    output wire                        lsu_dtcm_bypass_lookahead_valid_o,
    output wire [`COMMIT_ID_WIDTH-1:0] lsu_dtcm_bypass_lookahead_commit_id_o,
    output wire [ `REG_ADDR_WIDTH-1:0] lsu_reg_waddr_o,
    output wire [`COMMIT_ID_WIDTH-1:0] lsu_commit_id_o,
    output wire [ `REG_DATA_WIDTH-1:0] lsu_bypass_bank_data_o,
    output wire                        lsu_early_dtcm_ready_o,
    output wire                        alu_bypass_bank_o,
    output wire                        mul_bypass_valid_o,
    output wire [`COMMIT_ID_WIDTH-1:0] mul_bypass_commit_id_o,

    // CSR寄存器写数据输出
    output wire [ `REG_DATA_WIDTH-1:0] csr_reg_wdata_o,
    output wire [ `REG_ADDR_WIDTH-1:0] csr_reg_waddr_o,
    output wire [`COMMIT_ID_WIDTH-1:0] csr_commit_id_o,
    output wire                        csr_reg_we_o,
    output wire                        csr_ticket_valid_o,

    // 写回到 CSR 寄存器
    output wire [`REG_DATA_WIDTH-1:0] csr_wdata_o,
    output wire                       csr_we_o,
    output wire [`BUS_ADDR_WIDTH-1:0] csr_waddr_o,

    // 送往全局控制单元
    output wire                        stall_flag_o,
    output wire                        jump_flag_o,
    output wire                        flush_flag_o,
    // BRU 地址单独导出，中断地址直接由 CLINT 送往 IFU，不在 EXU 汇合
    output wire                        bru_jump_flag_o,
    output wire [`INST_ADDR_WIDTH-1:0] bru_jump_addr_o,
    output wire                        bru_ifu_generic_redirect_o,
    output wire                        bru_cond_taken_redirect_o,
    output wire                        bru_cond_rollback_redirect_o,
    output wire [`INST_ADDR_WIDTH-1:0] jump_sequential_addr_o,
    output wire                        bp_update_valid_o,
    output wire [`INST_ADDR_WIDTH-1:0] bp_update_pc_o,
    output wire                        bp_update_taken_o,
    output wire                        bp_update_static_taken_o,
    output wire                        bp_update_backward_o,
    output wire                        jalr_update_valid_o,
    output wire [`INST_ADDR_WIDTH-1:0] jalr_update_pc_o,
    output wire [`INST_ADDR_WIDTH-1:0] jalr_update_target_o,
    output wire                        bp_enh_update_valid_o,
    output wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_pc_o,
    output wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_target_o,
    output wire [`INST_ADDR_WIDTH-1:0] bp_enh_update_next_o,
    output wire [`BP_KIND_WIDTH-1:0]   bp_enh_update_kind_o,
    output wire                        bp_enh_update_taken_o,

    // 输出LSU未完成传输事务信号
    output wire mem_store_busy_o,
    output wire lsu_hot_cache_ready_o,
    output wire lsu_hot_cache_meta_valid_o,
    output wire [`BUS_ADDR_WIDTH-1:0] lsu_hot_cache_meta_addr_o,
    output wire lsu_hot_cache_meta_way_o,
    output wire lsu_hot_cache_meta_clear_o,
    output wire lsu_hot_cache_meta_live_store_valid_o,
    output wire [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
                lsu_hot_cache_meta_live_store_beat_o,
    output wire lsu_hot_cache_meta_queued_store_valid_o,
    output wire [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
                lsu_hot_cache_meta_queued_store_beat_o,
    output wire lsu_hot_cache_meta_split_store_valid_o,
    output wire [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
                lsu_hot_cache_meta_split_store_beat_o,
    output wire lsu_hot_cache_meta_fill_valid_o,
    output wire [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
                lsu_hot_cache_meta_fill_beat_o,
    output wire lsu_hot_cache_meta_store_pending_valid_o,
    output wire [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
                lsu_hot_cache_meta_store_pending_beat_o,
    output wire lsu_hot_cache_meta_full_clear_o,
    output wire lsu_hot_cache_meta_fill_preflight_o,

    // 系统操作信号输出到顶层，供 CLINT 识别需要处理的系统指令
    output wire exu_op_ecall_o,
    output wire exu_op_ebreak_o,
    output wire exu_op_mret_o,

    // misaligned信号输出
    output wire                       misaligned_load_o,
    output wire                       misaligned_store_o,
    output wire                       misaligned_fetch_o,
    // AXI4-Full interface
    output wire [`BUS_ID_WIDTH-1:0] M_AXI_AWID,
    output wire [`BUS_ADDR_WIDTH-1:0] M_AXI_AWADDR,
    output wire [7:0] M_AXI_AWLEN,
    output wire [2:0] M_AXI_AWSIZE,
    output wire [1:0] M_AXI_AWBURST,
    output wire M_AXI_AWLOCK,
    output wire [3:0] M_AXI_AWCACHE,
    output wire [                2:0] M_AXI_AWPROT,
    output wire [3:0] M_AXI_AWQOS,
    output wire                       M_AXI_AWVALID,
    input  wire                       M_AXI_AWREADY,

    output wire [    `BUS_DATA_WIDTH-1:0] M_AXI_WDATA,
    output wire [(`BUS_DATA_WIDTH/8)-1:0] M_AXI_WSTRB,
    output wire                           M_AXI_WLAST,
    output wire                           M_AXI_WVALID,
    input  wire                           M_AXI_WREADY,

    input  wire [`BUS_ID_WIDTH-1:0] M_AXI_BID,
    input  wire [1:0] M_AXI_BRESP,
    input  wire       M_AXI_BVALID,
    output wire       M_AXI_BREADY,

    output wire [`BUS_ID_WIDTH-1:0] M_AXI_ARID,
    output wire [`BUS_ADDR_WIDTH-1:0] M_AXI_ARADDR,
    output wire [7:0] M_AXI_ARLEN,
    output wire [2:0] M_AXI_ARSIZE,
    output wire [1:0] M_AXI_ARBURST,
    output wire M_AXI_ARLOCK,
    output wire [3:0] M_AXI_ARCACHE,
    output wire [                2:0] M_AXI_ARPROT,
    output wire [3:0] M_AXI_ARQOS,
    output wire                       M_AXI_ARVALID,
    input  wire                       M_AXI_ARREADY,

    input  wire [`BUS_ID_WIDTH-1:0] M_AXI_RID,
    input  wire [`BUS_DATA_WIDTH-1:0] M_AXI_RDATA,
    input  wire [                1:0] M_AXI_RRESP,
    input  wire                       M_AXI_RLAST,
    input  wire                       M_AXI_RVALID,
    output wire                       M_AXI_RREADY
);
    localparam int BUS_BYTES = `BUS_DATA_WIDTH / 8;
    // 直接 P3 配置在已寄存 WBU 处解决每个数据相关性未使用的结果组和旁路网络
    // 不进入该配置；P4/P5 保留已有分组路径
    localparam bit STAGE3_INTERLOCKED = (PIPELINE_STAGES == 3);

    // 内部连线定义
    logic [`COMMIT_ID_WIDTH-1:0] alu_commit_id;

    // ALU握手相关信号
    logic                        alu_stall;

    // 新CSR握手相关信号
    logic                        csr_stall;

    logic                        alu_reg_we;
    logic [ `REG_ADDR_WIDTH-1:0] alu_reg_waddr;
    logic [ `REG_DATA_WIDTH-1:0] alu_agu_forward_data;

    logic [ `REG_DATA_WIDTH-1:0] lsu_reg_wdata;
    logic                        lsu_reg_we;
    logic [ `REG_ADDR_WIDTH-1:0] lsu_reg_waddr;
    logic [`COMMIT_ID_WIDTH-1:0] lsu_commit_id;
    logic                        lsu_mem_stall;
    logic                        lsu_mem_busy;

    logic                        bru_jump_flag;
    logic                        bru_flush_flag;
    logic [`INST_ADDR_WIDTH-1:0] bru_jump_addr;
    logic                        bru_ifu_generic_redirect;
    logic                        bru_cond_taken_redirect;
    logic                        bru_cond_rollback_redirect;
    logic [`INST_ADDR_WIDTH-1:0] bru_jump_sequential_addr;
    logic                        bru_bp_update_valid;
    logic [`INST_ADDR_WIDTH-1:0] bru_bp_update_pc;
    logic                        bru_bp_update_taken;
    logic                        bru_bp_update_static_taken;
    logic                        bru_bp_update_backward;
    logic                        bru_jalr_update_valid;
    logic [`INST_ADDR_WIDTH-1:0] bru_jalr_update_pc;
    logic [`INST_ADDR_WIDTH-1:0] bru_jalr_update_target;
    logic                        bru_bp_enh_update_valid;
    logic [`INST_ADDR_WIDTH-1:0] bru_bp_enh_update_pc;
    logic [`INST_ADDR_WIDTH-1:0] bru_bp_enh_update_target;
    logic [`INST_ADDR_WIDTH-1:0] bru_bp_enh_update_next;
    logic [`BP_KIND_WIDTH-1:0]   bru_bp_enh_update_kind;
    logic                        bru_bp_enh_update_taken;
    // 后向分支标志打拍寄存器：增强 BPU 与传统 BPU 均需使用
    logic                       bp_update_backward_r;

    logic [ `REG_DATA_WIDTH-1:0] csr_unit_wdata;
    logic [ `REG_DATA_WIDTH-1:0] csr_unit_reg_wdata;

    logic                        mul_stall_flag;
    logic                        div_stall_flag;
    logic [ `REG_DATA_WIDTH-1:0] mul_reg_wdata;
    logic                        mul_reg_we;
    logic [ `REG_ADDR_WIDTH-1:0] mul_reg_waddr;
    logic [`COMMIT_ID_WIDTH-1:0] mul_commit_id;
    logic [`COMMIT_ID_WIDTH-1:0] mul_normal_bypass_commit_id;
    logic                        mul_normal_bypass_valid;
    logic [`COMMIT_ID_WIDTH-1:0] mul_zbc_bypass_commit_id;
    logic                        mul_zbc_bypass_valid;
    logic [ `REG_DATA_WIDTH-1:0] div_reg_wdata;
    logic                        div_reg_we;
    logic [ `REG_ADDR_WIDTH-1:0] div_reg_waddr;
    logic [`COMMIT_ID_WIDTH-1:0] div_commit_id;
    logic                        mul_ticket_valid;
    logic                        div_ticket_valid;
    logic                        lsu_pending_ticket_valid;
    logic                        lsu_hot_ticket_valid;

    assign lsu_reg_wdata_o = lsu_reg_wdata;
    assign lsu_reg_we_o    = lsu_reg_we;
    assign lsu_reg_waddr_o = lsu_reg_waddr;
    assign lsu_commit_id_o = lsu_commit_id;
    // reg_hot_we_o 与 reg_we_o 使用同一完成来源选择；因此标签也按同一位选择。
    // 该标签在 LSU 的请求/FIFO/响应状态中与 commit_id 一同保存，避免 x0
    // 响应在提交编号被年轻指令复用后错误唤醒依赖项。
    // 二值硬件中两个 case 项覆盖全部来源，综合时仍是窄标签选择。
    // X/Z 仿真时不能把“地址多路复用后再比较零”改写成“比较结果多路复用”：
    // 两个非零地址在选择位未知时仍可证明为非零。default 保留原有四态语义。
    logic lsu_bypass_ticket_valid;
    always_comb begin
        case (lsu_bypass_hot_valid_o)
            1'b1: lsu_bypass_ticket_valid = lsu_hot_ticket_valid;
            1'b0: lsu_bypass_ticket_valid = lsu_pending_ticket_valid;
            default: lsu_bypass_ticket_valid =
                (lsu_reg_waddr != `ZeroReg);
        endcase
    end
    assign lsu_bypass_ticket_valid_o = lsu_bypass_ticket_valid;
    // P3 的 ALU 结果直接送往 WBU；如果 WBU 当前不能接收，结果会写入由提交编号标识的暂存 FIFO
    assign alu_ticket_valid_o = STAGE3_INTERLOCKED &&
                                stage3_issue_ticket_valid_i;
    assign alu_agu_forward_data_o =
        alu_agu_forward_data[`BUS_ADDR_WIDTH-1:0];
    // 需要结果旁路的配置中，MUL 与 Zbc 共用窄写回编号接口
    // Zbc 的写回编号有效位在发射时保存，并由本地响应寄存器限定，使 Zbc 保持原有结果周期
    // P3 配置没有旁路组，仍使用原有互锁行为
    assign mul_bypass_valid_o = !STAGE3_INTERLOCKED &&
        (mul_normal_bypass_valid || mul_zbc_bypass_valid) &&
        mul_wb_ready_i;
    assign mul_bypass_commit_id_o = mul_zbc_bypass_valid ?
        mul_zbc_bypass_commit_id : mul_normal_bypass_commit_id;
    logic bypass_op1_used;
    assign bypass_op1_used = !STAGE3_INTERLOCKED && |bypass_src_op1_i;
    logic bypass_op2_used;
    assign bypass_op2_used = !STAGE3_INTERLOCKED && |bypass_src_op2_i;
    logic req_alu_exec;
    assign req_alu_exec = req_alu_i;
    // JAL 和 JALR 的链接地址已经由 dispatch 写入结果字段，因此 EXU 不再为这两类指令单独生成旁路有效位
    // 旁路选择只根据操作数来源字段工作，不再把分支操作码比较放在操作数选择器、加法器和结果选择器之前
    // req_alu_exec 只限定结果接收动作
    // 接收端还会用 alu_reg_we_o 或 agu_forward_valid_o 检查结果是否有效
    // 因此无效指令可能产生无关的 ALU 数据，但不会写入架构状态，也不会让较晚的 dispatch 有效位进入宽数据控制路径
    logic bjp_pass_op1;
    assign bjp_pass_op1 = 1'b0;
    logic mul_pass_op1;
    assign mul_pass_op1 = req_mul_i && bypass_op1_used;
    logic mul_pass_op2;
    assign mul_pass_op2 = req_mul_i && bypass_op2_used;
    logic mem_pass_op2;
    assign mem_pass_op2 =
        req_mem_i && mem_op_store_i && bypass_op2_used;
    logic [`REG_DATA_WIDTH-1:0] bypass_data_op1;
    logic [`REG_DATA_WIDTH-1:0] bypass_data_op2;
    // 在旁路数据比较逻辑之前编码条件分支的比较类型，00 用于气泡、JAL 和 JALR
    // 01、10、11 分别选择相等、有符号小于和无符号小于比较，反转位区分正向和反向条件
    logic [1:0] branch_compare_mode;
    assign branch_compare_mode = {
        req_bjp_i & (bjp_op_blt_i | bjp_op_bge_i |
                     bjp_op_bltu_i | bjp_op_bgeu_i),
        req_bjp_i & (bjp_op_beq_i | bjp_op_bne_i |
                     bjp_op_bltu_i | bjp_op_bgeu_i)
    };
    logic branch_compare_invert;
    assign branch_compare_invert =
        req_bjp_i & (bjp_op_bne_i | bjp_op_bge_i | bjp_op_bgeu_i);
    logic cond_branch_taken_local;
    logic alu_compare_eq;
    logic alu_compare_lt_signed;
    logic alu_compare_lt_unsigned;

    // P3 和所有 P4 配置由 dispatch 将 BEQ/BNE 转为 SUB，将有序分支转为 SLT 或 SLTU
    // 条件分支直接读取 ALU 比较结果，因此这些配置不生成独立的旁路比较器；P5 保留本地跳转地址修正逻辑
    localparam bit USE_ALU_BRANCH_COMPARE =
        STAGE3_INTERLOCKED || ENABLE_PROFILE4_ALU_BRANCH_COMPARE;
    logic cond_branch_taken_from_alu;
    always_comb begin
        case (branch_compare_mode)
            2'b01: cond_branch_taken_from_alu =
                alu_compare_eq ^ branch_compare_invert;
            2'b10: cond_branch_taken_from_alu =
                alu_compare_lt_signed ^ branch_compare_invert;
            2'b11: cond_branch_taken_from_alu =
                alu_compare_lt_unsigned ^ branch_compare_invert;
            default: cond_branch_taken_from_alu = 1'b0;
        endcase
    end
    logic cond_branch_taken;
    assign cond_branch_taken = USE_ALU_BRANCH_COMPARE ?
        cond_branch_taken_from_alu : cond_branch_taken_local;
    generate
        if (STAGE3_INTERLOCKED) begin : gen_stage3_no_bypass_bank
            assign bypass_data_op1 = alu_op1_i;
            assign bypass_data_op2 = alu_op2_i;
            assign lsu_bypass_bank_data_o = `ZeroWord;
            assign cond_branch_taken_local = 1'b0;
            assign alu_bypass_bank_o = 1'b0;
        end else begin : gen_exu_bypass_bank
            exu_bypass_bank #(
                .ENABLE_MISALIGNED_DATA (ENABLE_MISALIGNED_DATA),
                .USE_ASSOC_BYPASS_SELECT(ENABLE_MISALIGNED_DATA),
                .ENABLE_LOCAL_BRANCH_COMPARE(!USE_ALU_BRANCH_COMPARE)
            ) u_bypass_bank (
                .clk                (clk),
                .rst_n              (rst_n),
                .alu_write_en_i     (alu_reg_we_o),
                .alu_write_bank_i   (alu_result_bank_i),
                .alu_write_data_i   (alu_reg_wdata_o),
                .lsu_write_en_i     (lsu_reg_we),
                .lsu_write_data_i   (lsu_reg_wdata),
                .mul_write_en_i     (mul_bypass_valid_o),
                .mul_write_data_i   (mul_reg_wdata),
                .bypass_src_op1_i   (bypass_src_op1_i),
                .bypass_src_op2_i   (bypass_src_op2_i),
                .bypass_bank_op1_i  (bypass_bank_op1_i),
                .bypass_bank_op2_i  (bypass_bank_op2_i),
                .branch_raw_op1_i   (alu_op1_i),
                .branch_raw_op2_i   (alu_op2_i),
                .branch_compare_mode_i(branch_compare_mode),
                .branch_compare_invert_i(branch_compare_invert),
                .bypass_data_op1_o  (bypass_data_op1),
                .bypass_data_op2_o  (bypass_data_op2),
                .lsu_bypass_data_o  (lsu_bypass_bank_data_o),
                .cond_branch_taken_o(cond_branch_taken_local),
                .alu_bypass_bank_o  (alu_bypass_bank_o)
            );
        end
    endgenerate

    // BRU 产生的未对齐取指和链接地址未对齐状态
    logic misaligned_fetch_bru;
    logic link_misaligned_bru;
    // wire misaligned_fetch_alu; // ALU 当前不产生该信号，该端口仅用于保持接口一致

    logic lsu_req_mem;
    assign lsu_req_mem = req_mem_i;
    logic [`BUS_ADDR_WIDTH-1:0] lsu_mem_addr;
    assign lsu_mem_addr = mem_addr_i;
    logic [`REG_DATA_WIDTH-1:0] lsu_store_rs2_raw;
    assign lsu_store_rs2_raw =
        mem_pass_op2 ? bypass_data_op2 : mem_wdata_i;
    // 访存类型字段与 req_mem_i 一起保存于 dispatch 输出，并原样传给 LSU
    // LSU 只在 req_mem_i 有效时执行访存操作
    // valid_op 再限定存储大小、拆分掩码、热缓存表和 AXI 状态
    // 因此无效指令携带的访存类型不会被外部接口观察到
    logic agu_mem_op_lb;
    assign agu_mem_op_lb = mem_op_lb_i;
    logic agu_mem_op_lh;
    assign agu_mem_op_lh = mem_op_lh_i;
    logic agu_mem_op_lw;
    assign agu_mem_op_lw = mem_op_lw_i;
    logic agu_mem_op_lbu;
    assign agu_mem_op_lbu = mem_op_lbu_i;
    logic agu_mem_op_lhu;
    assign agu_mem_op_lhu = mem_op_lhu_i;
    logic agu_mem_op_lwu;
    logic agu_mem_op_ld;
    logic agu_mem_op_load;
    assign agu_mem_op_load = mem_op_load_i;
    logic agu_mem_op_store;
    assign agu_mem_op_store = mem_op_store_i;
    logic agu_mem_op_sb;
    assign agu_mem_op_sb = mem_op_sb_i;
    logic agu_mem_op_sh;
    assign agu_mem_op_sh = mem_op_sh_i;
    logic agu_mem_op_sw;
    assign agu_mem_op_sw = mem_op_sw_i;
    logic agu_mem_op_sd;
    logic [`REG_DATA_WIDTH-1:0] lsu_store_rs2_data;
    assign lsu_store_rs2_data =
        lsu_store_rs2_raw;
    logic [`REG_DATA_WIDTH-1:0] lsu_store_sb_data;
    assign lsu_store_sb_data = {BUS_BYTES{lsu_store_rs2_data[7:0]}};
    logic [`REG_DATA_WIDTH-1:0] lsu_store_sh_data;
    assign lsu_store_sh_data = {(BUS_BYTES / 2) {lsu_store_rs2_data[15:0]}};
    logic [`REG_DATA_WIDTH-1:0] lsu_store_sw_data;
    assign lsu_store_sw_data = {(BUS_BYTES / 4) {lsu_store_rs2_data[31:0]}};
    logic [`REG_DATA_WIDTH-1:0] lsu_store_sd_data;
    logic                       lsu_mem_op_amo;
    logic [`AMO_OP_WIDTH-1:0]   lsu_mem_amo_op;
    logic                       lsu_mem_op_amo_d;

    generate
        if (ENABLE_RV64) begin : gen_rv64_mem_ops
            assign agu_mem_op_lwu = mem_op_lwu_i;
            assign agu_mem_op_ld  = mem_op_ld_i;
            assign agu_mem_op_sd  = mem_op_sd_i;
            assign lsu_store_sd_data = lsu_store_rs2_data;
        end else begin : gen_rv32_mem_ops
            assign agu_mem_op_lwu = 1'b0;
            assign agu_mem_op_ld  = 1'b0;
            assign agu_mem_op_sd  = 1'b0;
            assign lsu_store_sd_data = {`REG_DATA_WIDTH{1'b0}};
        end
    endgenerate

    generate
        if (ENABLE_A) begin : gen_a_mem_ops
            assign lsu_mem_op_amo = req_mem_i && mem_op_amo_i;
            assign lsu_mem_amo_op = lsu_mem_op_amo ? mem_amo_op_i : `AMO_OP_NONE;
            if (ENABLE_RV64) begin : gen_rv64_amo_d
                assign lsu_mem_op_amo_d = req_mem_i && mem_op_amo_d_i;
            end else begin : gen_no_rv64_amo_d
                assign lsu_mem_op_amo_d = 1'b0;
            end
        end else begin : gen_no_a_mem_ops
            assign lsu_mem_op_amo = 1'b0;
            assign lsu_mem_amo_op = `AMO_OP_NONE;
            assign lsu_mem_op_amo_d = 1'b0;
        end
    endgenerate

    // 存储写数据字节复制多路器：移除冗余 4 路零门控与门，按字节通道直接选通
    logic [`REG_DATA_WIDTH-1:0] lsu_mem_wdata;
    generate
        if (ENABLE_RV64) begin : gen_rv64_lsu_wdata_mux
            assign lsu_mem_wdata =
                agu_mem_op_sb ? lsu_store_sb_data :
                agu_mem_op_sh ? lsu_store_sh_data :
                agu_mem_op_sw ? lsu_store_sw_data :
                                lsu_store_sd_data;
        end else begin : gen_rv32_lsu_wdata_mux
            // RV32：低字节恒为 rs2[7:0]，字节 1 仅在 SB 时复制，高半字在 SB/SH 时复制
            assign lsu_mem_wdata = {
                agu_mem_op_sb ? {2{lsu_store_rs2_data[7:0]}} :
                agu_mem_op_sh ? lsu_store_rs2_data[15:0] :
                                lsu_store_rs2_data[31:16],
                agu_mem_op_sb ? lsu_store_rs2_data[7:0] :
                                lsu_store_rs2_data[15:8],
                lsu_store_rs2_data[7:0]
            };
        end
    endgenerate

    // 地址生成单元模块例化 
    exu_lsu #(
        .C_M_AXI_ID_WIDTH  (`BUS_ID_WIDTH),
        .C_M_AXI_DATA_WIDTH(`BUS_DATA_WIDTH),
        .C_M_AXI_ADDR_WIDTH(`BUS_ADDR_WIDTH),
        .ENABLE_RV64           (ENABLE_RV64),
        .ENABLE_A              (ENABLE_A),
        .ENABLE_MISALIGNED_DATA(ENABLE_MISALIGNED_DATA),
        .ENABLE_LSU_HOT_CACHE  (ENABLE_LSU_HOT_CACHE),
        .ENABLE_DTCM_LOAD_LOOKAHEAD(ENABLE_DTCM_LOAD_LOOKAHEAD),
        .LSU_HOT_CACHE_DEPTH   (LSU_HOT_CACHE_DEPTH),
        .LSU_HOT_CACHE_WAYS    (LSU_HOT_CACHE_WAYS),
        .PIPELINE_STAGES       (PIPELINE_STAGES),
        .ENABLE_BPU_ENHANCED   (ENABLE_BPU_ENHANCED),
        .COMPACT_STAGE3_WADDR  (STAGE3_INTERLOCKED)
    ) u_lsu_lsu (
        .clk                         (clk),
        .rst_n                       (rst_n),
        .req_mem_i                   (lsu_req_mem),
        .mem_op_lb_i                 (agu_mem_op_lb),
        .mem_op_lh_i                 (agu_mem_op_lh),
        .mem_op_lw_i                 (agu_mem_op_lw),
        .mem_op_lbu_i                (agu_mem_op_lbu),
        .mem_op_lhu_i                (agu_mem_op_lhu),
        .mem_op_lwu_i                (agu_mem_op_lwu),
        .mem_op_ld_i                 (agu_mem_op_ld),
        .mem_op_load_i               (agu_mem_op_load),
        .mem_op_store_i              (agu_mem_op_store),
        .mem_op_sb_i                 (agu_mem_op_sb),
        .mem_op_sh_i                 (agu_mem_op_sh),
        .mem_op_sw_i                 (agu_mem_op_sw),
        .mem_op_sd_i                 (agu_mem_op_sd),
        .mem_op_amo_i                (lsu_mem_op_amo),
        .mem_amo_op_i                (lsu_mem_amo_op),
        .mem_op_amo_d_i              (lsu_mem_op_amo_d),
        .rd_addr_i                   (reg_waddr_i),
        .mem_addr_i                  (lsu_mem_addr),
        .mem_wdata_i                 (lsu_mem_wdata),
        .mem_wmask_i                 (mem_wmask_i),
        .commit_id_i                 (mem_commit_id_i),
        // 历史端口名保留；该标签在 P4/P5 也随 LSU 请求保存为完成所有权。
        .stage3_ticket_valid_i       (stage3_issue_ticket_valid_i),
        .int_assert_i                (int_assert_i),
        .mem_stall_o                 (lsu_mem_stall),
        .mem_busy_o                  (lsu_mem_busy),
        .lsu_hot_cache_hit_i         (lsu_hot_cache_hit_i),
        .lsu_hot_cache_way_i         (lsu_hot_cache_way_i),
        .dtcm_early_rdata_i          (dtcm_early_rdata_i),
        .lsu_early_dtcm_ready_o      (lsu_early_dtcm_ready_o),
        .lsu_hot_cache_ready_o       (lsu_hot_cache_ready_o),
        .lsu_hot_cache_meta_valid_o  (lsu_hot_cache_meta_valid_o),
        .lsu_hot_cache_meta_addr_o   (lsu_hot_cache_meta_addr_o),
        .lsu_hot_cache_meta_way_o    (lsu_hot_cache_meta_way_o),
        .lsu_hot_cache_meta_clear_o  (lsu_hot_cache_meta_clear_o),
        .lsu_hot_cache_meta_live_store_valid_o
                                      (lsu_hot_cache_meta_live_store_valid_o),
        .lsu_hot_cache_meta_live_store_beat_o
                                      (lsu_hot_cache_meta_live_store_beat_o),
        .lsu_hot_cache_meta_queued_store_valid_o
                                      (lsu_hot_cache_meta_queued_store_valid_o),
        .lsu_hot_cache_meta_queued_store_beat_o
                                      (lsu_hot_cache_meta_queued_store_beat_o),
        .lsu_hot_cache_meta_split_store_valid_o
                                      (lsu_hot_cache_meta_split_store_valid_o),
        .lsu_hot_cache_meta_split_store_beat_o
                                      (lsu_hot_cache_meta_split_store_beat_o),
        .lsu_hot_cache_meta_fill_valid_o
                                      (lsu_hot_cache_meta_fill_valid_o),
        .lsu_hot_cache_meta_fill_beat_o
                                      (lsu_hot_cache_meta_fill_beat_o),
        .lsu_hot_cache_meta_store_pending_valid_o
                                      (lsu_hot_cache_meta_store_pending_valid_o),
        .lsu_hot_cache_meta_store_pending_beat_o
                                      (lsu_hot_cache_meta_store_pending_beat_o),
        .lsu_hot_cache_meta_full_clear_o
                                      (lsu_hot_cache_meta_full_clear_o),
        .lsu_hot_cache_meta_fill_preflight_o
                                      (lsu_hot_cache_meta_fill_preflight_o),
        .reg_wdata_o                 (lsu_reg_wdata),
        .reg_we_o                    (lsu_reg_we),
        .reg_hot_we_o                (lsu_bypass_hot_valid_o),
        .reg_pending_waddr_o         (lsu_pending_reg_waddr_o),
        .pending_commit_id_o         (lsu_pending_commit_id_o),
        .pending_ticket_valid_o      (lsu_pending_ticket_valid),
        .reg_hot_waddr_o             (lsu_hot_reg_waddr_o),
        .hot_commit_id_o             (lsu_hot_commit_id_o),
        .hot_ticket_valid_o          (lsu_hot_ticket_valid),
        .reg_dtcm_bypass_lookahead_valid_o
                                      (lsu_dtcm_bypass_lookahead_valid_o),
        .reg_dtcm_bypass_lookahead_commit_id_o
                                      (lsu_dtcm_bypass_lookahead_commit_id_o),
        .reg_waddr_o                 (lsu_reg_waddr),
        .commit_id_o                 (lsu_commit_id),

        // AXI4-Full interface connection
        .M_AXI_AWID   (M_AXI_AWID),
        .M_AXI_AWADDR (M_AXI_AWADDR),
        .M_AXI_AWLEN  (M_AXI_AWLEN),
        .M_AXI_AWSIZE (M_AXI_AWSIZE),
        .M_AXI_AWBURST(M_AXI_AWBURST),
        .M_AXI_AWLOCK (M_AXI_AWLOCK),
        .M_AXI_AWCACHE(M_AXI_AWCACHE),
        .M_AXI_AWPROT (M_AXI_AWPROT),
        .M_AXI_AWQOS  (M_AXI_AWQOS),
        .M_AXI_AWVALID(M_AXI_AWVALID),
        .M_AXI_AWREADY(M_AXI_AWREADY),
        .M_AXI_WDATA  (M_AXI_WDATA),
        .M_AXI_WSTRB  (M_AXI_WSTRB),
        .M_AXI_WLAST  (M_AXI_WLAST),
        .M_AXI_WVALID (M_AXI_WVALID),
        .M_AXI_WREADY (M_AXI_WREADY),
        .M_AXI_BID    (M_AXI_BID),
        .M_AXI_BRESP  (M_AXI_BRESP),
        .M_AXI_BVALID (M_AXI_BVALID),
        .M_AXI_BREADY (M_AXI_BREADY),
        .M_AXI_ARID   (M_AXI_ARID),
        .M_AXI_ARADDR (M_AXI_ARADDR),
        .M_AXI_ARLEN  (M_AXI_ARLEN),
        .M_AXI_ARSIZE (M_AXI_ARSIZE),
        .M_AXI_ARBURST(M_AXI_ARBURST),
        .M_AXI_ARLOCK (M_AXI_ARLOCK),
        .M_AXI_ARCACHE(M_AXI_ARCACHE),
        .M_AXI_ARPROT (M_AXI_ARPROT),
        .M_AXI_ARQOS  (M_AXI_ARQOS),
        .M_AXI_ARVALID(M_AXI_ARVALID),
        .M_AXI_ARREADY(M_AXI_ARREADY),
        .M_AXI_RID    (M_AXI_RID),
        .M_AXI_RDATA  (M_AXI_RDATA),
        .M_AXI_RRESP  (M_AXI_RRESP),
        .M_AXI_RLAST  (M_AXI_RLAST),
        .M_AXI_RVALID (M_AXI_RVALID),
        .M_AXI_RREADY (M_AXI_RREADY)
    );

    // 算术逻辑单元模块例化
    exu_alu #(
        .ENABLE_RV64(ENABLE_RV64),
        .ENABLE_ZBA (ENABLE_ZBA),
        .ENABLE_ZBB (ENABLE_ZBB),
        .ENABLE_ZBS (ENABLE_ZBS),
        .COMPACT_STAGE3_WADDR(STAGE3_INTERLOCKED)
    ) u_alu (
        .rst_n                  (rst_n),
        .req_alu_i              (req_alu_exec),
        .hazard_stall_i         (hazard_stall_i),         // 来自 HDU 的冒险 stall 信号
        // bypass_data_op1/2 已在 exu_bypass_bank 中以两级 LUT 折叠原始操作数，
        // 直接送入 ALU 可消除 exu_alu 内部第三级旁路选择器的组合级数
        .alu_op1_i              (bypass_data_op1),
        .alu_op2_i              (bypass_data_op2),
        .alu_op_info_i          (alu_op_info_i),
        .alu_result_sel_i       (alu_result_sel_i),
        .alu_rd_i               (reg_waddr_i),
        .commit_id_i            (commit_id_i),
        .alu_pass_op1_i         (1'b0),
        .alu_pass_op2_i         (1'b0),
        .alu_result_bypass_op1_i(bypass_data_op1),
        .alu_result_bypass_op2_i(bypass_data_op2),
        .wb_ready_i             (alu_wb_ready_i),
        .reg_we_i               (reg_we_i),
        .arch_result_ticket_valid_i(stage3_issue_ticket_valid_i),
        .alu_stall_o            (alu_stall),
        .int_assert_i           (int_assert_i),
        // 连接misaligned_fetch信号
        .misaligned_fetch_i     (link_misaligned_bru),
        .result_o               (alu_reg_wdata_o),
        .agu_forward_result_o   (alu_agu_forward_data),
        .agu_forward_valid_o    (alu_agu_forward_valid_o),
        .bypass_valid_o         (alu_bypass_valid_o),
        .agu_forward_arch_valid_o(alu_agu_forward_arch_valid_o),
        .compare_eq_o           (alu_compare_eq),
        .compare_lt_signed_o    (alu_compare_lt_signed),
        .compare_lt_unsigned_o  (alu_compare_lt_unsigned),
        .reg_we_o               (alu_reg_we_o),
        .reg_waddr_o            (alu_reg_waddr_o),
        .commit_id_o            (alu_commit_id)
    );

    // 分支单元模块例化 - 使用从顶层接收的dispatch信号
    exu_bru #(
        .PIPELINE_STAGES     (PIPELINE_STAGES),
        .ENABLE_C           (ENABLE_C),
        .ENABLE_BPU_LEGACY  (ENABLE_BPU_LEGACY),
        .ENABLE_BPU_ENHANCED(ENABLE_BPU_ENHANCED)
    ) u_bru (
        .rst_n                (rst_n),
        .req_bjp_i            (req_bjp_i),
        .bjp_op_jal_i         (bjp_op_jal_i),
        .bjp_op_beq_i         (bjp_op_beq_i),
        .bjp_op_bne_i         (bjp_op_bne_i),
        .bjp_op_blt_i         (bjp_op_blt_i),
        .bjp_op_bltu_i        (bjp_op_bltu_i),
        .bjp_op_bge_i         (bjp_op_bge_i),
        .bjp_op_bgeu_i        (bjp_op_bgeu_i),
        .bjp_op_jalr_i        (bjp_op_jalr_i),
        .is_pred_branch_i     (is_pred_branch_i),       // 预测分支指令标志输入
        .is_pred_jalr_i       (is_pred_jalr_i),
        .pred_target_i        (pred_target_i),
        .pred_taken_i         (pred_taken_i),
        // 信号
        .bjp_adder_result_i   (bjp_adder_result_i),
        .inst_i               (inst_i),
        .inst_len_2_i         (inst_len_2_i),
        .dec_imm_i            (dec_imm_i),
        .bp_update_pc_i       (inst_addr_i),
        .reg1_rdata_i         (reg1_rdata_i),
        .bjp_pass_op1_i       (bjp_pass_op1),
        .bjp_bypass_data_op1_i(bypass_data_op1),
        .cond_branch_taken_i  (cond_branch_taken),
        .sys_op_fence_i       (sys_op_fence_i),
        .int_assert_i         (int_assert_i),
        .jump_flag_o          (bru_jump_flag),
        .flush_flag_o         (bru_flush_flag),
        .jump_addr_o          (bru_jump_addr),
        .jump_sequential_addr_o(bru_jump_sequential_addr),
        .ifu_generic_redirect_o(bru_ifu_generic_redirect),
        .cond_taken_redirect_o(bru_cond_taken_redirect),
        .cond_rollback_redirect_o(bru_cond_rollback_redirect),
        .bp_update_valid_o    (bru_bp_update_valid),
        .bp_update_pc_o       (bru_bp_update_pc),
        .bp_update_taken_o    (bru_bp_update_taken),
        .bp_update_static_taken_o(bru_bp_update_static_taken),
        .bp_update_backward_o (bru_bp_update_backward),
        .jalr_update_valid_o  (bru_jalr_update_valid),
        .jalr_update_pc_o     (bru_jalr_update_pc),
        .jalr_update_target_o (bru_jalr_update_target),
        .bp_enh_update_valid_o(bru_bp_enh_update_valid),
        .bp_enh_update_pc_o   (bru_bp_enh_update_pc),
        .bp_enh_update_target_o(bru_bp_enh_update_target),
        .bp_enh_update_next_o (bru_bp_enh_update_next),
        .bp_enh_update_kind_o (bru_bp_enh_update_kind),
        .bp_enh_update_taken_o(bru_bp_enh_update_taken),
        // 连接misaligned_fetch信号
        .misaligned_fetch_o   (misaligned_fetch_bru),
        .link_misaligned_o    (link_misaligned_bru)
    );

    // CSR处理单元模块例化
    exu_csr_unit u_csr_unit (
        .clk         (clk),
        .rst_n       (rst_n),
        .req_csr_i   (req_csr_i),
        .csr_op1_i   (csr_op1_i),
        .csr_csrrw_i (csr_csrrw_i),
        .csr_csrrs_i (csr_csrrs_i),
        .csr_csrrc_i (csr_csrrc_i),
        .csr_rdata_i (csr_rdata_i),
        .commit_id_i (commit_id_i),
        .csr_we_i    (csr_we_i),
        .csr_reg_we_i(reg_we_i),
        .csr_waddr_i (csr_waddr_i),
        .reg_waddr_i (reg_waddr_i),
        .wb_ready_i  (csr_wb_ready_i),
        .csr_stall_o (csr_stall),
        .int_assert_i(int_assert_i),
        .csr_wdata_o (csr_wdata_o),
        .csr_we_o    (csr_we_o),
        .csr_waddr_o (csr_waddr_o),
        .reg_wdata_o (csr_reg_wdata_o),
        .reg_waddr_o (csr_reg_waddr_o),
        .commit_id_o (csr_commit_id_o),
        .csr_reg_we_o(csr_reg_we_o)
    );

    // 乘法单元
    exu_mul #(
        // 热缓存配置是仓库用于 CoreMark 的吞吐构建，保持其并行快速低位乘法器不变
        // 同时允许默认面积配置复用一个 DSP
        .AREA_OPT(!ENABLE_LSU_HOT_CACHE),
        // P3 保留正常寄存的 EX 到 WBU 结果位置，但不需要 RV32 迭代控制状态机
        .SINGLE_CYCLE_RV32(STAGE3_INTERLOCKED && !ENABLE_RV64),
        .COMPACT_STAGE3_WADDR(STAGE3_INTERLOCKED),
        .ENABLE_ZBC          (ENABLE_ZBC)
    ) u_mul (
        .clk                    (clk),
        .rst_n                  (rst_n),
        .wb_ready               (mul_wb_ready_i),
        .reg_waddr_i            (reg_waddr_i),
        .reg1_rdata_i           (mul_op1_i),
        .reg2_rdata_i           (mul_op2_i),
        .commit_id_i            (mul_commit_id_i),
        .stage3_ticket_valid_i  (STAGE3_INTERLOCKED &&
                                 stage3_issue_ticket_valid_i),
        .req_mul_i              (req_mul_i),
        .mul_op_mul_i           (mul_op_mul_i),
        .mul_op_mulh_i          (mul_op_mulh_i),
        .mul_op_mulhsu_i        (mul_op_mulhsu_i),
        .mul_op_mulhu_i         (mul_op_mulhu_i),
        .mul_op_clmul_i         (mul_op_clmul_i),
        .mul_op_clmulh_i        (mul_op_clmulh_i),
        .mul_op_clmulr_i        (mul_op_clmulr_i),
        .mul_pass_op1_i         (mul_pass_op1),
        .mul_pass_op2_i         (mul_pass_op2),
        .alu_result_bypass_op1_i(bypass_data_op1),
        .alu_result_bypass_op2_i(bypass_data_op2),
        .int_assert_i           (int_assert_i),
        .mul_stall_flag_o       (mul_stall_flag),
        .reg_wdata_o            (mul_reg_wdata),
        .reg_we_o               (mul_reg_we),
        .reg_waddr_o            (mul_reg_waddr),
        .commit_id_o            (mul_commit_id),
        .stage3_ticket_valid_o  (mul_ticket_valid),
        .normal_mul_bypass_valid_o(mul_normal_bypass_valid),
        .normal_mul_bypass_commit_id_o(mul_normal_bypass_commit_id),
        .zbc_bypass_valid_o     (mul_zbc_bypass_valid),
        .zbc_bypass_commit_id_o (mul_zbc_bypass_commit_id)
    );

    // 除法单元
    exu_div #(
        .COMPACT_STAGE3_WADDR(STAGE3_INTERLOCKED)
    ) u_div (
        .clk             (clk),
        .rst_n           (rst_n),
        .wb_ready        (div_wb_ready_i),
        .reg_waddr_i     (reg_waddr_i),
        .reg1_rdata_i    (div_op1_i),
        .reg2_rdata_i    (div_op2_i),
        .commit_id_i     (div_commit_id_i),
        .stage3_ticket_valid_i(STAGE3_INTERLOCKED &&
                               stage3_issue_ticket_valid_i),
        .req_div_i       (req_div_i),
        .div_op_div_i    (div_op_div_i),
        .div_op_divu_i   (div_op_divu_i),
        .div_op_rem_i    (div_op_rem_i),
        .div_op_remu_i   (div_op_remu_i),
        .div_op_word_i   (div_op_word_i),
        .int_assert_i    (int_assert_i),
        .div_stall_flag_o(div_stall_flag),
        .reg_wdata_o     (div_reg_wdata),
        .reg_we_o        (div_reg_we),
        .reg_waddr_o     (div_reg_waddr),
        .commit_id_o     (div_commit_id),
        .stage3_ticket_valid_o(div_ticket_valid)
    );

    assign mul_reg_wdata_o = mul_reg_wdata;
    assign mul_reg_we_o    = mul_reg_we;
    assign mul_reg_waddr_o = mul_reg_waddr;
    assign mul_commit_id_o = mul_commit_id;
    assign mul_ticket_valid_o = mul_ticket_valid;

    assign div_reg_wdata_o = div_reg_wdata;
    assign div_reg_we_o    = div_reg_we;
    assign div_reg_waddr_o = div_reg_waddr;
    assign div_commit_id_o = div_commit_id;
    assign div_ticket_valid_o = div_ticket_valid;
    assign alu_commit_id_o = alu_commit_id;
    assign lsu_pending_ticket_valid_o = lsu_pending_ticket_valid;
    assign lsu_hot_ticket_valid_o = lsu_hot_ticket_valid;

    // CSR 不携带多周期结果数据，dispatch 会保持 CSR 请求直到 WBU 接收
    // 因此发射周期保存的提交编号就是该 CSR 写回结果对应的编号
    assign csr_ticket_valid_o = STAGE3_INTERLOCKED &&
                                stage3_issue_ticket_valid_i;

    assign mem_stall_o = lsu_mem_stall;
    assign mem_store_busy_o = lsu_mem_busy;
    assign stall_flag_o    = mul_stall_flag | div_stall_flag | alu_stall |
                             csr_stall | lsu_mem_stall;
    assign jump_flag_o     = bru_jump_flag || int_jump_i;
    // 中断仍参与取消事件，其地址只在 IFU 的独立中断输入使用
    assign flush_flag_o    = bru_flush_flag || int_jump_i;
    assign bru_jump_flag_o = bru_jump_flag;
    assign bru_jump_addr_o = bru_jump_addr;
    assign bru_ifu_generic_redirect_o = bru_ifu_generic_redirect;
    assign bru_cond_taken_redirect_o = bru_cond_taken_redirect;
    assign bru_cond_rollback_redirect_o = bru_cond_rollback_redirect;
    assign jump_sequential_addr_o = bru_jump_sequential_addr;
    // 后向分支标志始终打拍输出，供增强 BPU 循环预测器及传统 BPU 使用
    always_ff @(posedge clk) begin
        bp_update_backward_r <= bru_bp_update_backward;
    end
    assign bp_update_backward_o = bp_update_backward_r;

    // 传统 BPU 更新打拍寄存器仅在未启用增强 BPU 时生成，避免增强模式下浪费约百个触发器
    generate
        if (!ENABLE_BPU_ENHANCED) begin : gen_legacy_bp_update_pipe
            logic                        bp_update_valid_r;
            logic [`INST_ADDR_WIDTH-1:0] bp_update_pc_r;
            logic                        bp_update_taken_r;
            logic                        bp_update_static_taken_r;
            logic                        jalr_update_valid_r;
            logic [`INST_ADDR_WIDTH-1:0] jalr_update_pc_r;
            logic [`INST_ADDR_WIDTH-1:0] jalr_update_target_r;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    bp_update_valid_r   <= 1'b0;
                    jalr_update_valid_r <= 1'b0;
                end else begin
                    bp_update_valid_r   <= bru_bp_update_valid;
                    jalr_update_valid_r <= bru_jalr_update_valid;
                end
            end

            always_ff @(posedge clk) begin
                bp_update_pc_r           <= bru_bp_update_pc;
                bp_update_taken_r        <= bru_bp_update_taken;
                bp_update_static_taken_r <= bru_bp_update_static_taken;
                jalr_update_pc_r         <= bru_jalr_update_pc;
                jalr_update_target_r     <= bru_jalr_update_target;
            end

            assign bp_update_valid_o        = bp_update_valid_r;
            assign bp_update_pc_o           = bp_update_pc_r;
            assign bp_update_taken_o        = bp_update_taken_r;
            assign bp_update_static_taken_o = bp_update_static_taken_r;
            assign jalr_update_valid_o      = jalr_update_valid_r;
            assign jalr_update_pc_o         = jalr_update_pc_r;
            assign jalr_update_target_o     = jalr_update_target_r;
        end else begin : gen_no_legacy_bp_update_pipe
            assign bp_update_valid_o        = 1'b0;
            assign bp_update_pc_o           = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_update_taken_o        = 1'b0;
            assign bp_update_static_taken_o = 1'b0;
            assign jalr_update_valid_o      = 1'b0;
            assign jalr_update_pc_o         = {`INST_ADDR_WIDTH{1'b0}};
            assign jalr_update_target_o     = {`INST_ADDR_WIDTH{1'b0}};
        end
    endgenerate

    generate
        if (ENABLE_BPU_ENHANCED) begin : gen_enhanced_bp_update_pipe
            logic                        bp_enh_update_valid_r;
            logic [`INST_ADDR_WIDTH-1:0] bp_enh_update_pc_r;
            logic [`INST_ADDR_WIDTH-1:0] bp_enh_update_target_r;
            logic [`INST_ADDR_WIDTH-1:0] bp_enh_update_next_r;
            logic [`BP_KIND_WIDTH-1:0]   bp_enh_update_kind_r;
            logic                        bp_enh_update_taken_r;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    bp_enh_update_valid_r <= 1'b0;
                end else begin
                    bp_enh_update_valid_r <= bru_bp_enh_update_valid;
                end
            end

            always_ff @(posedge clk) begin
                bp_enh_update_pc_r <= bru_bp_enh_update_pc;
                bp_enh_update_target_r <= bru_bp_enh_update_target;
                bp_enh_update_next_r <= bru_bp_enh_update_next;
                bp_enh_update_kind_r <= bru_bp_enh_update_kind;
                bp_enh_update_taken_r <= bru_bp_enh_update_taken;
            end

            assign bp_enh_update_valid_o = bp_enh_update_valid_r;
            assign bp_enh_update_pc_o = bp_enh_update_pc_r;
            assign bp_enh_update_target_o = bp_enh_update_target_r;
            assign bp_enh_update_next_o = bp_enh_update_next_r;
            assign bp_enh_update_kind_o = bp_enh_update_kind_r;
            assign bp_enh_update_taken_o = bp_enh_update_taken_r;
        end else begin : gen_no_enhanced_bp_update_pipe
            assign bp_enh_update_valid_o = 1'b0;
            assign bp_enh_update_pc_o = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_target_o = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_next_o = {`INST_ADDR_WIDTH{1'b0}};
            assign bp_enh_update_kind_o = `BPKIND_INVALID;
            assign bp_enh_update_taken_o = 1'b0;
        end
    endgenerate

    // 将SYS操作信号连接到输出
    assign exu_op_ecall_o     = sys_op_ecall_i;
    assign exu_op_ebreak_o    = sys_op_ebreak_i;
    assign exu_op_mret_o      = sys_op_mret_i;

    assign misaligned_load_o  = req_mem_i && mem_misaligned_load_i;
    assign misaligned_store_o = req_mem_i && mem_misaligned_store_i;

    // misaligned_fetch信号输出
    assign misaligned_fetch_o = misaligned_fetch_bru;

endmodule
