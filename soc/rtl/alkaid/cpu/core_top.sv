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

// alkaid处理器核顶层模块
// 顶层连接取指、译码、发射、执行、写回和异常处理单元
// 参数只选择已有功能块；未启用功能由 generate 隔离，基础模式不会增加逻辑
// 高扇出控制信号以窄有效状态跨模块传递，减少长组合路径并保持流水级行为清晰
module core_top #(
    parameter bit ENABLE_RV64            = 1'b0,
    parameter int PIPELINE_STAGES        = 5,
    parameter bit ENABLE_ZBA             = 1'b0,
    parameter bit ENABLE_ZBB             = 1'b0,
    parameter bit ENABLE_ZBS             = 1'b0,
    parameter bit ENABLE_ZBC             = 1'b0,
    parameter bit ENABLE_C               = 1'b0,
    parameter bit ENABLE_A               = 1'b0,
    parameter bit ENABLE_MISALIGNED_DATA = 1'b0,
    parameter bit ENABLE_LSU_HOT_CACHE   = 1'b0,
    // 固定一拍 DTCM 完成预测仅在 M1 直达本地存储器时有效
    // 启用互连缓存或乒乓寄存级后，读返回延迟不再固定，模块改用普通 LSU 完成路径
    parameter bit ENABLE_DTCM_LOAD_LOOKAHEAD = 1'b0,
    // 紧凑默认配置在 EXU 解析分支并省略遗留预测器；需要遗留 BPU 的配置仍可显式覆盖该参数
    parameter bit ENABLE_BPU_LEGACY      = ENABLE_LSU_HOT_CACHE,
    parameter int LSU_HOT_CACHE_DEPTH    = 2,
    parameter int LSU_HOT_CACHE_WAYS     = 1,
    parameter int BPU_BHT_ENTRIES        = 32,
    parameter bit ENABLE_BPU_LOOP_PRED   = 1'b1,
    parameter int BPU_LOOP_ENTRIES       = 8,
    parameter int BPU_LOOP_TAG_WIDTH     = 10,
    parameter int BPU_LOOP_COUNT_WIDTH   = 5,
    parameter bit ENABLE_BPU_CORR_PRED   = 1'b1,
    parameter int BPU_CORR_HISTORY_ENTRIES = 32,
    parameter int BPU_CORR_HISTORY_BITS  = 2,
    parameter int BPU_CORR_PHT_ENTRIES   = 128,
    parameter int BPU_JALR_ENTRIES       = 8,
    parameter int BPU_RAS_DEPTH          = 2,
    parameter bit ENABLE_BPU_ENHANCED    = 1'b0,
    parameter bit ENABLE_BPU_TAGE        = 1'b0,
    parameter int BPU_BTB_SETS           = 128,
    parameter int BPU_GSHARE_ENTRIES     = 256,
    parameter int BPU_GHR_BITS           = 2, // 保留参数以兼容外部构建脚本（增强型 BPU 已裁剪外部 GHR 通路）
    parameter int BPU_ENH_RAS_DEPTH      = 2,
    parameter int BPU_TAGE_TABLES        = 4,
    parameter int BPU_TAGE_ENTRIES       = 128,
    parameter int BPU_TAGE_TAG_WIDTH     = 7,
    parameter int BPU_TAGE_HIST0         = 4,
    parameter int BPU_TAGE_HIST1         = 8,
    parameter int BPU_TAGE_HIST2         = 12,
    parameter int BPU_TAGE_HIST3         = 16,
    parameter bit ENABLE_JTAG_DM         = `ENABLE_JTAG_DM
) (

    input  wire                             clk,
    input  wire                             rst_n,
    input  wire                             boot_sel_i,       // 启动介质选择：1=BootROM，0=ITCM
    // 外部CLINT接口 - 由SoC层实例化
    input  wire [`INST_ADDR_WIDTH-1:0]      clint_int_addr_i,
    input  wire                             clint_int_jump_i,
    input  wire                             clint_int_assert_i,

    output wire [`INST_ADDR_WIDTH-1:0]      clint_inst_addr_o,
    output wire [`INST_DATA_WIDTH-1:0]      clint_inst_data_o,
    output wire                             clint_inst_valid_o,
    output wire                             clint_inst_len_2_o,
    output wire                             clint_jump_flag_o,
    output wire [`INST_ADDR_WIDTH-1:0]      clint_jump_addr_o,
    output wire [`CU_BUS_WIDTH-1:0]         clint_stall_flag_o,
    output wire                             clint_atom_opt_busy_o,
    output wire                             clint_sys_op_ecall_o,
    output wire                             clint_sys_op_ebreak_o,
    output wire                             clint_sys_op_mret_o,
    output wire                             clint_illegal_inst_o,
    output wire                             clint_misaligned_load_o,
    output wire                             clint_misaligned_store_o,
    output wire                             clint_misaligned_fetch_o,
    output wire                             clint_exu_stall_o,

    input  wire                             clint_we_i,
    input  wire [`BUS_ADDR_WIDTH-1:0]       clint_waddr_i,
    input  wire [`BUS_ADDR_WIDTH-1:0]       clint_raddr_i,
    input  wire [`REG_DATA_WIDTH-1:0]       clint_data_i,
    output wire [`REG_DATA_WIDTH-1:0]       clint_data_o,
    output wire [`REG_DATA_WIDTH-1:0]       clint_csr_mtvec_o,
    output wire [`REG_DATA_WIDTH-1:0]       clint_csr_mepc_o,
    output wire [`REG_DATA_WIDTH-1:0]       clint_csr_mstatus_o,
    output wire [`REG_DATA_WIDTH-1:0]       clint_csr_mie_o,
    input  wire [                      7:0] irq_sources,      // 中断ID

    // M0 AXI4-Full interface - IFU instruction fetch
    output wire [`BUS_ID_WIDTH-1:0]         M0_AXI_ARID,
    output wire [`INST_ADDR_WIDTH-1:0]      M0_AXI_ARADDR,
    output wire [7:0]                       M0_AXI_ARLEN,
    output wire [2:0]                       M0_AXI_ARSIZE,
    output wire [1:0]                       M0_AXI_ARBURST,
    output wire                             M0_AXI_ARLOCK,
    output wire [3:0]                       M0_AXI_ARCACHE,
    output wire [2:0]                       M0_AXI_ARPROT,
    output wire [3:0]                       M0_AXI_ARQOS,
    output wire                             M0_AXI_ARVALID,
    input  wire                             M0_AXI_ARREADY,
    input  wire [`BUS_ID_WIDTH-1:0]         M0_AXI_RID,
    input  wire [`BUS_DATA_WIDTH-1:0]       M0_AXI_RDATA,
    input  wire [1:0]                       M0_AXI_RRESP,
    input  wire                             M0_AXI_RLAST,
    input  wire                             M0_AXI_RVALID,
    output wire                             M0_AXI_RREADY,

    // M1 AXI4-Full interface - EXU data access
    output wire [`BUS_ID_WIDTH-1:0]         M1_AXI_AWID,
    output wire [`BUS_ADDR_WIDTH-1:0]       M1_AXI_AWADDR,
    output wire [7:0]                       M1_AXI_AWLEN,
    output wire [2:0]                       M1_AXI_AWSIZE,
    output wire [1:0]                       M1_AXI_AWBURST,
    output wire                             M1_AXI_AWLOCK,
    output wire [3:0]                       M1_AXI_AWCACHE,
    output wire [2:0]                       M1_AXI_AWPROT,
    output wire [3:0]                       M1_AXI_AWQOS,
    output wire                             M1_AXI_AWVALID,
    input  wire                             M1_AXI_AWREADY,
    output wire [`BUS_DATA_WIDTH-1:0]       M1_AXI_WDATA,
    output wire [(`BUS_DATA_WIDTH/8)-1:0]   M1_AXI_WSTRB,
    output wire                             M1_AXI_WLAST,
    output wire                             M1_AXI_WVALID,
    input  wire                             M1_AXI_WREADY,
    input  wire [`BUS_ID_WIDTH-1:0]         M1_AXI_BID,
    input  wire [1:0]                       M1_AXI_BRESP,
    input  wire                             M1_AXI_BVALID,
    output wire                             M1_AXI_BREADY,
    output wire [`BUS_ID_WIDTH-1:0]         M1_AXI_ARID,
    output wire [`BUS_ADDR_WIDTH-1:0]       M1_AXI_ARADDR,
    output wire [7:0]                       M1_AXI_ARLEN,
    output wire [2:0]                       M1_AXI_ARSIZE,
    output wire [1:0]                       M1_AXI_ARBURST,
    output wire                             M1_AXI_ARLOCK,
    output wire [3:0]                       M1_AXI_ARCACHE,
    output wire [2:0]                       M1_AXI_ARPROT,
    output wire [3:0]                       M1_AXI_ARQOS,
    output wire                             M1_AXI_ARVALID,
    input  wire                             M1_AXI_ARREADY,
    input  wire [`BUS_ID_WIDTH-1:0]         M1_AXI_RID,
    input  wire [`BUS_DATA_WIDTH-1:0]       M1_AXI_RDATA,
    input  wire [1:0]                       M1_AXI_RRESP,
    input  wire                             M1_AXI_RLAST,
    input  wire                             M1_AXI_RVALID,
    output wire                             M1_AXI_RREADY,

    // ITCM 直连只读接口（单周期零气泡取指）
    output wire                             itcm_req_o,       // ITCM 读请求有效
    output wire [`ITCM_ADDR_WIDTH-1:0]      itcm_addr_o,      // ITCM 局部字节地址
    input  wire                             itcm_gnt_i,       // ITCM 读请求授权
    input  wire [`BUS_DATA_WIDTH-1:0]       itcm_rdata_i,     // ITCM 读返回数据
    input  wire                             itcm_rvalid_i,    // ITCM 读返回有效

    // DTCM 直连读写接口（单周期零气泡访存）
    output wire                             dtcm_re_o,        // DTCM 读使能
    output wire [`DTCM_ADDR_WIDTH-1:0]      dtcm_raddr_o,     // DTCM 读局部字节地址
    input  wire [`BUS_DATA_WIDTH-1:0]       dtcm_rdata_i,     // DTCM 读返回数据
    input  wire                             dtcm_rvalid_i,    // DTCM 读返回有效
    output wire                             dtcm_we_o,        // DTCM 写使能
    output wire [(`BUS_DATA_WIDTH/8)-1:0]   dtcm_wstrb_o,     // DTCM 写字节掩码
    output wire [`DTCM_ADDR_WIDTH-1:0]      dtcm_waddr_o,     // DTCM 写局部字节地址
    output wire [`BUS_DATA_WIDTH-1:0]       dtcm_wdata_o,     // DTCM 写数据
    input  wire                             dtcm_gnt_i,       // DTCM 访存授权
    input  wire                             dtcm_axi_rd_busy_i, // DTCM AXI 后门读忙标志（抑制发射级提前读）

    // 片上调试接口（连接 jtag_dm，ENABLE_JTAG_DM=0 时由顶层绑零）
    input  wire                             dbg_halt_req_i,    // 调试暂停请求
    input  wire                             dbg_resume_req_i,  // 调试恢复脉冲
    input  wire                             dbg_resethaltreq_i,// 复位即暂停标志
    output wire                             dbg_halted_o,      // 核处于暂停态标志
    output wire                             dbg_resume_ack_o,  // 恢复执行应答脉冲
    input  wire                             dbg_gpr_we_i,      // 抽象指令写 GPR 使能
    input  wire [4:0]                       dbg_gpr_addr_i,    // 抽象指令 GPR 索引
    input  wire [31:0]                      dbg_gpr_wdata_i,   // 抽象指令 GPR 写数据
    output wire [31:0]                      dbg_gpr_rdata_o,   // 抽象指令 GPR 读数据
    input  wire                             dbg_csr_we_i,      // 抽象指令写 CSR 使能
    input  wire [11:0]                      dbg_csr_addr_i,    // 抽象指令 CSR 地址
    input  wire [31:0]                      dbg_csr_wdata_i,   // 抽象指令 CSR 写数据
    output wire [31:0]                      dbg_csr_rdata_o,   // 抽象指令 CSR 读数据
    input  wire                             dbg_progbuf_run_i, // 触发 Program Buffer 执行
    output wire                             dbg_progbuf_done_o,// Program Buffer 完成脉冲
    input  wire [31:0]                      dbg_progbuf0_i,    // Program Buffer 指令 0
    input  wire [31:0]                      dbg_progbuf1_i,    // Program Buffer 指令 1
    input  wire [31:0]                      dbg_progbuf2_i,    // Program Buffer 指令 2
    input  wire [31:0]                      dbg_progbuf3_i     // Program Buffer 指令 3
);

    generate
        if ((PIPELINE_STAGES < 3) || (PIPELINE_STAGES > 5)) begin : gen_invalid_pipeline_stages
            initial begin
                $fatal(1, "PIPELINE_STAGES must be one of 3, 4 or 5");
            end
        end
    endgenerate

    // P5 专用时序修复直接跟随增强 BPU 配置，使性能模式选择器保留在 BPU 参数中；
    // 普通 P3/P4 配置及 P5 基础预测器维持原有结构
    localparam bit P5_ENHANCED_BPU_MODE =
        (PIPELINE_STAGES == 5) && ENABLE_BPU_ENHANCED;

    // pc_reg模块输出信号
    logic [`INST_ADDR_WIDTH-1:0] pc_pc_o;

    // if_id模块输出信号
    logic [`INST_DATA_WIDTH-1:0] if_inst_o;
    logic [`INST_ADDR_WIDTH-1:0] if_inst_addr_o;
    logic if_inst_len_2_o;
    logic [`INST_DATA_WIDTH-1:0] if_int_flag_o;
    logic if_is_pred_branch_o;  // IFU 输出的预测条件分支标志
    logic if_is_pred_jalr_o;
    logic [`INST_ADDR_WIDTH-1:0] if_pred_target_o;
    logic if_pred_taken_o;

    // id模块输出信号
    logic [`INST_ADDR_WIDTH-1:0] idu_inst_addr_o;
    logic idu_inst_len_2_o;
    logic idu_reg_we_o;
    logic [`REG_ADDR_WIDTH-1:0] idu_reg_waddr_o;
    logic [`REG_ADDR_WIDTH-1:0] idu_reg1_raddr_o;
    logic [`REG_ADDR_WIDTH-1:0] idu_reg2_raddr_o;
    logic [`REG_ADDR_WIDTH-1:0] idu_next_reg_waddr_o;
    logic [`REG_ADDR_WIDTH-1:0] idu_next_reg1_raddr_o;
    logic [`REG_ADDR_WIDTH-1:0] idu_next_reg2_raddr_o;
    logic idu_csr_we_o;
    logic [`REG_DATA_WIDTH-1:0] idu_csr_rdata_o;
    logic [`REG_DATA_WIDTH-1:0] idu_dec_imm_o;
    logic [`DECINFO_WIDTH-1:0] idu_dec_info_bus_o;
    logic idu_is_pred_branch_o;  // IDU 输出的预测条件分支标志
    logic idu_is_pred_jalr_o;
    logic [`INST_ADDR_WIDTH-1:0] idu_pred_target_o;
    logic idu_pred_taken_o;
    // rs1/rs2读使能信号
    logic idu_rs1_re_o;
    logic idu_rs2_re_o;
    logic [`EX_INFO_BUS_WIDTH-1:0] idu_ex_info_bus_o;  // IDU ex_info_bus信号
    logic idu_irs_stall_flag_o;
    // exu模块输出信号
    logic exu_stall_flag_o;
    logic exu_jump_flag_o;
    logic exu_flush_flag_o;
    logic exu_bru_jump_flag_o;
    logic [`INST_ADDR_WIDTH-1:0] exu_bru_jump_addr_o;
    logic exu_bru_ifu_generic_redirect_o;
    logic exu_bru_cond_taken_redirect_o;
    logic exu_bru_cond_rollback_redirect_o;
    logic [`INST_ADDR_WIDTH-1:0] exu_jump_sequential_addr_o;
    logic exu_bp_update_valid_o;
    logic [`INST_ADDR_WIDTH-1:0] exu_bp_update_pc_o;
    logic exu_bp_update_taken_o;
    logic exu_bp_update_static_taken_o;
    logic exu_bp_update_backward_o;
    logic exu_jalr_update_valid_o;
    logic [`INST_ADDR_WIDTH-1:0] exu_jalr_update_pc_o;
    logic [`INST_ADDR_WIDTH-1:0] exu_jalr_update_target_o;
    logic exu_bp_enh_update_valid_o;
    logic [`INST_ADDR_WIDTH-1:0] exu_bp_enh_update_pc_o;
    logic [`INST_ADDR_WIDTH-1:0] exu_bp_enh_update_target_o;
    logic [`INST_ADDR_WIDTH-1:0] exu_bp_enh_update_next_o;
    logic [`BP_KIND_WIDTH-1:0] exu_bp_enh_update_kind_o;
    logic exu_bp_enh_update_taken_o;
    logic [`REG_DATA_WIDTH-1:0] exu_csr_wdata_o;
    logic exu_csr_we_o;
    logic [`BUS_ADDR_WIDTH-1:0] exu_csr_waddr_o;

    // 系统操作信号
    logic exu_ecall_o;
    logic exu_ebreak_o;
    logic exu_mret_o;

    // CSR寄存器写数据信号
    logic [`REG_DATA_WIDTH-1:0] exu_csr_reg_wdata_o;
    logic [`REG_ADDR_WIDTH-1:0] exu_csr_reg_waddr_o;
    logic exu_csr_reg_we_o;  // csr_reg_we信号线
    logic exu_csr_ticket_valid_o;

    // EXU的Commit ID信号
    logic [`COMMIT_ID_WIDTH-1:0] exu_csr_commit_id_o;
    logic [`COMMIT_ID_WIDTH-1:0] exu_alu_commit_id_o;
    logic [`COMMIT_ID_WIDTH-1:0] exu_mul_commit_id_o;
    logic [`COMMIT_ID_WIDTH-1:0] exu_div_commit_id_o;
    logic [`COMMIT_ID_WIDTH-1:0] exu_lsu_commit_id_o;

    // EXU到WBU的数据通路信号
    logic [`REG_DATA_WIDTH-1:0] exu_alu_reg_wdata_o;
    logic exu_alu_reg_we_o;
    logic [`REG_ADDR_WIDTH-1:0] exu_alu_reg_waddr_o;
    logic exu_alu_ticket_valid_o;
    logic exu_alu_agu_forward_valid_o;
    logic [`BUS_ADDR_WIDTH-1:0] exu_alu_agu_forward_data_o;
    logic exu_alu_bypass_valid_o;
    logic exu_alu_agu_forward_arch_valid_o;

    logic [`REG_DATA_WIDTH-1:0] exu_mul_reg_wdata_o;
    logic exu_mul_reg_we_o;
    logic [`REG_ADDR_WIDTH-1:0] exu_mul_reg_waddr_o;
    logic exu_mul_ticket_valid_o;
    logic exu_mul_bypass_valid_o;
    logic [`COMMIT_ID_WIDTH-1:0] exu_mul_bypass_commit_id_o;

    logic [`REG_DATA_WIDTH-1:0] exu_div_reg_wdata_o;
    logic exu_div_reg_we_o;
    logic [`REG_ADDR_WIDTH-1:0] exu_div_reg_waddr_o;
    logic exu_div_ticket_valid_o;

    logic [`REG_DATA_WIDTH-1:0] exu_lsu_reg_wdata_o;
    logic [`REG_DATA_WIDTH-1:0] exu_lsu_bypass_bank_data_o;
    logic exu_lsu_reg_we_o;
    logic exu_lsu_bypass_hot_valid_o;
    logic exu_lsu_bypass_ticket_valid_o;
    logic [`REG_ADDR_WIDTH-1:0] exu_lsu_pending_reg_waddr_o;
    logic [`COMMIT_ID_WIDTH-1:0] exu_lsu_pending_commit_id_o;
    logic exu_lsu_pending_ticket_valid_o;
    logic [`REG_ADDR_WIDTH-1:0] exu_lsu_hot_reg_waddr_o;
    logic [`COMMIT_ID_WIDTH-1:0] exu_lsu_hot_commit_id_o;
    logic exu_lsu_hot_ticket_valid_o;
    logic exu_lsu_dtcm_bypass_lookahead_valid_o;
    logic [`COMMIT_ID_WIDTH-1:0] exu_lsu_dtcm_bypass_lookahead_commit_id_o;
    logic [`REG_ADDR_WIDTH-1:0] exu_lsu_reg_waddr_o;
    logic exu_lsu_hot_cache_ready_o;
    logic exu_lsu_hot_cache_meta_valid_o;
    logic [`BUS_ADDR_WIDTH-1:0] exu_lsu_hot_cache_meta_addr_o;
    logic exu_lsu_hot_cache_meta_way_o;
    logic exu_lsu_hot_cache_meta_clear_o;
    logic exu_lsu_hot_cache_meta_live_store_valid_o;
    logic [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
        exu_lsu_hot_cache_meta_live_store_beat_o;
    logic exu_lsu_hot_cache_meta_queued_store_valid_o;
    logic [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
        exu_lsu_hot_cache_meta_queued_store_beat_o;
    logic exu_lsu_hot_cache_meta_split_store_valid_o;
    logic [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
        exu_lsu_hot_cache_meta_split_store_beat_o;
    logic exu_lsu_hot_cache_meta_fill_valid_o;
    logic [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
        exu_lsu_hot_cache_meta_fill_beat_o;
    logic exu_lsu_hot_cache_meta_store_pending_valid_o;
    logic [`DTCM_ADDR_WIDTH-$clog2(`BUS_DATA_WIDTH/8)-1:0]
        exu_lsu_hot_cache_meta_store_pending_beat_o;
    logic exu_lsu_hot_cache_meta_full_clear_o;
    logic exu_lsu_hot_cache_meta_fill_preflight_o;

    // wbu输出信号
    logic [`REG_DATA_WIDTH-1:0] wbu_reg_wdata_o;
    logic wbu_reg_we_o;
    logic [`REG_ADDR_WIDTH-1:0] wbu_reg_waddr_o;
    logic [2:0] wbu_reg_wdata_src_sel_o;
    logic [7:0][`REG_DATA_WIDTH-1:0] wbu_reg_wdata_candidates_o;

    // WBU CSR输出信号
    logic [`REG_DATA_WIDTH-1:0] wbu_csr_wdata_o;
    logic wbu_csr_we_o;
    logic [`BUS_ADDR_WIDTH-1:0] wbu_csr_waddr_o;

    // regs模块输出信号
    logic [`REG_DATA_WIDTH-1:0] regs_rdata1_o;
    logic [`REG_DATA_WIDTH-1:0] regs_rdata1_raw_o;
    logic [`REG_DATA_WIDTH-1:0] regs_rdata2_o;

    // csr_reg模块输出信号
    logic [`REG_DATA_WIDTH-1:0] csr_data_o;

    // ctrl模块输出信号
    logic [`CU_BUS_WIDTH-1:0] ctrl_stall_flag_o;
    logic ctrl_jump_flag_o;
    logic [`INST_ADDR_WIDTH-1:0] ctrl_jump_addr_o;

    // 信号定义
    logic ifu_read_resp_error_o;
    logic exu_mem_stall_o;
    logic exu_mem_store_busy_o;
    logic dispatch_stall_flag_o;
    logic dispatch_long_inst_atom_lock_o;
    logic [`COMMIT_ID_WIDTH-1:0] hdu_long_inst_id_o;
    logic [`COMMIT_ID_WIDTH-1:0] wbu_commit_id_o;
    logic wbu_alu_ready_o;
    logic wbu_mul_ready_o;
    logic wbu_div_ready_o;
    logic wbu_csr_ready_o;
    // 显式声明原子操作忙信号，避免隐式定义
    logic atom_opt_busy;
    // 声明原子操作完成和流水控制所需的内部信号
    logic wbu_commit_valid_o;
    logic [`COMMIT_ID_WIDTH-1:0] dispatch_commit_id_o;
    logic dispatch_wb_alloc_valid_o;
    logic [`REG_ADDR_WIDTH-1:0] dispatch_wb_alloc_waddr_o;
    logic [`COMMIT_ID_WIDTH-1:0] dispatch_wb_alloc_commit_id_o;
    logic dispatch_wb_alloc_rollback_o;
    logic [`COMMIT_ID_WIDTH-1:0] dispatch_wb_alloc_rollback_commit_id_o;
    logic dispatch_wb_alloc_prewrite_inhibit_o;
    logic [`COMMIT_ID_WIDTH-1:0]
        dispatch_wb_alloc_prewrite_inhibit_commit_id_o;
    logic [(1 << `COMMIT_ID_WIDTH)-1:0] dispatch_stage3_arch_live_o;
    logic dispatch_stage3_tag_query_valid_o;
    logic [`COMMIT_ID_WIDTH-1:0] dispatch_stage3_tag_query_id_o;
    logic dispatch_stage3_tag_valid_o;
    logic [`REG_ADDR_WIDTH-1:0] dispatch_stage3_tag_waddr_o;
    logic dispatch_pipe_stage3_ticket_valid_o;

    // inst_valid相关信号定义
    logic if_inst_valid_o;  // IFU输出指令有效信号
    logic idu_inst_valid_o;  // IDU输出指令有效信号
    logic dispatch_inst_valid_o;  // dispatch输出流水线指令有效信号
    logic idu_illegal_inst_o;  // IDU输出非法指令信号
    logic [`INST_DATA_WIDTH-1:0] idu_inst_o;  // IDU输出非法指令内容
    logic exu_misaligned_load_o;  // EXU输出misaligned load信号
    logic exu_misaligned_store_o;  // EXU输出misaligned store信号
    logic dispatch_illegal_inst_o;  // dispatch输出非法指令信号
    logic misaligned_fetch_o;  // EXU输出misaligned fetch信号

    // 发射至 ALU 的控制字段
    logic [`REG_DATA_WIDTH-1:0] dispatch_alu_op1;
    logic [`REG_DATA_WIDTH-1:0] dispatch_alu_op2;
    logic dispatch_req_alu;
    logic [`ALU_OP_WIDTH-1:0] dispatch_alu_op_info;
    logic [`ALU_RESULT_SEL_WIDTH-1:0] dispatch_alu_result_sel;
    logic [`BYPASS_SRC_WIDTH-1:0] dispatch_bypass_src_op1;
    logic [`BYPASS_SRC_WIDTH-1:0] dispatch_bypass_src_op2;
    logic dispatch_bypass_bank_op1;
    logic dispatch_bypass_bank_op2;
    logic dispatch_alu_result_bank;
    logic exu_alu_bypass_bank_o;

    // 发射至分支单元的控制字段
    logic dispatch_req_bjp;
    logic dispatch_bjp_op_jal;
    logic dispatch_bjp_op_beq;
    logic dispatch_bjp_op_bne;
    logic dispatch_bjp_op_blt;
    logic dispatch_bjp_op_bltu;
    logic dispatch_bjp_op_bge;
    logic dispatch_bjp_op_bgeu;
    logic dispatch_bjp_op_jalr;
    logic [`INST_ADDR_WIDTH-1:0] dispatch_bjp_adder_result;
    logic [`INST_ADDR_WIDTH-1:0] dispatch_bpu_cond_recovery_pc;

    // 发射至乘法单元的控制字段
    logic dispatch_req_mul;
    logic [`REG_DATA_WIDTH-1:0] dispatch_mul_op1;
    logic [`REG_DATA_WIDTH-1:0] dispatch_mul_op2;
    logic dispatch_mul_op_mul;
    logic dispatch_mul_op_mulh;
    logic dispatch_mul_op_mulhsu;
    logic dispatch_mul_op_mulhu;
    logic dispatch_mul_op_clmul;
    logic dispatch_mul_op_clmulh;
    logic dispatch_mul_op_clmulr;
    logic [`COMMIT_ID_WIDTH-1:0] dispatch_mul_commit_id;

    // 发射至除法单元的控制字段
    logic dispatch_req_div;
    logic [`REG_DATA_WIDTH-1:0] dispatch_div_op1;
    logic [`REG_DATA_WIDTH-1:0] dispatch_div_op2;
    logic dispatch_div_op_div;
    logic dispatch_div_op_divu;
    logic dispatch_div_op_rem;
    logic dispatch_div_op_remu;
    logic dispatch_div_op_word;
    logic [`COMMIT_ID_WIDTH-1:0] dispatch_div_commit_id;

    // 发射至 CSR 单元的控制字段
    logic dispatch_req_csr;
    logic [`REG_DATA_WIDTH-1:0] dispatch_csr_op1;
    logic dispatch_csr_csrrw;
    logic dispatch_csr_csrrs;
    logic dispatch_csr_csrrc;
    logic dispatch_reg_we_o;
    logic [`REG_ADDR_WIDTH-1:0] dispatch_reg_waddr_o;
    logic dispatch_csr_we_o;
    logic [`INST_ADDR_WIDTH-1:0] dispatch_inst_addr_o;
    logic dispatch_inst_len_2_o;
    logic [`INST_DATA_WIDTH-1:0] dispatch_inst_o;  // 指令内容输出
    logic [`BUS_ADDR_WIDTH-1:0] dispatch_inst_csr_addr;
    logic [`CSR_READ_SEL_WIDTH-1:0] dispatch_csr_read_sel;
    logic [`REG_DATA_WIDTH-1:0] dispatch_bru_imm;
    assign dispatch_bru_imm =
        {{(`REG_DATA_WIDTH-12){dispatch_inst_o[31]}}, dispatch_inst_o[31:20]};

    // 发射至访存单元的控制字段
    logic dispatch_req_mem;
    logic [`COMMIT_ID_WIDTH-1:0] dispatch_mem_commit_id;
    logic dispatch_mem_op_lb;
    logic dispatch_mem_op_lh;
    logic dispatch_mem_op_lw;
    logic dispatch_mem_op_lbu;
    logic dispatch_mem_op_lhu;
    logic dispatch_mem_op_lwu;
    logic dispatch_mem_op_ld;
    logic dispatch_mem_op_load;
    logic dispatch_mem_op_store;
    logic dispatch_mem_op_sb;
    logic dispatch_mem_op_sh;
    logic dispatch_mem_op_sw;
    logic dispatch_mem_op_sd;
    logic dispatch_mem_op_amo;
    logic [`AMO_OP_WIDTH-1:0] dispatch_mem_amo_op;
    logic dispatch_mem_op_amo_d;
    logic [`BUS_ADDR_WIDTH-1:0] dispatch_mem_addr;
    logic [`REG_DATA_WIDTH-1:0] dispatch_mem_wdata;
    logic [(`BUS_DATA_WIDTH/8)-1:0] dispatch_mem_wmask;
    logic dispatch_mem_misaligned_load;
    logic dispatch_mem_misaligned_store;
    logic dispatch_lsu_hot_cache_hit;
    logic dispatch_lsu_hot_cache_way;

    // 发射至系统单元的控制字段
    logic dispatch_sys_op_nop;
    logic dispatch_sys_op_mret;
    logic dispatch_sys_op_ecall;
    logic dispatch_sys_op_ebreak;
    logic dispatch_sys_op_fence;
    logic dispatch_sys_op_dret;

    logic [`REG_DATA_WIDTH-1:0] dispatch_rs1_rdata;

    // 给dispatch和HDU的译码信息
    logic dis_is_pred_branch_o;
    logic dis_is_pred_jalr_o;
    logic [`INST_ADDR_WIDTH-1:0] dis_pred_target_o;
    logic dis_pred_taken_o;
    // 只有六种条件分支会产生“跳转”与“顺序执行”两种下一地址
    // JAL 和 JALR 不属于条件分支，不能使用下面的备用预测结果
    logic dispatch_direct_cond;
    assign dispatch_direct_cond = dispatch_req_bjp &&
                                (dispatch_bjp_op_beq  || dispatch_bjp_op_bne ||
                                 dispatch_bjp_op_blt  || dispatch_bjp_op_bltu ||
                                 dispatch_bjp_op_bge  || dispatch_bjp_op_bgeu);
    // 当前发射项是条件分支时，增强预测器额外保存与当前预测方向相反的预测结果
    // 该结果只来自已寄存的发射信息，不依赖执行阶段稍后得到的比较结果
    logic bpu_cond_recovery_valid;
    assign bpu_cond_recovery_valid = ENABLE_BPU_ENHANCED && !ENABLE_C &&
                                   dispatch_direct_cond;
    logic inst_valid;
    assign inst_valid = (ctrl_stall_flag_o == 0);
    logic inst_exu_valid;
    assign inst_exu_valid = dispatch_inst_valid_o && !dispatch_sys_op_nop;
    logic inst_clint_valid;
    assign inst_clint_valid = dispatch_inst_valid_o && !dis_is_pred_branch_o;
    logic jump_addr_valid;
    assign jump_addr_valid = (dispatch_req_bjp && dispatch_bjp_op_jal) || exu_jump_flag_o;
    // 固定 32 位增强预测器用两个单比特信号表示条件分支的方向预测错误
    // 发射级已向预测器查询另一种方向的地址，IFU 收到有效信号后使用该已保存的地址更新 PC
    // EXU 处于 stall 时不能更新 PC，因此两个有效信号也必须在 stall 期间保持为无效
    logic ifu_cond_taken_redirect;
    assign ifu_cond_taken_redirect =
        ENABLE_BPU_ENHANCED && !ENABLE_C &&
        exu_bru_cond_taken_redirect_o &&
        !exu_stall_flag_o;
    logic ifu_cond_rollback_redirect;
    assign ifu_cond_rollback_redirect =
        ENABLE_BPU_ENHANCED && !ENABLE_C &&
        exu_bru_cond_rollback_redirect_o &&
        !exu_stall_flag_o;
    // 通用 PC 更新只处理目标地址预测错误、JAL、JALR、fence 等未由上述两项处理的情况
    // 条件分支的方向预测错误已由专用输入更新 PC，不能同时触发通用 PC 更新
    logic ifu_bru_jump_flag;
    assign ifu_bru_jump_flag =
        (ENABLE_BPU_ENHANCED ?
            exu_bru_ifu_generic_redirect_o : exu_bru_jump_flag_o) &&
        !exu_stall_flag_o;
    // IFU 的通用 PC 修正输入只接收实际需要执行单元地址的情况
    // 固定宽度增强预测器的条件方向错误由 ifu_cond_* 专用输入处理，
    // 不能再让完整跳转信号参与通用 PC 选择，其他配置中
    // ifu_bru_jump_flag 等于原有跳转结果，因此保持原有行为
    logic ifu_bru_pc_redirect;
    assign ifu_bru_pc_redirect = ifu_bru_jump_flag;
    logic [`INST_ADDR_WIDTH-1:0] ifu_bru_jump_addr;
    assign ifu_bru_jump_addr =
        exu_bru_jump_addr_o;
    logic ifu_int_jump_flag;
    assign ifu_int_jump_flag = clint_int_jump_i && !exu_stall_flag_o;

    // 发现异常、中断或 MRET 后，本拍不再接收新的发射项；下一拍使用已登记的清除请求
    // 取消 IFU、IDU、HDU 和 WBU 中较新的指令
    // 四级和五级需要在 CLINT 完成异常 CSR 写入前停止新的发射。
    // 三级由专用异常保持状态处理，不使用这里的延迟控制。
    logic clint_raw_pending_req;
    assign clint_raw_pending_req =
        (PIPELINE_STAGES >= 4) && clint_int_assert_i;
    logic clint_deferred_flush_req;
    logic clint_issue_block_req;
    generate
        if (PIPELINE_STAGES >= 4) begin : gen_registered_clint_flush
            logic clint_deferred_flush_req_q;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    clint_deferred_flush_req_q <= 1'b0;
                end else if (!clint_deferred_flush_req_q &&
                             clint_raw_pending_req) begin
                    clint_deferred_flush_req_q <= 1'b1;
                end else if (clint_deferred_flush_req_q &&
                             clint_int_jump_i) begin
                    clint_deferred_flush_req_q <= 1'b0;
                end
            end

            assign clint_deferred_flush_req = clint_deferred_flush_req_q;
            assign clint_issue_block_req = clint_raw_pending_req ||
                                           clint_deferred_flush_req;
        end else begin : gen_direct_clint_flush
            assign clint_deferred_flush_req = 1'b0;
            assign clint_issue_block_req = 1'b0;
        end
    endgenerate
    // 该请求是各流水级应清除后续指令的唯一 CLINT 控制输入：P5 使用上一拍登记的状态，
    // 其余配置直接使用 CLINT 的待处理状态
    logic clint_pipeline_flush_req;
    assign clint_pipeline_flush_req = P5_ENHANCED_BPU_MODE ?
        clint_deferred_flush_req : clint_int_assert_i;

    // 五级流水无法在 CLINT 完成架构 CSR 更新前抵达异常处理程序
    // 如果移除两个中间寄存级，CLINT 仍在依次更新 MEPC、MSTATUS 和 MCAUSE 时，处理程序可能读取旧 mcause
    //
    // 三级配置只保留窄异常有效位，同步异常请求到达后立即保持 IF 响应无效
    // 寄存的异常有效位阻止跳转处理程序进入执行，直至最后一次 CLINT CSR 写入提交；MRET 序列较短，因此在 MSTATUS 更新时释放
    logic stage3_sync_trap_req;
    assign stage3_sync_trap_req =
        (PIPELINE_STAGES == 3) &&
        (dispatch_sys_op_ecall || dispatch_sys_op_ebreak ||
         dispatch_sys_op_mret || dispatch_illegal_inst_o ||
         exu_misaligned_load_o || exu_misaligned_store_o ||
         misaligned_fetch_o);
    logic stage3_sync_trap_mret;
    assign stage3_sync_trap_mret =
        (PIPELINE_STAGES == 3) && dispatch_sys_op_mret;
    logic stage3_trap_hold_q;
    logic stage3_trap_mret_q;
    logic stage3_trap_csr_done;
    assign stage3_trap_csr_done =
        (PIPELINE_STAGES == 3) && stage3_trap_hold_q && clint_we_i &&
        (stage3_trap_mret_q ?
            (clint_waddr_i[11:0] == `CSR_MSTATUS) :
            (clint_waddr_i[11:0] == `CSR_MCAUSE));
    logic stage3_trap_hold;
    assign stage3_trap_hold =
        (PIPELINE_STAGES == 3) &&
        (stage3_sync_trap_req || clint_int_assert_i ||
         stage3_trap_hold_q);

    generate
        if (PIPELINE_STAGES == 3) begin : gen_stage3_trap_token
            logic stage3_trap_hold_r;
            logic stage3_trap_mret_r;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    stage3_trap_hold_r <= 1'b0;
                    stage3_trap_mret_r <= 1'b0;
                end else if (stage3_trap_csr_done) begin
                    stage3_trap_hold_r <= 1'b0;
                    stage3_trap_mret_r <= 1'b0;
                end else if (stage3_sync_trap_req || clint_int_assert_i) begin
                    stage3_trap_hold_r <= 1'b1;
                    if (!stage3_trap_hold_r) begin
                        stage3_trap_mret_r <= stage3_sync_trap_mret;
                    end
                end
            end

            assign stage3_trap_hold_q = stage3_trap_hold_r;
            assign stage3_trap_mret_q = stage3_trap_mret_r;
        end else begin : gen_no_stage3_trap_token
            assign stage3_trap_hold_q = 1'b0;
            assign stage3_trap_mret_q = 1'b0;
        end
    endgenerate

    // 启动复位 PC 选择：boot_sel_i=1 从 BootROM 启动，否则从 ITCM 启动
    wire [`INST_ADDR_WIDTH-1:0] reset_pc = boot_sel_i ? `PC_RESET_BOOTROM : `PC_RESET_ITCM;

    // ------------------------------------------------------------------------
    // 片上调试控制单元（支持 Halt/Resume/Single-Step/ebreak/抽象指令/Progbuf）
    // ------------------------------------------------------------------------
    typedef enum logic [2:0] {
        DBG_RUN         = 3'd0,
        DBG_HALTING     = 3'd1,
        DBG_HALTED      = 3'd2,
        DBG_PROGBUF     = 3'd3,
        DBG_RESUME_SYNC = 3'd4
    } dbg_state_e;

    typedef enum logic [1:0] {
        PB_ISSUE     = 2'd0,
        PB_WAIT_EXEC = 2'd1,
        PB_DRAIN     = 2'd2
    } pb_phase_e;

    dbg_state_e                  dbg_state_q;
    pb_phase_e                   pb_phase_q;
    logic [2:0]                  pb_idx_q;
    logic [3:0]                  pb_wait_cnt_q;
    logic [2:0]                  pb_drain_cnt_q;
    logic [2:0]                  halt_drain_cnt_q;
    logic                        dpc_captured_q;
    logic                        dbg_step_armed_q;
    logic                        dbg_resume_ack_q;
    logic                        dbg_progbuf_done_q;
    logic [31:0]                 dcsr_q;
    logic [`INST_ADDR_WIDTH-1:0] dpc_q;
    logic [31:0]                 dscratch0_q;
    logic [31:0]                 dscratch1_q;
    logic [`INST_ADDR_WIDTH-1:0] last_valid_next_pc_q;

    logic                        dbg_parked;
    logic                        dbg_in_progbuf;
    logic                        dbg_stall_if;
    logic                        dbg_flush_pipe;
    logic                        dbg_resume_jump;
    logic                        dbg_suppress_clint_ebreak;
    logic                        dbg_ebreak_hit;
    logic                        dbg_step_hit;
    logic                        dbg_csr_is_dbg_reg;
    logic [31:0]                 pb_cur_inst;
    logic                        pb_issue_valid;
    logic [`INST_ADDR_WIDTH-1:0] exu_next_pc_calc;

    // DM <-> Core 1 拍边界流水线内部连线（dbg_resethaltreq_i 保留直连异步复位分支）
    logic                        dbg_halt_req_pipe;
    logic                        dbg_resume_req_pipe;
    logic                        dbg_gpr_we_pipe;
    logic [4:0]                  dbg_gpr_addr_pipe;
    logic [31:0]                 dbg_gpr_wdata_pipe;
    logic                        dbg_csr_we_pipe;
    logic [11:0]                 dbg_csr_addr_pipe;
    logic [31:0]                 dbg_csr_wdata_pipe;
    logic                        dbg_progbuf_run_pipe;
    logic [31:0]                 dbg_progbuf0_pipe;
    logic [31:0]                 dbg_progbuf1_pipe;
    logic [31:0]                 dbg_progbuf2_pipe;
    logic [31:0]                 dbg_progbuf3_pipe;

    assign exu_next_pc_calc = exu_bru_jump_flag_o ? exu_bru_jump_addr_o :
                              (dispatch_inst_addr_o + (dispatch_inst_len_2_o ?
                               {{(`INST_ADDR_WIDTH-2){1'b0}}, 2'd2} :
                               {{(`INST_ADDR_WIDTH-3){1'b0}}, 3'd4}));

    assign dbg_csr_is_dbg_reg = (dbg_csr_addr_pipe == 12'h7B0) ||
                                (dbg_csr_addr_pipe == 12'h7B1) ||
                                (dbg_csr_addr_pipe == 12'h7B2) ||
                                (dbg_csr_addr_pipe == 12'h7B3);

    always_comb begin
        case (pb_idx_q)
            3'd0:    pb_cur_inst = dbg_progbuf0_pipe;
            3'd1:    pb_cur_inst = dbg_progbuf1_pipe;
            3'd2:    pb_cur_inst = dbg_progbuf2_pipe;
            3'd3:    pb_cur_inst = dbg_progbuf3_pipe;
            default: pb_cur_inst = 32'h0010_0073; // 隐式 ebreak
        endcase
    end

    generate
        if (ENABLE_JTAG_DM) begin : gen_jtag_debug_ctrl
            // DM -> Core 1 拍输入寄存切片与 Core -> DM 1 拍输出寄存切片
            logic        dbg_halt_req_q;
            logic        dbg_resume_req_q;
            logic        dbg_gpr_we_q;
            logic [4:0]  dbg_gpr_addr_q;
            logic [31:0] dbg_gpr_wdata_q;
            logic        dbg_csr_we_q;
            logic [11:0] dbg_csr_addr_q;
            logic [31:0] dbg_csr_wdata_q;
            logic        dbg_progbuf_run_q;
            logic [31:0] dbg_progbuf0_q;
            logic [31:0] dbg_progbuf1_q;
            logic [31:0] dbg_progbuf2_q;
            logic [31:0] dbg_progbuf3_q;
            logic        dbg_halted_q;
            logic [31:0] dbg_gpr_rdata_q;
            logic [31:0] dbg_csr_rdata_q;
            logic [31:0] dbg_csr_rdata_mux;

            assign dbg_halt_req_pipe    = dbg_halt_req_q;
            assign dbg_resume_req_pipe  = dbg_resume_req_q;
            assign dbg_gpr_we_pipe      = dbg_gpr_we_q;
            assign dbg_gpr_addr_pipe    = dbg_gpr_addr_q;
            assign dbg_gpr_wdata_pipe   = dbg_gpr_wdata_q;
            assign dbg_csr_we_pipe      = dbg_csr_we_q;
            assign dbg_csr_addr_pipe    = dbg_csr_addr_q;
            assign dbg_csr_wdata_pipe   = dbg_csr_wdata_q;
            assign dbg_progbuf_run_pipe = dbg_progbuf_run_q;
            assign dbg_progbuf0_pipe    = dbg_progbuf0_q;
            assign dbg_progbuf1_pipe    = dbg_progbuf1_q;
            assign dbg_progbuf2_pipe    = dbg_progbuf2_q;
            assign dbg_progbuf3_pipe    = dbg_progbuf3_q;

            assign dbg_ebreak_hit = (dbg_state_q == DBG_RUN) &&
                                    dcsr_q[15] && exu_ebreak_o && inst_clint_valid;
            assign dbg_step_hit   = (dbg_state_q == DBG_RUN) &&
                                    dbg_step_armed_q && inst_exu_valid && !dbg_ebreak_hit;

            assign dbg_parked     = (dbg_state_q == DBG_HALTED);
            assign dbg_in_progbuf = (dbg_state_q == DBG_PROGBUF);
            assign dbg_halted_o   = dbg_halted_q;
            assign dbg_resume_ack_o   = dbg_resume_ack_q;
            assign dbg_progbuf_done_o = dbg_progbuf_done_q;
            assign dbg_resume_jump    = (dbg_state_q == DBG_RESUME_SYNC);
            assign dbg_stall_if       = (dbg_state_q == DBG_HALTING) ||
                                        (dbg_state_q == DBG_HALTED)  ||
                                        (dbg_state_q == DBG_PROGBUF) ||
                                        dbg_ebreak_hit || dbg_step_hit;
            assign dbg_flush_pipe     = (dbg_state_q == DBG_HALTING) ||
                                        (dbg_state_q == DBG_HALTED)  ||
                                        (dbg_state_q == DBG_RESUME_SYNC) ||
                                        dbg_ebreak_hit || dbg_step_hit;
            assign dbg_suppress_clint_ebreak = dbg_ebreak_hit || (dbg_state_q != DBG_RUN);
            assign pb_issue_valid     = (dbg_state_q == DBG_PROGBUF) &&
                                        (pb_phase_q == PB_ISSUE) &&
                                        (pb_idx_q < 3'd4) &&
                                        (pb_cur_inst != 32'h0010_0073);

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    dbg_state_q          <= dbg_resethaltreq_i ? DBG_HALTED : DBG_RUN;
                    pb_phase_q           <= PB_ISSUE;
                    pb_idx_q             <= 3'd0;
                    pb_wait_cnt_q        <= 4'd0;
                    pb_drain_cnt_q       <= 3'd0;
                    halt_drain_cnt_q     <= 3'd0;
                    dpc_captured_q       <= 1'b0;
                    dbg_step_armed_q     <= 1'b0;
                    dbg_resume_ack_q     <= 1'b0;
                    dbg_progbuf_done_q   <= 1'b0;
                    dbg_halt_req_q       <= 1'b0;
                    dbg_resume_req_q     <= 1'b0;
                    dbg_gpr_we_q         <= 1'b0;
                    dbg_gpr_addr_q       <= 5'd0;
                    dbg_gpr_wdata_q      <= 32'd0;
                    dbg_csr_we_q         <= 1'b0;
                    dbg_csr_addr_q       <= 12'd0;
                    dbg_csr_wdata_q      <= 32'd0;
                    dbg_progbuf_run_q    <= 1'b0;
                    dbg_progbuf0_q       <= 32'h0000_0013;
                    dbg_progbuf1_q       <= 32'h0000_0013;
                    dbg_progbuf2_q       <= 32'h0000_0013;
                    dbg_progbuf3_q       <= 32'h0000_0013;
                    dbg_halted_q         <= dbg_resethaltreq_i;
                    dbg_gpr_rdata_q      <= 32'd0;
                    dbg_csr_rdata_q      <= 32'd0;
                    // dcsr 默认值：xdebugver=4(v0.13), ebreakm=1, prv=3(M-mode)
                    dcsr_q               <= {4'd4, 12'd0, 1'b1, 6'd0, 3'd0, 3'd0, 1'b0, 2'd3};
                    dpc_q                <= reset_pc;
                    dscratch0_q          <= 32'd0;
                    dscratch1_q          <= 32'd0;
                    last_valid_next_pc_q <= reset_pc;
                end else begin
                    dbg_resume_ack_q   <= 1'b0;
                    dbg_progbuf_done_q <= 1'b0;

                    // 采样 DM -> Core 输入控制/数据（同拍对齐写使能与 progbuf 启动）
                    dbg_halt_req_q     <= dbg_halt_req_i;
                    dbg_resume_req_q   <= dbg_resume_req_i;
                    dbg_gpr_we_q       <= dbg_gpr_we_i;
                    dbg_gpr_addr_q     <= dbg_gpr_addr_i;
                    dbg_gpr_wdata_q    <= dbg_gpr_wdata_i;
                    dbg_csr_we_q       <= dbg_csr_we_i;
                    dbg_csr_addr_q     <= dbg_csr_addr_i;
                    dbg_csr_wdata_q    <= dbg_csr_wdata_i;
                    dbg_progbuf_run_q  <= dbg_progbuf_run_i;
                    dbg_progbuf0_q     <= dbg_progbuf0_i;
                    dbg_progbuf1_q     <= dbg_progbuf1_i;
                    dbg_progbuf2_q     <= dbg_progbuf2_i;
                    dbg_progbuf3_q     <= dbg_progbuf3_i;

                    // 寄存 Core -> DM 状态与读回数据，断开 GPR/CSR 组合路径
                    dbg_halted_q       <= (dbg_state_q == DBG_HALTED) || (dbg_state_q == DBG_PROGBUF);
                    dbg_gpr_rdata_q    <= regs_rdata2_o[31:0];
                    dbg_csr_rdata_q    <= dbg_csr_rdata_mux;

                    // 跟踪最近一次已退休指令的下一条 PC，用于异步 haltreq 精准捕获 dpc
                    if ((dbg_state_q == DBG_RUN) || (dbg_state_q == DBG_HALTING)) begin
                        if (clint_int_jump_i) begin
                            last_valid_next_pc_q <= clint_int_addr_i;
                        end else if (inst_exu_valid && !dbg_ebreak_hit) begin
                            last_valid_next_pc_q <= exu_next_pc_calc;
                        end
                    end

                    case (dbg_state_q)
                        DBG_RUN: begin
                            if (dbg_ebreak_hit) begin
                                dpc_q            <= dispatch_inst_addr_o;
                                dcsr_q[8:6]      <= 3'd1; // cause = ebreak
                                dpc_captured_q   <= 1'b1;
                                dbg_step_armed_q <= 1'b0;
                                halt_drain_cnt_q <= 3'd0;
                                dbg_state_q      <= DBG_HALTING;
                            end else if (dbg_step_hit) begin
                                dpc_q            <= exu_next_pc_calc;
                                dcsr_q[8:6]      <= 3'd4; // cause = step
                                dpc_captured_q   <= 1'b1;
                                dbg_step_armed_q <= 1'b0;
                                halt_drain_cnt_q <= 3'd0;
                                dbg_state_q      <= DBG_HALTING;
                            end else if (dbg_halt_req_pipe) begin
                                dcsr_q[8:6]      <= 3'd3; // cause = haltreq
                                dpc_captured_q   <= 1'b0;
                                dbg_step_armed_q <= 1'b0;
                                halt_drain_cnt_q <= 3'd0;
                                dbg_state_q      <= DBG_HALTING;
                            end
                        end

                        DBG_HALTING: begin
                            if (halt_drain_cnt_q < 3'd7) begin
                                halt_drain_cnt_q <= halt_drain_cnt_q + 3'd1;
                            end
                            // 等待在途访存、长指令与写回全部排空后再进入稳态暂停
                            if ((halt_drain_cnt_q >= 3'd3) &&
                                !dispatch_inst_valid_o &&
                                !atom_opt_busy &&
                                !exu_mem_stall_o &&
                                !exu_mem_store_busy_o &&
                                !wbu_reg_we_o &&
                                !wbu_csr_we_o) begin
                                if (!dpc_captured_q) begin
                                    dpc_q <= last_valid_next_pc_q;
                                end
                                dbg_state_q <= DBG_HALTED;
                            end
                        end

                        DBG_HALTED: begin
                            // 抽象指令直接写调试专用 CSR（dcsr/dpc/dscratch0/dscratch1）
                            if (dbg_csr_we_pipe && dbg_csr_is_dbg_reg) begin
                                case (dbg_csr_addr_pipe)
                                    12'h7B0: begin
                                        // 保留 xdebugver=4 与 prv=3，允许写 ebreakm[15] 与 step[2]
                                        dcsr_q[15] <= dbg_csr_wdata_pipe[15];
                                        dcsr_q[2]  <= dbg_csr_wdata_pipe[2];
                                    end
                                    12'h7B1: dpc_q       <= {{(`INST_ADDR_WIDTH-32){1'b0}}, dbg_csr_wdata_pipe};
                                    12'h7B2: dscratch0_q <= dbg_csr_wdata_pipe;
                                    12'h7B3: dscratch1_q <= dbg_csr_wdata_pipe;
                                    default: begin end
                                endcase
                            end

                            if (dbg_progbuf_run_pipe) begin
                                pb_idx_q       <= 3'd0;
                                pb_phase_q     <= PB_ISSUE;
                                pb_wait_cnt_q  <= 4'd0;
                                pb_drain_cnt_q <= 3'd0;
                                dbg_state_q    <= DBG_PROGBUF;
                            end else if (dbg_resume_req_pipe) begin
                                dbg_resume_ack_q     <= 1'b1;
                                dbg_step_armed_q     <= dcsr_q[2];
                                last_valid_next_pc_q <= dpc_q;
                                dbg_state_q          <= DBG_RESUME_SYNC;
                            end
                        end

                        DBG_PROGBUF: begin
                            case (pb_phase_q)
                                PB_ISSUE: begin
                                    if ((pb_idx_q >= 3'd4) || (pb_cur_inst == 32'h0010_0073)) begin
                                        dbg_progbuf_done_q <= 1'b1;
                                        dbg_state_q        <= DBG_HALTED;
                                    end else begin
                                        pb_wait_cnt_q <= 4'd0;
                                        pb_phase_q    <= PB_WAIT_EXEC;
                                    end
                                end

                                PB_WAIT_EXEC: begin
                                    pb_wait_cnt_q <= pb_wait_cnt_q + 4'd1;
                                    if (inst_exu_valid || (pb_wait_cnt_q >= 4'd8)) begin
                                        pb_drain_cnt_q <= 3'd0;
                                        pb_phase_q     <= PB_DRAIN;
                                    end
                                end

                                PB_DRAIN: begin
                                    if (pb_drain_cnt_q < 3'd7) begin
                                        pb_drain_cnt_q <= pb_drain_cnt_q + 3'd1;
                                    end
                                    if ((pb_drain_cnt_q >= 3'd2) &&
                                        !atom_opt_busy &&
                                        !exu_mem_stall_o &&
                                        !exu_mem_store_busy_o &&
                                        !wbu_reg_we_o &&
                                        !wbu_csr_we_o) begin
                                        pb_idx_q   <= pb_idx_q + 3'd1;
                                        pb_phase_q <= PB_ISSUE;
                                    end
                                end

                                default: pb_phase_q <= PB_ISSUE;
                            endcase
                        end

                        DBG_RESUME_SYNC: begin
                            dbg_state_q <= DBG_RUN;
                        end

                        default: dbg_state_q <= DBG_RUN;
                    endcase
                end
            end

            assign dbg_gpr_rdata_o = dbg_gpr_rdata_q;

            always_comb begin
                case (dbg_csr_addr_pipe)
                    12'h7B0: dbg_csr_rdata_mux = dcsr_q;
                    12'h7B1: dbg_csr_rdata_mux = dpc_q[31:0];
                    12'h7B2: dbg_csr_rdata_mux = dscratch0_q;
                    12'h7B3: dbg_csr_rdata_mux = dscratch1_q;
                    default: dbg_csr_rdata_mux = csr_data_o[31:0];
                endcase
            end
            assign dbg_csr_rdata_o = dbg_csr_rdata_q;
        end else begin : gen_no_jtag_debug_ctrl
            assign dbg_halt_req_pipe         = 1'b0;
            assign dbg_resume_req_pipe       = 1'b0;
            assign dbg_gpr_we_pipe           = 1'b0;
            assign dbg_gpr_addr_pipe         = 5'd0;
            assign dbg_gpr_wdata_pipe        = 32'd0;
            assign dbg_csr_we_pipe           = 1'b0;
            assign dbg_csr_addr_pipe         = 12'd0;
            assign dbg_csr_wdata_pipe        = 32'd0;
            assign dbg_progbuf_run_pipe      = 1'b0;
            assign dbg_progbuf0_pipe         = 32'd0;
            assign dbg_progbuf1_pipe         = 32'd0;
            assign dbg_progbuf2_pipe         = 32'd0;
            assign dbg_progbuf3_pipe         = 32'd0;
            assign dbg_ebreak_hit            = 1'b0;
            assign dbg_step_hit              = 1'b0;
            assign dbg_parked                = 1'b0;
            assign dbg_in_progbuf            = 1'b0;
            assign dbg_halted_o              = 1'b0;
            assign dbg_resume_ack_o          = 1'b0;
            assign dbg_progbuf_done_o        = 1'b0;
            assign dbg_resume_jump           = 1'b0;
            assign dbg_stall_if              = 1'b0;
            assign dbg_flush_pipe            = 1'b0;
            assign dbg_suppress_clint_ebreak = 1'b0;
            assign pb_issue_valid            = 1'b0;
            assign pb_idx_q                  = 3'd0;
            assign dbg_gpr_rdata_o           = 32'd0;
            assign dbg_csr_rdata_o           = 32'd0;
            assign dpc_q                     = reset_pc;
        end
    endgenerate

    // 合并调试与常规控制流信号，零侵入 IFU/IDU/CTRL 内部时序
    wire                        ifu_int_jump_eff  = ifu_int_jump_flag | dbg_resume_jump;
    wire [`INST_ADDR_WIDTH-1:0] ifu_int_addr_eff  = dbg_resume_jump ? dpc_q : clint_int_addr_i;
    wire [`CU_BUS_WIDTH-1:0]    ifu_stall_eff     = {
        ctrl_stall_flag_o[`CU_STALL_DISPATCH],
        ctrl_stall_flag_o[`CU_STALL_ID],
        ctrl_stall_flag_o[`CU_STALL_IF] | dbg_stall_if,
        ctrl_stall_flag_o[`CU_FLUSH]    | dbg_flush_pipe
    };
    wire [`CU_BUS_WIDTH-1:0]    pipe_stall_eff    = {
        ctrl_stall_flag_o[`CU_STALL_DISPATCH],
        ctrl_stall_flag_o[`CU_STALL_ID],
        ctrl_stall_flag_o[`CU_STALL_IF],
        ctrl_stall_flag_o[`CU_FLUSH] | dbg_flush_pipe
    };

    wire [`INST_DATA_WIDTH-1:0] idu_inst_in_eff      = dbg_in_progbuf ? pb_cur_inst : if_inst_o;
    wire [`INST_ADDR_WIDTH-1:0] idu_inst_addr_in_eff = dbg_in_progbuf ?
        {{(`INST_ADDR_WIDTH-12){1'b0}}, 12'h800 + {7'd0, pb_idx_q, 2'b00}} : if_inst_addr_o;
    wire                        idu_inst_len_2_eff   = dbg_in_progbuf ? 1'b0 : if_inst_len_2_o;
    wire                        idu_inst_valid_eff   = dbg_in_progbuf ? pb_issue_valid : if_inst_valid_o;
    wire                        idu_pred_branch_eff  = dbg_in_progbuf ? 1'b0 : if_is_pred_branch_o;
    wire                        idu_pred_jalr_eff    = dbg_in_progbuf ? 1'b0 : if_is_pred_jalr_o;
    wire                        idu_pred_taken_eff   = dbg_in_progbuf ? 1'b0 : if_pred_taken_o;

    // IFU模块例化
    ifu #(
        .PIPELINE_STAGES           (PIPELINE_STAGES),
        .ENABLE_RV64              (ENABLE_RV64),
        .ENABLE_C                 (ENABLE_C),
        .BPU_BHT_ENTRIES          (BPU_BHT_ENTRIES),
        .ENABLE_BPU_LOOP_PRED     (ENABLE_BPU_LOOP_PRED),
        .BPU_LOOP_ENTRIES         (BPU_LOOP_ENTRIES),
        .BPU_LOOP_TAG_WIDTH       (BPU_LOOP_TAG_WIDTH),
        .BPU_LOOP_COUNT_WIDTH     (BPU_LOOP_COUNT_WIDTH),
        .ENABLE_BPU_CORR_PRED     (ENABLE_BPU_CORR_PRED),
        .BPU_CORR_HISTORY_ENTRIES (BPU_CORR_HISTORY_ENTRIES),
        .BPU_CORR_HISTORY_BITS    (BPU_CORR_HISTORY_BITS),
        .BPU_CORR_PHT_ENTRIES     (BPU_CORR_PHT_ENTRIES),
        .BPU_JALR_ENTRIES         (BPU_JALR_ENTRIES),
        .BPU_RAS_DEPTH            (BPU_RAS_DEPTH),
        .ENABLE_BPU_LEGACY        (ENABLE_BPU_LEGACY),
        .ENABLE_BPU_ENHANCED      (ENABLE_BPU_ENHANCED),
        .ENABLE_BPU_TAGE          (ENABLE_BPU_TAGE),
        .BPU_BTB_SETS             (BPU_BTB_SETS),
        .BPU_GSHARE_ENTRIES       (BPU_GSHARE_ENTRIES),
        .BPU_ENH_RAS_DEPTH        (BPU_ENH_RAS_DEPTH),
        .BPU_TAGE_TABLES          (BPU_TAGE_TABLES),
        .BPU_TAGE_ENTRIES         (BPU_TAGE_ENTRIES),
        .BPU_TAGE_TAG_WIDTH       (BPU_TAGE_TAG_WIDTH),
        .BPU_TAGE_HIST0           (BPU_TAGE_HIST0),
        .BPU_TAGE_HIST1           (BPU_TAGE_HIST1),
        .BPU_TAGE_HIST2           (BPU_TAGE_HIST2),
        .BPU_TAGE_HIST3           (BPU_TAGE_HIST3)
    ) u_ifu (
        .clk              (clk),
        .rst_n            (rst_n),
        .reset_pc_i       (reset_pc),
        .jump_flag_i      (ctrl_jump_flag_o | dbg_resume_jump),
        .jump_addr_i      (dbg_resume_jump ? dpc_q : ctrl_jump_addr_o),
        .resolved_jump_flag_i(ifu_bru_jump_flag),
        .bru_pc_redirect_i(ifu_bru_pc_redirect),
        .resolved_jump_addr_i(ifu_bru_jump_addr),
        .cond_taken_redirect_i(ifu_cond_taken_redirect),
        .cond_rollback_redirect_i(ifu_cond_rollback_redirect),
        .interrupt_jump_flag_i(ifu_int_jump_eff),
        .interrupt_jump_addr_i(ifu_int_addr_eff),
        .jump_sequential_addr_i(exu_jump_sequential_addr_o),
        .cond_recovery_valid_i(bpu_cond_recovery_valid),
        .cond_recovery_pc_i(dispatch_bpu_cond_recovery_pc),
        .stall_flag_i     (ifu_stall_eff),
        .bp_update_valid_i(exu_bp_update_valid_o),
        .bp_update_pc_i   (exu_bp_update_pc_o),
        .bp_update_taken_i(exu_bp_update_taken_o),
        .bp_update_static_taken_i(exu_bp_update_static_taken_o),
        .bp_update_backward_i(exu_bp_update_backward_o),
        .jalr_update_valid_i(exu_jalr_update_valid_o),
        .jalr_update_pc_i   (exu_jalr_update_pc_o),
        .jalr_update_target_i(exu_jalr_update_target_o),
        .bp_enh_update_valid_i(exu_bp_enh_update_valid_o),
        .bp_enh_update_pc_i(exu_bp_enh_update_pc_o),
        .bp_enh_update_target_i(exu_bp_enh_update_target_o),
        .bp_enh_update_next_i(exu_bp_enh_update_next_o),
        .bp_enh_update_kind_i(exu_bp_enh_update_kind_o),
        .bp_enh_update_taken_i(exu_bp_enh_update_taken_o),
        .inst_o           (if_inst_o),
        .inst_addr_o      (if_inst_addr_o),
        .inst_len_2_o     (if_inst_len_2_o),
        .read_resp_error_o(ifu_read_resp_error_o),
        .is_pred_branch_o (if_is_pred_branch_o),    // 连接预测分支信号输出
        .is_pred_jalr_o   (if_is_pred_jalr_o),
        .pred_target_o    (if_pred_target_o),
        .pred_taken_o     (if_pred_taken_o),
        .inst_valid_o     (if_inst_valid_o),        // 接收 IFU 的指令有效标志

        // AXI4-Full interface
        .M_AXI_ARID        (M0_AXI_ARID),
        .M_AXI_ARADDR      (M0_AXI_ARADDR),
        .M_AXI_ARLEN       (M0_AXI_ARLEN),
        .M_AXI_ARSIZE      (M0_AXI_ARSIZE),
        .M_AXI_ARBURST     (M0_AXI_ARBURST),
        .M_AXI_ARLOCK      (M0_AXI_ARLOCK),
        .M_AXI_ARCACHE     (M0_AXI_ARCACHE),
        .M_AXI_ARPROT      (M0_AXI_ARPROT),
        .M_AXI_ARQOS       (M0_AXI_ARQOS),
        .M_AXI_ARVALID     (M0_AXI_ARVALID),
        .M_AXI_ARREADY     (M0_AXI_ARREADY),
        .M_AXI_RID         (M0_AXI_RID),
        .M_AXI_RDATA       (M0_AXI_RDATA),
        .M_AXI_RRESP       (M0_AXI_RRESP),
        .M_AXI_RLAST       (M0_AXI_RLAST),
        .M_AXI_RVALID      (M0_AXI_RVALID),
        .M_AXI_RREADY      (M0_AXI_RREADY),

        // ITCM 直连只读接口
        .itcm_req_o        (itcm_req_o),
        .itcm_addr_o       (itcm_addr_o),
        .itcm_gnt_i        (itcm_gnt_i),
        .itcm_rdata_i      (itcm_rdata_i),
        .itcm_rvalid_i     (itcm_rvalid_i)
    );

    // ctrl 模块接收 dispatch 提供的 HDU stall 信号并控制流水线进入 stall
    ctrl #(
        .PIPELINE_STAGES(PIPELINE_STAGES)
    ) u_ctrl (
        .clk               (clk),
        .rst_n             (rst_n),
        .jump_flag_i       (exu_flush_flag_o),
        .jump_addr_i       (exu_bru_jump_addr_o),
        .atom_opt_busy_i   (atom_opt_busy),
        .stall_flag_ex_i   (exu_stall_flag_o),
        .flush_flag_clint_i(clint_pipeline_flush_req),
        .stall_flag_hdu_i  (dispatch_stall_flag_o |
                            stage3_trap_hold),
        // P3 异常必须在顺序 IRS 前阻止处理程序请求
        // 普通 P3 HDU stall 由深度为二的队列吸收
        .stall_flag_irs_i  (idu_irs_stall_flag_o |
                            ((PIPELINE_STAGES == 3) && stage3_trap_hold)),
        .stall_flag_o      (ctrl_stall_flag_o),
        .jump_flag_o       (ctrl_jump_flag_o),
        .jump_addr_o       (ctrl_jump_addr_o)
    );

    // 实例化 GPR，写地址和写数据来自 WBU，读地址来自已寄存指令字段
    gpr u_gpr (
        .clk     (clk),
        .rst_n   (rst_n),
        .we_i    (dbg_parked ? dbg_gpr_we_pipe    : wbu_reg_we_o),
        .waddr_i (dbg_parked ? dbg_gpr_addr_pipe  : wbu_reg_waddr_o),
        .wdata_i (dbg_parked ? {{(`REG_DATA_WIDTH-32){1'b0}}, dbg_gpr_wdata_pipe} : wbu_reg_wdata_o),
        // 译码地址与指令字段在该寄存位置按拍对齐，使 GPR 读端口使用已寄存的指令位
        // 这样可以避免 HDU 地址路径同时驱动每个 LUTRAM 的读数据组合逻辑
        .raddr1_i(idu_inst_o[19:15]),
        .rdata1_o(regs_rdata1_o),
        .rdata1_raw_o(regs_rdata1_raw_o),
        .raddr2_i(dbg_parked ? dbg_gpr_addr_pipe  : idu_inst_o[24:20]),
        .rdata2_o(regs_rdata2_o)
    );

    // 实例化 CSR，CSR 读地址复用 dispatch_pipe 保存的 CSR 执行地址
    csr #(
        .ENABLE_RV64(ENABLE_RV64)
    ) u_csr (
        .clk              (clk),
        .rst_n            (rst_n),
        .we_i             (dbg_parked ? (dbg_csr_we_pipe && !dbg_csr_is_dbg_reg) : wbu_csr_we_o),
        .raddr_i          (dbg_parked ? {{(`BUS_ADDR_WIDTH-12){1'b0}}, dbg_csr_addr_pipe} : dispatch_inst_csr_addr),
        .rsel_i           (dispatch_csr_read_sel),
        .waddr_i          (dbg_parked ? {{(`BUS_ADDR_WIDTH-12){1'b0}}, dbg_csr_addr_pipe} : wbu_csr_waddr_o),
        .data_i           (dbg_parked ? {{(`REG_DATA_WIDTH-32){1'b0}}, dbg_csr_wdata_pipe} : wbu_csr_wdata_o),
        .inst_valid_i     (inst_exu_valid),
        .data_o           (csr_data_o),
        .clint_we_i       (clint_we_i),
        .clint_raddr_i    (clint_raddr_i),
        .clint_waddr_i    (clint_waddr_i),
        .clint_data_i     (clint_data_i),
        .clint_data_o     (clint_data_o),
        .clint_csr_mtvec  (clint_csr_mtvec_o),
        .clint_csr_mepc   (clint_csr_mepc_o),
        .clint_csr_mstatus(clint_csr_mstatus_o),
        .clint_csr_mie    (clint_csr_mie_o)
    );

    // 实例化 IDU 模块并连接译码、寄存器访问和发射控制接口
    idu #(
        .PIPELINE_STAGES(PIPELINE_STAGES),
        .ENABLE_RV64(ENABLE_RV64),
        .ENABLE_ZBA (ENABLE_ZBA),
        .ENABLE_ZBB (ENABLE_ZBB),
        .ENABLE_ZBS (ENABLE_ZBS),
        .ENABLE_ZBC (ENABLE_ZBC),
        .ENABLE_C   (ENABLE_C),
        .ENABLE_A   (ENABLE_A),
        .ENABLE_BPU_ENHANCED(ENABLE_BPU_ENHANCED)
    ) u_idu (
        .clk             (clk),
        .rst_n           (rst_n),
        .inst_i          (idu_inst_in_eff),
        .inst_addr_i     (idu_inst_addr_in_eff),
        .inst_len_2_i    (idu_inst_len_2_eff),
        .stall_flag_i    (pipe_stall_eff),
        .is_pred_branch_i(idu_pred_branch_eff),  // 连接预测分支信号输入
        .is_pred_jalr_i  (idu_pred_jalr_eff),
        .pred_target_i   (if_pred_target_o),
        .pred_taken_i    (idu_pred_taken_eff),
        .inst_valid_i    (idu_inst_valid_eff),   // 将 IFU/Progbuf 的指令有效标志送入 IDU

        .inst_addr_o     (idu_inst_addr_o),
        .inst_len_2_o    (idu_inst_len_2_o),
        .reg_we_o        (idu_reg_we_o),
        .reg_waddr_o     (idu_reg_waddr_o),
        .reg1_raddr_o    (idu_reg1_raddr_o),
        .reg2_raddr_o    (idu_reg2_raddr_o),
        .next_reg_waddr_o (idu_next_reg_waddr_o),
        .next_reg1_raddr_o(idu_next_reg1_raddr_o),
        .next_reg2_raddr_o(idu_next_reg2_raddr_o),
        .csr_we_o        (idu_csr_we_o),
        .dec_imm_o       (idu_dec_imm_o),
        .dec_info_bus_o  (idu_dec_info_bus_o),
        .is_pred_branch_o(idu_is_pred_branch_o),  // 连接预测分支信号输出
        .is_pred_jalr_o  (idu_is_pred_jalr_o),
        .pred_target_o   (idu_pred_target_o),
        .pred_taken_o    (idu_pred_taken_o),
        .inst_valid_o    (idu_inst_valid_o),      // 接收 IDU 输出的指令有效标志
        .illegal_inst_o  (idu_illegal_inst_o),
        .inst_o          (idu_inst_o),            // 接收 IDU 检测到的非法指令内容
        // rs1/rs2读使能信号输出
        .rs1_re_o        (idu_rs1_re_o),
        .rs2_re_o        (idu_rs2_re_o),
        .ex_info_bus_o   (idu_ex_info_bus_o),
        .irs_stall_flag_o(idu_irs_stall_flag_o)
    );

    // 实例化 dispatch 模块，并连接译码、冒险检测和各执行单元接口
    dispatch #(
        .PIPELINE_STAGES       (PIPELINE_STAGES),
        .ENABLE_RV64           (ENABLE_RV64),
        .ENABLE_ZBA            (ENABLE_ZBA),
        .ENABLE_ZBB            (ENABLE_ZBB),
        .ENABLE_ZBS            (ENABLE_ZBS),
        .ENABLE_ZBC            (ENABLE_ZBC),
        .ENABLE_C              (ENABLE_C),
        .ENABLE_A              (ENABLE_A),
        .ENABLE_MISALIGNED_DATA(ENABLE_MISALIGNED_DATA),
        .ENABLE_LSU_HOT_CACHE  (ENABLE_LSU_HOT_CACHE),
        .LSU_HOT_CACHE_DEPTH   (LSU_HOT_CACHE_DEPTH),
        .LSU_HOT_CACHE_WAYS    (LSU_HOT_CACHE_WAYS),
        .ENABLE_BPU_ENHANCED   (ENABLE_BPU_ENHANCED)
    ) u_dispatch (
        .clk           (clk),
        .rst_n         (rst_n),
        .stall_flag_i  (pipe_stall_eff),
        .inst_valid_i  (idu_inst_valid_o),
        .illegal_inst_i(idu_illegal_inst_o),

        // 输入译码信息
        .dec_info_bus_i  (idu_dec_info_bus_o),
        .dec_imm_i       (idu_dec_imm_o),
        .dec_pc_i        (idu_inst_addr_o),
        .inst_i          (idu_inst_o),
        .inst_len_2_i    (idu_inst_len_2_o),
        .rs1_rdata_i     (regs_rdata1_o),
        .rs1_raw_rdata_i (regs_rdata1_raw_o),
        .rs2_rdata_i     (regs_rdata2_o),
        .is_pred_branch_i(idu_is_pred_branch_o), // 连接预测分支信号输入
        .is_pred_jalr_i  (idu_is_pred_jalr_o),
        .pred_target_i   (idu_pred_target_o),
        .pred_taken_i    (idu_pred_taken_o),

        // 寄存器访问信息 - 用于HDU冒险检测
        .reg_waddr_i (idu_reg_waddr_o),
        .reg1_raddr_i(idu_reg1_raddr_o),
        .reg2_raddr_i(idu_reg2_raddr_o),
        .next_reg_waddr_i (idu_next_reg_waddr_o),
        .next_reg1_raddr_i(idu_next_reg1_raddr_o),
        .next_reg2_raddr_i(idu_next_reg2_raddr_o),
        .reg_we_i    (idu_reg_we_o),
        // rs1/rs2读使能信号输入
        .rs1_re_i    (idu_rs1_re_o),
        .rs2_re_i    (idu_rs2_re_o),

        // 从IDU接收CSR信号
        .csr_we_i   (idu_csr_we_o),

        .ex_info_bus_i(idu_ex_info_bus_o),  // 连接IDU ex_info_bus到dispatch

        // CLINT中断断言 - 用于HDU回滚弹出
        .int_assert_i(clint_pipeline_flush_req),
        .retire_issue_hold_i(clint_issue_block_req),
        .retire_raw_event_i (clint_raw_pending_req),
        // P3 同步异常由同一直接发射/EXU 动作产生仅将其反馈用于抑制被异常取消的传输编号完成
        .stage3_sync_trap_i(stage3_sync_trap_req),

        // 写回阶段提交信号
        .commit_valid_i(wbu_commit_valid_o),
        .commit_id_i   (wbu_commit_id_o),
        .commit_reg_we_i(wbu_reg_we_o),
        .commit_reg_waddr_i(wbu_reg_waddr_o),
        .commit_reg_wdata_i(wbu_reg_wdata_o),
        .commit_reg_wdata_src_sel_i(wbu_reg_wdata_src_sel_o),
        .commit_reg_wdata_candidates_i(wbu_reg_wdata_candidates_o),
        .stage3_tag_query_valid_i(dispatch_stage3_tag_query_valid_o),
        .stage3_tag_query_id_i(dispatch_stage3_tag_query_id_o),

        // EXU 本地旁路释放编号；操作数数据不进入发射模块
        .exu_alu_bypass_valid_i(
            (PIPELINE_STAGES == 3) ? 1'b0 : exu_alu_bypass_valid_o),
        .exu_alu_bypass_commit_id_i(exu_alu_commit_id_o),
        .exu_alu_bypass_bank_i(exu_alu_bypass_bank_o),
        .exu_alu_bypass_data_i(exu_alu_reg_wdata_o),
        .exu_alu_agu_forward_valid_i(
            (PIPELINE_STAGES == 3) ? 1'b0 :
            exu_alu_agu_forward_arch_valid_o),
        .exu_alu_agu_forward_data_i(
            (PIPELINE_STAGES == 3) ? {`BUS_ADDR_WIDTH{1'b0}} :
            exu_alu_agu_forward_data_o),
        .exu_lsu_bypass_valid_i(
            (PIPELINE_STAGES == 3) ? 1'b0 :
            (exu_lsu_reg_we_o && exu_lsu_bypass_ticket_valid_o)),
        .exu_lsu_bypass_hot_valid_i(
            (PIPELINE_STAGES == 3) ? 1'b0 :
            exu_lsu_bypass_hot_valid_o),
        .exu_lsu_dtcm_bypass_lookahead_valid_i
            ((PIPELINE_STAGES == 3 || !ENABLE_DTCM_LOAD_LOOKAHEAD) ? 1'b0 :
             exu_lsu_dtcm_bypass_lookahead_valid_o),
        .exu_lsu_dtcm_bypass_lookahead_commit_id_i
            (exu_lsu_dtcm_bypass_lookahead_commit_id_o),
        .exu_lsu_bypass_commit_id_i(exu_lsu_commit_id_o),
        .exu_lsu_bypass_data_i(exu_lsu_reg_wdata_o[`BUS_ADDR_WIDTH-1:0]),
        .exu_lsu_bypass_bank_data_i(exu_lsu_bypass_bank_data_o),
        .lsu_dtcm_early_ready_i(exu_lsu_early_dtcm_ready && dtcm_gnt_i && !dtcm_axi_rd_busy_i),
        .lsu_hot_cache_ready_i(exu_lsu_hot_cache_ready_o),
        .lsu_hot_cache_meta_valid_i(exu_lsu_hot_cache_meta_valid_o),
        .lsu_hot_cache_meta_addr_i(exu_lsu_hot_cache_meta_addr_o),
        .lsu_hot_cache_meta_way_i(exu_lsu_hot_cache_meta_way_o),
        .lsu_hot_cache_meta_clear_i(exu_lsu_hot_cache_meta_clear_o),
        .lsu_hot_cache_meta_live_store_valid_i
            (exu_lsu_hot_cache_meta_live_store_valid_o),
        .lsu_hot_cache_meta_live_store_beat_i
            (exu_lsu_hot_cache_meta_live_store_beat_o),
        .lsu_hot_cache_meta_queued_store_valid_i
            (exu_lsu_hot_cache_meta_queued_store_valid_o),
        .lsu_hot_cache_meta_queued_store_beat_i
            (exu_lsu_hot_cache_meta_queued_store_beat_o),
        .lsu_hot_cache_meta_split_store_valid_i
            (exu_lsu_hot_cache_meta_split_store_valid_o),
        .lsu_hot_cache_meta_split_store_beat_i
            (exu_lsu_hot_cache_meta_split_store_beat_o),
        .lsu_hot_cache_meta_fill_valid_i
            (exu_lsu_hot_cache_meta_fill_valid_o),
        .lsu_hot_cache_meta_fill_beat_i
            (exu_lsu_hot_cache_meta_fill_beat_o),
        .lsu_hot_cache_meta_store_pending_valid_i
            (exu_lsu_hot_cache_meta_store_pending_valid_o),
        .lsu_hot_cache_meta_store_pending_beat_i
            (exu_lsu_hot_cache_meta_store_pending_beat_o),
        .lsu_hot_cache_meta_full_clear_i
            (exu_lsu_hot_cache_meta_full_clear_o),
        .lsu_hot_cache_meta_fill_preflight_i
            (exu_lsu_hot_cache_meta_fill_preflight_o),
        .exu_mul_bypass_valid_i(
            (PIPELINE_STAGES == 3) ? 1'b0 :
            exu_mul_bypass_valid_o),
        .exu_mul_bypass_commit_id_i(exu_mul_bypass_commit_id_o),
        // HDU输出信号
        .hazard_stall_o       (dispatch_stall_flag_o),
        .long_inst_atom_lock_o(dispatch_long_inst_atom_lock_o),
        .commit_id_o          (dispatch_commit_id_o),
        .wb_alloc_valid_o     (dispatch_wb_alloc_valid_o),
        .wb_alloc_waddr_o     (dispatch_wb_alloc_waddr_o),
        .wb_alloc_commit_id_o (dispatch_wb_alloc_commit_id_o),
        .wb_alloc_rollback_o  (dispatch_wb_alloc_rollback_o),
        .wb_alloc_rollback_commit_id_o
            (dispatch_wb_alloc_rollback_commit_id_o),
        .wb_alloc_prewrite_inhibit_o
            (dispatch_wb_alloc_prewrite_inhibit_o),
        .wb_alloc_prewrite_inhibit_commit_id_o
            (dispatch_wb_alloc_prewrite_inhibit_commit_id_o),
        .stage3_arch_live_o   (dispatch_stage3_arch_live_o),
        .stage3_tag_valid_o   (dispatch_stage3_tag_valid_o),
        .stage3_tag_waddr_o   (dispatch_stage3_tag_waddr_o),

        .pipe_inst_valid_o(dispatch_inst_valid_o),
        .pipe_stage3_ticket_valid_o(dispatch_pipe_stage3_ticket_valid_o),

        // 额外的流水线寄存输出信号
        .pipe_reg_we_o      (dispatch_reg_we_o),
        .pipe_reg_waddr_o   (dispatch_reg_waddr_o),
        .pipe_csr_we_o      (dispatch_csr_we_o),
        .pipe_inst_addr_o   (dispatch_inst_addr_o),
        .pipe_inst_o        (dispatch_inst_o),
        .pipe_inst_len_2_o  (dispatch_inst_len_2_o),
        .pipe_rs1_rdata_o   (dispatch_rs1_rdata),

        // 分发到各功能单元的信号
        .req_alu_o     (dispatch_req_alu),
        .alu_op1_o     (dispatch_alu_op1),
        .alu_op2_o     (dispatch_alu_op2),
        .alu_op_info_o (dispatch_alu_op_info),
        .alu_result_sel_o(dispatch_alu_result_sel),
        .bypass_src_op1_o(dispatch_bypass_src_op1),
        .bypass_src_op2_o(dispatch_bypass_src_op2),
        .bypass_bank_op1_o(dispatch_bypass_bank_op1),
        .bypass_bank_op2_o(dispatch_bypass_bank_op2),
        .alu_result_bank_o(dispatch_alu_result_bank),

        .req_bjp_o            (dispatch_req_bjp),
        .bjp_op_jal_o         (dispatch_bjp_op_jal),
        .bjp_op_beq_o         (dispatch_bjp_op_beq),
        .bjp_op_bne_o         (dispatch_bjp_op_bne),
        .bjp_op_blt_o         (dispatch_bjp_op_blt),
        .bjp_op_bltu_o        (dispatch_bjp_op_bltu),
        .bjp_op_bge_o         (dispatch_bjp_op_bge),
        .bjp_op_bgeu_o        (dispatch_bjp_op_bgeu),
        .bjp_op_jalr_o        (dispatch_bjp_op_jalr),
        .bjp_adder_result_o   (dispatch_bjp_adder_result),
        .bpu_cond_recovery_pc_o(dispatch_bpu_cond_recovery_pc),

        .req_mul_o      (dispatch_req_mul),
        .mul_op1_o      (dispatch_mul_op1),
        .mul_op2_o      (dispatch_mul_op2),
        .mul_op_mul_o   (dispatch_mul_op_mul),
        .mul_op_mulh_o  (dispatch_mul_op_mulh),
        .mul_op_mulhsu_o(dispatch_mul_op_mulhsu),
        .mul_op_mulhu_o (dispatch_mul_op_mulhu),
        .mul_op_clmul_o (dispatch_mul_op_clmul),
        .mul_op_clmulh_o(dispatch_mul_op_clmulh),
        .mul_op_clmulr_o(dispatch_mul_op_clmulr),
        .req_div_o      (dispatch_req_div),
        .div_op1_o      (dispatch_div_op1),
        .div_op2_o      (dispatch_div_op2),
        .div_op_div_o   (dispatch_div_op_div),
        .div_op_divu_o  (dispatch_div_op_divu),
        .div_op_rem_o   (dispatch_div_op_rem),
        .div_op_remu_o  (dispatch_div_op_remu),
        .div_op_word_o  (dispatch_div_op_word),
        .mul_commit_id_o(dispatch_mul_commit_id),
        .div_commit_id_o(dispatch_div_commit_id),

        .req_csr_o     (dispatch_req_csr),
        .csr_addr_o    (dispatch_inst_csr_addr),
        .csr_read_sel_o(dispatch_csr_read_sel),
        .csr_op1_o     (dispatch_csr_op1),
        .csr_csrrw_o   (dispatch_csr_csrrw),
        .csr_csrrs_o   (dispatch_csr_csrrs),
        .csr_csrrc_o   (dispatch_csr_csrrc),
        .req_mem_o         (dispatch_req_mem),
        .mem_commit_id_o   (dispatch_mem_commit_id),
        .mem_op_lb_o       (dispatch_mem_op_lb),
        .mem_op_lh_o       (dispatch_mem_op_lh),
        .mem_op_lw_o       (dispatch_mem_op_lw),
        .mem_op_lbu_o      (dispatch_mem_op_lbu),
        .mem_op_lhu_o      (dispatch_mem_op_lhu),
        .mem_op_lwu_o      (dispatch_mem_op_lwu),
        .mem_op_ld_o       (dispatch_mem_op_ld),
        .mem_op_load_o     (dispatch_mem_op_load),
        .mem_op_store_o    (dispatch_mem_op_store),
        .mem_op_sb_o       (dispatch_mem_op_sb),
        .mem_op_sh_o       (dispatch_mem_op_sh),
        .mem_op_sw_o       (dispatch_mem_op_sw),
        .mem_op_sd_o       (dispatch_mem_op_sd),
        .mem_op_amo_o      (dispatch_mem_op_amo),
        .mem_amo_op_o      (dispatch_mem_amo_op),
        .mem_op_amo_d_o    (dispatch_mem_op_amo_d),
        .mem_addr_o        (dispatch_mem_addr),
        .mem_wdata_o       (dispatch_mem_wdata),
        .mem_wmask_o       (dispatch_mem_wmask),
        .mem_misaligned_load_o(dispatch_mem_misaligned_load),
        .mem_misaligned_store_o(dispatch_mem_misaligned_store),
        .lsu_hot_cache_hit_o(dispatch_lsu_hot_cache_hit),
        .lsu_hot_cache_way_o(dispatch_lsu_hot_cache_way),
        .dtcm_early_re_o(dispatch_dtcm_early_re),
        .dtcm_early_raddr_o(dispatch_dtcm_early_raddr),
        .sys_op_nop_o      (dispatch_sys_op_nop),
        .sys_op_mret_o     (dispatch_sys_op_mret),
        .sys_op_ecall_o    (dispatch_sys_op_ecall),
        .sys_op_ebreak_o   (dispatch_sys_op_ebreak),
        .sys_op_fence_o    (dispatch_sys_op_fence),
        .sys_op_dret_o     (dispatch_sys_op_dret),
        .is_pred_branch_o  (dis_is_pred_branch_o),         // 连接预测分支信号输出
        .is_pred_jalr_o    (dis_is_pred_jalr_o),
        .pred_target_o     (dis_pred_target_o),
        .pred_taken_o      (dis_pred_taken_o),
        .illegal_inst_o    (dispatch_illegal_inst_o)       // 连接IDU的非法指令输出

    );

    // 发射级 DTCM 提前读与路由器复用连线
    logic                        exu_lsu_early_dtcm_ready;
    logic                        dispatch_dtcm_early_re;
    logic [`DTCM_ADDR_WIDTH-1:0] dispatch_dtcm_early_raddr;
    logic                        router_dtcm_re;
    logic [`DTCM_ADDR_WIDTH-1:0] router_dtcm_raddr;
    logic                        router_dtcm_re_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            router_dtcm_re_q <= 1'b0;
        end else begin
            router_dtcm_re_q <= router_dtcm_re && dtcm_gnt_i;
        end
    end

    // 仅向 DTCM 输出路由器精确读使能；提前读通过默认投机读口与 dtcm_axi_rd_busy_i 互斥保障
    assign dtcm_re_o    = router_dtcm_re;
    assign dtcm_raddr_o = router_dtcm_re ? router_dtcm_raddr : dispatch_dtcm_early_raddr;

    // u_exu 与 u_lsu_dtcm_router 之间的内部 M1 AXI4-Full 连线
    logic [`BUS_ID_WIDTH-1:0]       exu_m1_axi_awid;
    logic [`BUS_ADDR_WIDTH-1:0]     exu_m1_axi_awaddr;
    logic [7:0]                     exu_m1_axi_awlen;
    logic [2:0]                     exu_m1_axi_awsize;
    logic [1:0]                     exu_m1_axi_awburst;
    logic                           exu_m1_axi_awlock;
    logic [3:0]                     exu_m1_axi_awcache;
    logic [2:0]                     exu_m1_axi_awprot;
    logic [3:0]                     exu_m1_axi_awqos;
    logic                           exu_m1_axi_awvalid;
    logic                           exu_m1_axi_awready;
    logic [`BUS_DATA_WIDTH-1:0]     exu_m1_axi_wdata;
    logic [(`BUS_DATA_WIDTH/8)-1:0] exu_m1_axi_wstrb;
    logic                           exu_m1_axi_wlast;
    logic                           exu_m1_axi_wvalid;
    logic                           exu_m1_axi_wready;
    logic [`BUS_ID_WIDTH-1:0]       exu_m1_axi_bid;
    logic [1:0]                     exu_m1_axi_bresp;
    logic                           exu_m1_axi_bvalid;
    logic                           exu_m1_axi_bready;
    logic [`BUS_ID_WIDTH-1:0]       exu_m1_axi_arid;
    logic [`BUS_ADDR_WIDTH-1:0]     exu_m1_axi_araddr;
    logic [7:0]                     exu_m1_axi_arlen;
    logic [2:0]                     exu_m1_axi_arsize;
    logic [1:0]                     exu_m1_axi_arburst;
    logic                           exu_m1_axi_arlock;
    logic [3:0]                     exu_m1_axi_arcache;
    logic [2:0]                     exu_m1_axi_arprot;
    logic [3:0]                     exu_m1_axi_arqos;
    logic                           exu_m1_axi_arvalid;
    logic                           exu_m1_axi_arready;
    logic [`BUS_ID_WIDTH-1:0]       exu_m1_axi_rid;
    logic [`BUS_DATA_WIDTH-1:0]     exu_m1_axi_rdata;
    logic [1:0]                     exu_m1_axi_rresp;
    logic                           exu_m1_axi_rlast;
    logic                           exu_m1_axi_rvalid;
    logic                           exu_m1_axi_rready;

    // 实例化 exu 模块，并连接各执行结果的 commit_id
    exu #(
        .PIPELINE_STAGES        (PIPELINE_STAGES),
        .ENABLE_RV64           (ENABLE_RV64),
        .ENABLE_ZBA            (ENABLE_ZBA),
        .ENABLE_ZBB            (ENABLE_ZBB),
        .ENABLE_ZBS            (ENABLE_ZBS),
        .ENABLE_ZBC            (ENABLE_ZBC),
        .ENABLE_C              (ENABLE_C),
        .ENABLE_A              (ENABLE_A),
        .ENABLE_MISALIGNED_DATA(ENABLE_MISALIGNED_DATA),
        .ENABLE_LSU_HOT_CACHE  (ENABLE_LSU_HOT_CACHE),
        .ENABLE_DTCM_LOAD_LOOKAHEAD(ENABLE_DTCM_LOAD_LOOKAHEAD),
        .LSU_HOT_CACHE_DEPTH   (LSU_HOT_CACHE_DEPTH),
        .LSU_HOT_CACHE_WAYS    (LSU_HOT_CACHE_WAYS),
        .ENABLE_BPU_LEGACY     (ENABLE_BPU_LEGACY),
        .ENABLE_BPU_ENHANCED   (ENABLE_BPU_ENHANCED),
        // P4 复用 ALU 已计算的比较标志
        // P5 保留旁路比较器，以维持无互锁执行
        // 条件分支的既有吞吐；P3 的互锁配置已在 EXU 内固定选择共享实现
        .ENABLE_PROFILE4_ALU_BRANCH_COMPARE(PIPELINE_STAGES == 4)
    ) u_exu (
        .clk(clk),
        .rst_n(rst_n),
        .inst_addr_i(dispatch_inst_addr_o),  // 从dispatch pipe获取指令地址
        .inst_len_2_i(dispatch_inst_len_2_o),
        .reg_we_i(dispatch_reg_we_o),  // 从 dispatch pipe 接收通用寄存器写使能
        .reg_waddr_i(dispatch_reg_waddr_o),  // 从 dispatch pipe 接收通用寄存器写地址
        .csr_we_i(dispatch_csr_we_o),  // 从 dispatch pipe 接收 CSR 写使能
        .csr_waddr_i(dispatch_inst_csr_addr),  // CSR地址来自已寄存的指令字段
        .csr_rdata_i(csr_data_o),
        .dec_imm_i(dispatch_bru_imm),
        .int_assert_i(clint_int_assert_i),
        .int_jump_i(clint_int_jump_i),  // 接收 CLINT 产生的中断跳转请求
        .is_pred_branch_i(dis_is_pred_branch_o),  // 连接预测分支信号输入
        .is_pred_jalr_i(dis_is_pred_jalr_o),
        .pred_target_i(dis_pred_target_o),
        .pred_taken_i(dis_pred_taken_o),
        .inst_i(dispatch_inst_o),

        // 从dispatch获取长指令ID
        .commit_id_i(dispatch_commit_id_o),
        .stage3_issue_ticket_valid_i(dispatch_pipe_stage3_ticket_valid_o),

        // 写回握手信号
        .alu_wb_ready_i(wbu_alu_ready_o),
        .mul_wb_ready_i(wbu_mul_ready_o),
        .div_wb_ready_i(wbu_div_ready_o),
        .csr_wb_ready_i(wbu_csr_ready_o),

        .reg1_rdata_i(dispatch_rs1_rdata),
        .hazard_stall_i(dispatch_stall_flag_o),

        // 从dispatch获取的信号
        .req_alu_i     (dispatch_req_alu),
        .alu_op1_i     (dispatch_alu_op1),
        .alu_op2_i     (dispatch_alu_op2),
        .alu_op_info_i (dispatch_alu_op_info),
        .alu_result_sel_i(dispatch_alu_result_sel),
        .bypass_src_op1_i(dispatch_bypass_src_op1),
        .bypass_src_op2_i(dispatch_bypass_src_op2),
        .bypass_bank_op1_i(dispatch_bypass_bank_op1),
        .bypass_bank_op2_i(dispatch_bypass_bank_op2),
        .alu_result_bank_i(dispatch_alu_result_bank),

        .req_bjp_i            (dispatch_req_bjp),
        .bjp_op_jal_i         (dispatch_bjp_op_jal),
        .bjp_op_beq_i         (dispatch_bjp_op_beq),
        .bjp_op_bne_i         (dispatch_bjp_op_bne),
        .bjp_op_blt_i         (dispatch_bjp_op_blt),
        .bjp_op_bltu_i        (dispatch_bjp_op_bltu),
        .bjp_op_bge_i         (dispatch_bjp_op_bge),
        .bjp_op_bgeu_i        (dispatch_bjp_op_bgeu),
        .bjp_op_jalr_i        (dispatch_bjp_op_jalr),
        .bjp_adder_result_i   (dispatch_bjp_adder_result),

        .req_mul_i      (dispatch_req_mul),
        .mul_op1_i      (dispatch_mul_op1),
        .mul_op2_i      (dispatch_mul_op2),
        .mul_op_mul_i   (dispatch_mul_op_mul),
        .mul_op_mulh_i  (dispatch_mul_op_mulh),
        .mul_op_mulhsu_i(dispatch_mul_op_mulhsu),
        .mul_op_mulhu_i (dispatch_mul_op_mulhu),
        .mul_op_clmul_i (dispatch_mul_op_clmul),
        .mul_op_clmulh_i(dispatch_mul_op_clmulh),
        .mul_op_clmulr_i(dispatch_mul_op_clmulr),
        .req_div_i      (dispatch_req_div),
        .div_op1_i      (dispatch_div_op1),
        .div_op2_i      (dispatch_div_op2),
        .div_op_div_i   (dispatch_div_op_div),
        .div_op_divu_i  (dispatch_div_op_divu),
        .div_op_rem_i   (dispatch_div_op_rem),
        .div_op_remu_i  (dispatch_div_op_remu),
        .div_op_word_i  (dispatch_div_op_word),
        .mul_commit_id_i(dispatch_mul_commit_id),
        .div_commit_id_i(dispatch_div_commit_id),

        .req_csr_i     (dispatch_req_csr),
        .csr_op1_i     (dispatch_csr_op1),
        .csr_csrrw_i   (dispatch_csr_csrrw),
        .csr_csrrs_i   (dispatch_csr_csrrs),
        .csr_csrrc_i   (dispatch_csr_csrrc),
        .req_mem_i      (dispatch_req_mem),
        .mem_commit_id_i(dispatch_mem_commit_id),
        .mem_op_lb_i    (dispatch_mem_op_lb),
        .mem_op_lh_i    (dispatch_mem_op_lh),
        .mem_op_lw_i    (dispatch_mem_op_lw),
        .mem_op_lbu_i   (dispatch_mem_op_lbu),
        .mem_op_lhu_i   (dispatch_mem_op_lhu),
        .mem_op_lwu_i   (dispatch_mem_op_lwu),
        .mem_op_ld_i    (dispatch_mem_op_ld),
        .mem_op_load_i  (dispatch_mem_op_load),
        .mem_op_store_i (dispatch_mem_op_store),
        .mem_op_sb_i    (dispatch_mem_op_sb),
        .mem_op_sh_i    (dispatch_mem_op_sh),
        .mem_op_sw_i    (dispatch_mem_op_sw),
        .mem_op_sd_i    (dispatch_mem_op_sd),
        .mem_op_amo_i   (dispatch_mem_op_amo),
        .mem_amo_op_i   (dispatch_mem_amo_op),
        .mem_op_amo_d_i (dispatch_mem_op_amo_d),
        .mem_addr_i     (dispatch_mem_addr),
        .mem_wdata_i    (dispatch_mem_wdata),
        .mem_wmask_i    (dispatch_mem_wmask),
        .mem_misaligned_load_i(dispatch_mem_misaligned_load),
        .mem_misaligned_store_i(dispatch_mem_misaligned_store),
        .lsu_hot_cache_hit_i(dispatch_lsu_hot_cache_hit),
        .lsu_hot_cache_way_i(dispatch_lsu_hot_cache_way),
        .dtcm_early_rdata_i(dtcm_rdata_i),

        .sys_op_nop_i   (dispatch_sys_op_nop),
        .sys_op_mret_i  (dispatch_sys_op_mret),
        .sys_op_ecall_i (dispatch_sys_op_ecall),
        .sys_op_ebreak_i(dispatch_sys_op_ebreak),
        .sys_op_fence_i (dispatch_sys_op_fence),
        .sys_op_dret_i  (dispatch_sys_op_dret),

        .mem_stall_o     (exu_mem_stall_o),
        .mem_store_busy_o(exu_mem_store_busy_o),

        .alu_reg_wdata_o(exu_alu_reg_wdata_o),
        .alu_reg_we_o   (exu_alu_reg_we_o),
        .alu_reg_waddr_o(exu_alu_reg_waddr_o),
        .alu_commit_id_o(exu_alu_commit_id_o),
        .alu_ticket_valid_o(exu_alu_ticket_valid_o),
        .alu_agu_forward_valid_o(exu_alu_agu_forward_valid_o),
        .alu_agu_forward_data_o(exu_alu_agu_forward_data_o),
        .alu_bypass_valid_o(exu_alu_bypass_valid_o),
        .alu_agu_forward_arch_valid_o
            (exu_alu_agu_forward_arch_valid_o),

        // MUL/DIV结果输出
        .mul_reg_wdata_o(exu_mul_reg_wdata_o),
        .mul_reg_we_o   (exu_mul_reg_we_o),
        .mul_reg_waddr_o(exu_mul_reg_waddr_o),
        .mul_commit_id_o(exu_mul_commit_id_o),
        .mul_ticket_valid_o(exu_mul_ticket_valid_o),

        .div_reg_wdata_o(exu_div_reg_wdata_o),
        .div_reg_we_o   (exu_div_reg_we_o),
        .div_reg_waddr_o(exu_div_reg_waddr_o),
        .div_commit_id_o(exu_div_commit_id_o),
        .div_ticket_valid_o(exu_div_ticket_valid_o),

        .lsu_reg_wdata_o(exu_lsu_reg_wdata_o),
        .lsu_reg_we_o   (exu_lsu_reg_we_o),
        .lsu_bypass_hot_valid_o(exu_lsu_bypass_hot_valid_o),
        .lsu_bypass_ticket_valid_o(exu_lsu_bypass_ticket_valid_o),
        .lsu_pending_reg_waddr_o(exu_lsu_pending_reg_waddr_o),
        .lsu_pending_commit_id_o(exu_lsu_pending_commit_id_o),
        .lsu_pending_ticket_valid_o(exu_lsu_pending_ticket_valid_o),
        .lsu_hot_reg_waddr_o(exu_lsu_hot_reg_waddr_o),
        .lsu_hot_commit_id_o(exu_lsu_hot_commit_id_o),
        .lsu_hot_ticket_valid_o(exu_lsu_hot_ticket_valid_o),
        .lsu_dtcm_bypass_lookahead_valid_o
            (exu_lsu_dtcm_bypass_lookahead_valid_o),
        .lsu_dtcm_bypass_lookahead_commit_id_o
            (exu_lsu_dtcm_bypass_lookahead_commit_id_o),
        .lsu_reg_waddr_o(exu_lsu_reg_waddr_o),
        .lsu_commit_id_o(exu_lsu_commit_id_o),
        .lsu_bypass_bank_data_o(exu_lsu_bypass_bank_data_o),
        .lsu_early_dtcm_ready_o(exu_lsu_early_dtcm_ready),
        .lsu_hot_cache_ready_o(exu_lsu_hot_cache_ready_o),
        .lsu_hot_cache_meta_valid_o(exu_lsu_hot_cache_meta_valid_o),
        .lsu_hot_cache_meta_addr_o(exu_lsu_hot_cache_meta_addr_o),
        .lsu_hot_cache_meta_way_o(exu_lsu_hot_cache_meta_way_o),
        .lsu_hot_cache_meta_clear_o(exu_lsu_hot_cache_meta_clear_o),
        .lsu_hot_cache_meta_live_store_valid_o
            (exu_lsu_hot_cache_meta_live_store_valid_o),
        .lsu_hot_cache_meta_live_store_beat_o
            (exu_lsu_hot_cache_meta_live_store_beat_o),
        .lsu_hot_cache_meta_queued_store_valid_o
            (exu_lsu_hot_cache_meta_queued_store_valid_o),
        .lsu_hot_cache_meta_queued_store_beat_o
            (exu_lsu_hot_cache_meta_queued_store_beat_o),
        .lsu_hot_cache_meta_split_store_valid_o
            (exu_lsu_hot_cache_meta_split_store_valid_o),
        .lsu_hot_cache_meta_split_store_beat_o
            (exu_lsu_hot_cache_meta_split_store_beat_o),
        .lsu_hot_cache_meta_fill_valid_o
            (exu_lsu_hot_cache_meta_fill_valid_o),
        .lsu_hot_cache_meta_fill_beat_o
            (exu_lsu_hot_cache_meta_fill_beat_o),
        .lsu_hot_cache_meta_store_pending_valid_o
            (exu_lsu_hot_cache_meta_store_pending_valid_o),
        .lsu_hot_cache_meta_store_pending_beat_o
            (exu_lsu_hot_cache_meta_store_pending_beat_o),
        .lsu_hot_cache_meta_full_clear_o
            (exu_lsu_hot_cache_meta_full_clear_o),
        .lsu_hot_cache_meta_fill_preflight_o
            (exu_lsu_hot_cache_meta_fill_preflight_o),
        .alu_bypass_bank_o(exu_alu_bypass_bank_o),
        .mul_bypass_valid_o(exu_mul_bypass_valid_o),
        .mul_bypass_commit_id_o(exu_mul_bypass_commit_id_o),

        // 连接CSR寄存器写数据信号
        .csr_reg_wdata_o(exu_csr_reg_wdata_o),
        .csr_reg_waddr_o(exu_csr_reg_waddr_o),
        .csr_commit_id_o(exu_csr_commit_id_o),  // 接收 CSR 结果的 commit_id
        .csr_reg_we_o   (exu_csr_reg_we_o),     // 连接csr_reg_we_o
        .csr_ticket_valid_o(exu_csr_ticket_valid_o),

        .csr_wdata_o(exu_csr_wdata_o),
        .csr_we_o   (exu_csr_we_o),
        .csr_waddr_o(exu_csr_waddr_o),

        .stall_flag_o(exu_stall_flag_o),
        .jump_flag_o (exu_jump_flag_o),
        .flush_flag_o(exu_flush_flag_o),
        .bru_jump_flag_o(exu_bru_jump_flag_o),
        .bru_jump_addr_o(exu_bru_jump_addr_o),
        .bru_ifu_generic_redirect_o(exu_bru_ifu_generic_redirect_o),
        .bru_cond_taken_redirect_o(exu_bru_cond_taken_redirect_o),
        .bru_cond_rollback_redirect_o(exu_bru_cond_rollback_redirect_o),
        .jump_sequential_addr_o(exu_jump_sequential_addr_o),
        .bp_update_valid_o(exu_bp_update_valid_o),
        .bp_update_pc_o   (exu_bp_update_pc_o),
        .bp_update_taken_o(exu_bp_update_taken_o),
        .bp_update_static_taken_o(exu_bp_update_static_taken_o),
        .bp_update_backward_o(exu_bp_update_backward_o),
        .jalr_update_valid_o(exu_jalr_update_valid_o),
        .jalr_update_pc_o   (exu_jalr_update_pc_o),
        .jalr_update_target_o(exu_jalr_update_target_o),
        .bp_enh_update_valid_o(exu_bp_enh_update_valid_o),
        .bp_enh_update_pc_o(exu_bp_enh_update_pc_o),
        .bp_enh_update_target_o(exu_bp_enh_update_target_o),
        .bp_enh_update_next_o(exu_bp_enh_update_next_o),
        .bp_enh_update_kind_o(exu_bp_enh_update_kind_o),
        .bp_enh_update_taken_o(exu_bp_enh_update_taken_o),

        // 系统操作信号输出
        .exu_op_ecall_o (exu_ecall_o),
        .exu_op_ebreak_o(exu_ebreak_o),
        .exu_op_mret_o  (exu_mret_o),

        .misaligned_load_o (exu_misaligned_load_o),
        .misaligned_store_o(exu_misaligned_store_o),
        .misaligned_fetch_o(misaligned_fetch_o),  // misaligned fetch信号输出
        // EXU AXI4-Full 数据访存接口接入本地 DTCM/AXI 路由器
        .M_AXI_AWID        (exu_m1_axi_awid),
        .M_AXI_AWADDR      (exu_m1_axi_awaddr),
        .M_AXI_AWLEN       (exu_m1_axi_awlen),
        .M_AXI_AWSIZE      (exu_m1_axi_awsize),
        .M_AXI_AWBURST     (exu_m1_axi_awburst),
        .M_AXI_AWLOCK      (exu_m1_axi_awlock),
        .M_AXI_AWCACHE     (exu_m1_axi_awcache),
        .M_AXI_AWPROT      (exu_m1_axi_awprot),
        .M_AXI_AWQOS       (exu_m1_axi_awqos),
        .M_AXI_AWVALID     (exu_m1_axi_awvalid),
        .M_AXI_AWREADY     (exu_m1_axi_awready),
        .M_AXI_WDATA       (exu_m1_axi_wdata),
        .M_AXI_WSTRB       (exu_m1_axi_wstrb),
        .M_AXI_WLAST       (exu_m1_axi_wlast),
        .M_AXI_WVALID      (exu_m1_axi_wvalid),
        .M_AXI_WREADY      (exu_m1_axi_wready),
        .M_AXI_BID         (exu_m1_axi_bid),
        .M_AXI_BRESP       (exu_m1_axi_bresp),
        .M_AXI_BVALID      (exu_m1_axi_bvalid),
        .M_AXI_BREADY      (exu_m1_axi_bready),
        .M_AXI_ARID        (exu_m1_axi_arid),
        .M_AXI_ARADDR      (exu_m1_axi_araddr),
        .M_AXI_ARLEN       (exu_m1_axi_arlen),
        .M_AXI_ARSIZE      (exu_m1_axi_arsize),
        .M_AXI_ARBURST     (exu_m1_axi_arburst),
        .M_AXI_ARLOCK      (exu_m1_axi_arlock),
        .M_AXI_ARCACHE     (exu_m1_axi_arcache),
        .M_AXI_ARPROT      (exu_m1_axi_arprot),
        .M_AXI_ARQOS       (exu_m1_axi_arqos),
        .M_AXI_ARVALID     (exu_m1_axi_arvalid),
        .M_AXI_ARREADY     (exu_m1_axi_arready),
        .M_AXI_RID         (exu_m1_axi_rid),
        .M_AXI_RDATA       (exu_m1_axi_rdata),
        .M_AXI_RRESP       (exu_m1_axi_rresp),
        .M_AXI_RLAST       (exu_m1_axi_rlast),
        .M_AXI_RVALID      (exu_m1_axi_rvalid),
        .M_AXI_RREADY      (exu_m1_axi_rready)
    );

    // LSU DTCM/AXI 路由模块例化：命中 DTCM 走单周期直连，否则透传至外部 M1 AXI
    lsu_dtcm_router #(
        .ID_WIDTH   (`BUS_ID_WIDTH),
        .ADDR_WIDTH (`BUS_ADDR_WIDTH),
        .DATA_WIDTH (`BUS_DATA_WIDTH)
    ) u_lsu_dtcm_router (
        .clk           (clk),
        .rst_n         (rst_n),

        // 上游 AXI 从端（连接 u_exu）
        .S_AXI_AWID    (exu_m1_axi_awid),
        .S_AXI_AWADDR  (exu_m1_axi_awaddr),
        .S_AXI_AWLEN   (exu_m1_axi_awlen),
        .S_AXI_AWSIZE  (exu_m1_axi_awsize),
        .S_AXI_AWBURST (exu_m1_axi_awburst),
        .S_AXI_AWLOCK  (exu_m1_axi_awlock),
        .S_AXI_AWCACHE (exu_m1_axi_awcache),
        .S_AXI_AWPROT  (exu_m1_axi_awprot),
        .S_AXI_AWQOS   (exu_m1_axi_awqos),
        .S_AXI_AWVALID (exu_m1_axi_awvalid),
        .S_AXI_AWREADY (exu_m1_axi_awready),
        .S_AXI_WDATA   (exu_m1_axi_wdata),
        .S_AXI_WSTRB   (exu_m1_axi_wstrb),
        .S_AXI_WLAST   (exu_m1_axi_wlast),
        .S_AXI_WVALID  (exu_m1_axi_wvalid),
        .S_AXI_WREADY  (exu_m1_axi_wready),
        .S_AXI_BID     (exu_m1_axi_bid),
        .S_AXI_BRESP   (exu_m1_axi_bresp),
        .S_AXI_BVALID  (exu_m1_axi_bvalid),
        .S_AXI_BREADY  (exu_m1_axi_bready),
        .S_AXI_ARID    (exu_m1_axi_arid),
        .S_AXI_ARADDR  (exu_m1_axi_araddr),
        .S_AXI_ARLEN   (exu_m1_axi_arlen),
        .S_AXI_ARSIZE  (exu_m1_axi_arsize),
        .S_AXI_ARBURST (exu_m1_axi_arburst),
        .S_AXI_ARLOCK  (exu_m1_axi_arlock),
        .S_AXI_ARCACHE (exu_m1_axi_arcache),
        .S_AXI_ARPROT  (exu_m1_axi_arprot),
        .S_AXI_ARQOS   (exu_m1_axi_arqos),
        .S_AXI_ARVALID (exu_m1_axi_arvalid),
        .S_AXI_ARREADY (exu_m1_axi_arready),
        .S_AXI_RID     (exu_m1_axi_rid),
        .S_AXI_RDATA   (exu_m1_axi_rdata),
        .S_AXI_RRESP   (exu_m1_axi_rresp),
        .S_AXI_RLAST   (exu_m1_axi_rlast),
        .S_AXI_RVALID  (exu_m1_axi_rvalid),
        .S_AXI_RREADY  (exu_m1_axi_rready),

        // 下游 AXI 主端（连接外部 M1 AXI 总线）
        .M_AXI_AWID    (M1_AXI_AWID),
        .M_AXI_AWADDR  (M1_AXI_AWADDR),
        .M_AXI_AWLEN   (M1_AXI_AWLEN),
        .M_AXI_AWSIZE  (M1_AXI_AWSIZE),
        .M_AXI_AWBURST (M1_AXI_AWBURST),
        .M_AXI_AWLOCK  (M1_AXI_AWLOCK),
        .M_AXI_AWCACHE (M1_AXI_AWCACHE),
        .M_AXI_AWPROT  (M1_AXI_AWPROT),
        .M_AXI_AWQOS   (M1_AXI_AWQOS),
        .M_AXI_AWVALID (M1_AXI_AWVALID),
        .M_AXI_AWREADY (M1_AXI_AWREADY),
        .M_AXI_WDATA   (M1_AXI_WDATA),
        .M_AXI_WSTRB   (M1_AXI_WSTRB),
        .M_AXI_WLAST   (M1_AXI_WLAST),
        .M_AXI_WVALID  (M1_AXI_WVALID),
        .M_AXI_WREADY  (M1_AXI_WREADY),
        .M_AXI_BID     (M1_AXI_BID),
        .M_AXI_BRESP   (M1_AXI_BRESP),
        .M_AXI_BVALID  (M1_AXI_BVALID),
        .M_AXI_BREADY  (M1_AXI_BREADY),
        .M_AXI_ARID    (M1_AXI_ARID),
        .M_AXI_ARADDR  (M1_AXI_ARADDR),
        .M_AXI_ARLEN   (M1_AXI_ARLEN),
        .M_AXI_ARSIZE  (M1_AXI_ARSIZE),
        .M_AXI_ARBURST (M1_AXI_ARBURST),
        .M_AXI_ARLOCK  (M1_AXI_ARLOCK),
        .M_AXI_ARCACHE (M1_AXI_ARCACHE),
        .M_AXI_ARPROT  (M1_AXI_ARPROT),
        .M_AXI_ARQOS   (M1_AXI_ARQOS),
        .M_AXI_ARVALID (M1_AXI_ARVALID),
        .M_AXI_ARREADY (M1_AXI_ARREADY),
        .M_AXI_RID     (M1_AXI_RID),
        .M_AXI_RDATA   (M1_AXI_RDATA),
        .M_AXI_RRESP   (M1_AXI_RRESP),
        .M_AXI_RLAST   (M1_AXI_RLAST),
        .M_AXI_RVALID  (M1_AXI_RVALID),
        .M_AXI_RREADY  (M1_AXI_RREADY),

        // DTCM 直连读写接口
        .dtcm_re_o          (router_dtcm_re),
        .dtcm_raddr_o       (router_dtcm_raddr),
        .dtcm_rdata_i       (dtcm_rdata_i),
        .dtcm_rvalid_i      (dtcm_rvalid_i && router_dtcm_re_q),
        .dtcm_we_o          (dtcm_we_o),
        .dtcm_wstrb_o       (dtcm_wstrb_o),
        .dtcm_waddr_o       (dtcm_waddr_o),
        .dtcm_wdata_o       (dtcm_wdata_o),
        .dtcm_gnt_i         (dtcm_gnt_i)
    );

    // wbu模块例化
    wbu #(
        .PIPELINE_STAGES       (PIPELINE_STAGES),
        .ENABLE_BPU_ENHANCED   (ENABLE_BPU_ENHANCED)
    ) u_wbu (
        .clk  (clk),
        .rst_n(rst_n),

        .alloc_valid_i    (dispatch_wb_alloc_valid_o),
        .alloc_waddr_i    (dispatch_wb_alloc_waddr_o),
        .alloc_commit_id_i(dispatch_wb_alloc_commit_id_o),
        .alloc_rollback_i (dispatch_wb_alloc_rollback_o),
        .alloc_rollback_commit_id_i
            (dispatch_wb_alloc_rollback_commit_id_o),
        .alloc_prewrite_inhibit_i
            (dispatch_wb_alloc_prewrite_inhibit_o),
        .alloc_prewrite_inhibit_commit_id_i
            (dispatch_wb_alloc_prewrite_inhibit_commit_id_o),
        .stage3_arch_live_i(dispatch_stage3_arch_live_o),
        .stage3_tag_valid_i(dispatch_stage3_tag_valid_o),
        .stage3_tag_waddr_i(dispatch_stage3_tag_waddr_o),
        .stage3_tag_query_valid_o(dispatch_stage3_tag_query_valid_o),
        .stage3_tag_query_id_o(dispatch_stage3_tag_query_id_o),

        .alu_reg_wdata_i(exu_alu_reg_wdata_o),
        .alu_reg_we_i   (exu_alu_reg_we_o),
        .alu_reg_waddr_i(exu_alu_reg_waddr_o),
        .alu_commit_id_i(exu_alu_commit_id_o),  // 连接ALU commit_id
        .alu_ticket_valid_i(exu_alu_ticket_valid_o),
        .alu_ready_o    (wbu_alu_ready_o),

        // MUL和DIV结果输入
        .mul_reg_wdata_i(exu_mul_reg_wdata_o),
        .mul_reg_we_i   (exu_mul_reg_we_o),
        .mul_reg_waddr_i(exu_mul_reg_waddr_o),
        .mul_commit_id_i(exu_mul_commit_id_o),
        .mul_ticket_valid_i(exu_mul_ticket_valid_o),
        .div_reg_wdata_i(exu_div_reg_wdata_o),
        .div_reg_we_i   (exu_div_reg_we_o),
        .div_reg_waddr_i(exu_div_reg_waddr_o),
        .div_commit_id_i(exu_div_commit_id_o),
        .div_ticket_valid_i(exu_div_ticket_valid_o),
        .mul_ready_o    (wbu_mul_ready_o),
        .div_ready_o    (wbu_div_ready_o),

        .csr_wdata_i    (exu_csr_wdata_o),
        .csr_we_i       (exu_csr_we_o),
        .csr_waddr_i    (exu_csr_waddr_o),
        .csr_commit_id_i(exu_csr_commit_id_o),  // 连接CSR commit_id
        .csr_ready_o    (wbu_csr_ready_o),

        // CSR对通用寄存器的写数据输入
        .csr_reg_wdata_i(exu_csr_reg_wdata_o),
        .csr_reg_waddr_i(exu_csr_reg_waddr_o),
        .csr_reg_we_i   (exu_csr_reg_we_o),     // csr_reg_we输入端口
        .csr_ticket_valid_i(exu_csr_ticket_valid_o),

        .lsu_reg_wdata_i(exu_lsu_reg_wdata_o),
        .lsu_reg_we_i   (exu_lsu_reg_we_o),
        .lsu_reg_hot_we_i(exu_lsu_bypass_hot_valid_o),
        .lsu_pending_reg_waddr_i(exu_lsu_pending_reg_waddr_o),
        .lsu_pending_commit_id_i(exu_lsu_pending_commit_id_o),
        .lsu_pending_ticket_valid_i(exu_lsu_pending_ticket_valid_o),
        .lsu_hot_reg_waddr_i(exu_lsu_hot_reg_waddr_o),
        .lsu_hot_commit_id_i(exu_lsu_hot_commit_id_o),
        .lsu_hot_ticket_valid_i(exu_lsu_hot_ticket_valid_o),

        // 长指令完成输出
        .commit_valid_o(wbu_commit_valid_o),
        .commit_id_o   (wbu_commit_id_o),

        .reg_wdata_o(wbu_reg_wdata_o),
        .reg_we_o   (wbu_reg_we_o),
        .reg_waddr_o(wbu_reg_waddr_o),
        .reg_wdata_src_sel_o(wbu_reg_wdata_src_sel_o),
        .reg_wdata_candidates_o(wbu_reg_wdata_candidates_o),

        .csr_wdata_o(wbu_csr_wdata_o),
        .csr_we_o   (wbu_csr_we_o),
        .csr_waddr_o(wbu_csr_waddr_o)
    );

    assign clint_inst_addr_o     = dispatch_inst_addr_o;
    assign clint_inst_data_o     = dispatch_inst_o;
    assign clint_inst_valid_o    = inst_clint_valid;
    assign clint_inst_len_2_o    = dispatch_inst_len_2_o;
    assign clint_jump_flag_o     = jump_addr_valid;
    // CLINT 仅在空闲状态采样 BRU 候选 PC；中断目标地址直接送入 IFU，
    // 不经过此信号
    assign clint_jump_addr_o     = exu_bru_jump_addr_o;
    assign clint_stall_flag_o    = ctrl_stall_flag_o;
    assign clint_atom_opt_busy_o = dispatch_long_inst_atom_lock_o | exu_mem_store_busy_o;
    assign clint_sys_op_ecall_o  = exu_ecall_o;
    assign clint_sys_op_ebreak_o = exu_ebreak_o & ~dbg_suppress_clint_ebreak;
    assign clint_sys_op_mret_o   = exu_mret_o;
    assign clint_illegal_inst_o  = dispatch_illegal_inst_o;
    assign clint_misaligned_load_o = exu_misaligned_load_o;
    assign clint_misaligned_store_o = exu_misaligned_store_o;
    assign clint_misaligned_fetch_o = misaligned_fetch_o;
    assign clint_exu_stall_o     = exu_stall_flag_o;

    // 定义原子操作忙信号 - 使用dispatch提供的HDU原子锁信号
    assign atom_opt_busy = dispatch_long_inst_atom_lock_o | exu_mem_store_busy_o;
endmodule
