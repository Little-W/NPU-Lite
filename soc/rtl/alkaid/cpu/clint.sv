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

`timescale 1 ns / 1 ps
`include "defines.svh"

// ============================================================================
// 模块名称: clint
// 功能描述: 核心本地中断控制器（Core Local Interruptor）
//           1. 接收同步异常（ECALL/EBREAK/非法指令/非对齐访存取指）、MRET 及
//              外部/定时器/软件中断请求；
//           2. 驱动多拍 CSR 状态机依次写回 mepc/mstatus/mtval/mcause，并输出
//              异常入口跳转脉冲与目标 PC；
//           3. 例化 clint_swi 提供 AXI4-Full 映射的 msip/mtime/mtimecmp 寄存器。
// ============================================================================
module clint #(
    parameter int PIPELINE_STAGES = 5   // 流水线级数（3/4/5）
) (
    input  wire                                clk,
    input  wire                                rst_n,

    // 来自 IDU 的指令与系统操作信息
    input  wire [`INST_ADDR_WIDTH-1:0]         inst_addr_i,
    input  wire [ `REG_DATA_WIDTH-1:0]         inst_data_i,        // 非法指令编码内容
    input  wire                                inst_valid_i,       // 指令有效标志
    input  wire                                inst_len_2_i,       // 压缩指令（2 字节）标志

    // 来自 EXU 的跳转与原子忙状态
    input  wire                                jump_flag_i,
    input  wire [`INST_ADDR_WIDTH-1:0]         jump_addr_i,
    input  wire                                atom_opt_busy_i,    // 记分牌/原子操作忙标志

    // 同步异常与系统指令请求
    input  wire                                sys_op_ecall_i,
    input  wire                                sys_op_ebreak_i,
    input  wire                                sys_op_mret_i,
    input  wire                                illegal_inst_i,
    input  wire                                misaligned_load_i,
    input  wire                                misaligned_store_i,
    input  wire                                misaligned_fetch_i,

    // 外部中断输入（来自 PLIC）
    input  wire                                ext_int_req_i,

    // 来自控制单元的停顿标志
    input  wire [   `CU_BUS_WIDTH-1:0]         stall_flag_i,

    // 来自 CSR 的机器态关键寄存器
    input  wire [ `REG_DATA_WIDTH-1:0]         data_i,
    input  wire [ `REG_DATA_WIDTH-1:0]         csr_mtvec,
    input  wire [ `REG_DATA_WIDTH-1:0]         csr_mepc,
    input  wire [ `REG_DATA_WIDTH-1:0]         csr_mstatus,
    input  wire [ `REG_DATA_WIDTH-1:0]         csr_mie,

    // EXU 停顿标志
    input  wire                                exu_stall_i,

    // 输出到 CSR 的写入接口
    output wire                                we_o,
    output wire [ `BUS_ADDR_WIDTH-1:0]         waddr_o,
    output wire [ `BUS_ADDR_WIDTH-1:0]         raddr_o,
    output wire [ `REG_DATA_WIDTH-1:0]         data_o,

    // 输出到 EXU/IFU 的中断跳转与断言信号
    output wire [`INST_ADDR_WIDTH-1:0]         int_addr_o,
    output wire                                int_jump_o,
    output wire                                int_assert_o,

    // clint_swi 的 AXI4-Full 从接口
    input  wire                                S_AXI_ACLK,
    input  wire                                S_AXI_ARESETN,
    input  wire [   `BUS_ID_WIDTH-1:0]         S_AXI_AWID,
    input  wire [  `CLINT_AXI_ADDR_WIDTH-1:0]  S_AXI_AWADDR,
    input  wire [7:0]                          S_AXI_AWLEN,
    input  wire [2:0]                          S_AXI_AWSIZE,
    input  wire [1:0]                          S_AXI_AWBURST,
    input  wire                                S_AXI_AWLOCK,
    input  wire [3:0]                          S_AXI_AWCACHE,
    input  wire [2:0]                          S_AXI_AWPROT,
    input  wire [3:0]                          S_AXI_AWQOS,
    input  wire                                S_AXI_AWVALID,
    output wire                                S_AXI_AWREADY,
    input  wire [  `CLINT_AXI_DATA_WIDTH-1:0]  S_AXI_WDATA,
    input  wire [(`CLINT_AXI_DATA_WIDTH/8)-1:0] S_AXI_WSTRB,
    input  wire                                S_AXI_WLAST,
    input  wire                                S_AXI_WVALID,
    output wire                                S_AXI_WREADY,
    output wire [   `BUS_ID_WIDTH-1:0]         S_AXI_BID,
    output wire [1:0]                          S_AXI_BRESP,
    output wire                                S_AXI_BVALID,
    input  wire                                S_AXI_BREADY,
    input  wire [   `BUS_ID_WIDTH-1:0]         S_AXI_ARID,
    input  wire [  `CLINT_AXI_ADDR_WIDTH-1:0]  S_AXI_ARADDR,
    input  wire [7:0]                          S_AXI_ARLEN,
    input  wire [2:0]                          S_AXI_ARSIZE,
    input  wire [1:0]                          S_AXI_ARBURST,
    input  wire                                S_AXI_ARLOCK,
    input  wire [3:0]                          S_AXI_ARCACHE,
    input  wire [2:0]                          S_AXI_ARPROT,
    input  wire [3:0]                          S_AXI_ARQOS,
    input  wire                                S_AXI_ARVALID,
    output wire                                S_AXI_ARREADY,
    output wire [   `BUS_ID_WIDTH-1:0]         S_AXI_RID,
    output wire [  `CLINT_AXI_DATA_WIDTH-1:0]  S_AXI_RDATA,
    output wire [1:0]                          S_AXI_RRESP,
    output wire                                S_AXI_RLAST,
    output wire                                S_AXI_RVALID,
    input  wire                                S_AXI_RREADY
);

    // ------------------------------------------------------------------------
    // 1. 中断/异常 CSR 写回状态机定义
    // ------------------------------------------------------------------------
    typedef enum logic [6:0] {
        S_INT_IDLE         = 7'b0000001,
        S_INT_MEPC         = 7'b0001000,
        S_INT_MSTATUS      = 7'b0010000,
        S_INT_MTVAL        = 7'b0100000,
        S_INT_MCAUSE       = 7'b1000000,
        S_INT_MSTATUS_MRET = 7'b0000011
    } int_state_e;

    int_state_e int_state;

    // 恢复 PC 三路候选寄存器（在 IDLE 时采样，避免晚到分支直接驱动宽 PC 使能）
    logic [`INST_ADDR_WIDTH-1:0] saved_inst_pc;
    logic [`INST_ADDR_WIDTH-1:0] saved_next_pc;
    logic [`INST_ADDR_WIDTH-1:0] saved_jump_pc;

    // 单比特异常与中断原因采样寄存器
    logic cause_ecall_r;
    logic cause_ebreak_r;
    logic cause_misaligned_load_r;
    logic cause_misaligned_store_r;
    logic cause_illegal_inst_r;
    logic cause_ext_irq_r;
    logic cause_timer_irq_r;
    logic cause_soft_irq_r;

    // 待处理异常/MRET 锁存标志
    logic misaligned_fetch_pending_q;
    logic other_trap_pending_q;
    logic mret_pending_q;

    logic cause_misaligned_fetch_r;
    assign cause_misaligned_fetch_r = misaligned_fetch_pending_q;

    // 异常/中断优先级编码
    logic cause_exception_r;
    logic cause_interrupt_r;
    logic [3:0] cause_code_r;
    logic [`REG_DATA_WIDTH-1:0] cause;

    assign cause_exception_r = cause_ecall_r || cause_ebreak_r ||
                               cause_misaligned_fetch_r ||
                               cause_misaligned_load_r ||
                               cause_misaligned_store_r ||
                               cause_illegal_inst_r;
    assign cause_interrupt_r = !cause_exception_r &&
                               (cause_ext_irq_r || cause_timer_irq_r || cause_soft_irq_r);
    assign cause_code_r =
        cause_ecall_r            ? 4'd11 :
        cause_ebreak_r           ? 4'd3  :
        cause_misaligned_fetch_r ? 4'd0  :
        cause_misaligned_load_r  ? 4'd4  :
        cause_misaligned_store_r ? 4'd6  :
        cause_illegal_inst_r     ? 4'd2  :
        cause_ext_irq_r          ? 4'd11 :
        cause_timer_irq_r        ? 4'd7  :
        cause_soft_irq_r         ? 4'd3  : 4'd0;
    assign cause = {cause_interrupt_r, {(`REG_DATA_WIDTH-5){1'b0}}, cause_code_r};

    logic                       jump_flag_r;
    logic [`REG_DATA_WIDTH-1:0] mtval_reg;
    logic                       mtval_valid_r;
    assign mtval_valid_r = cause_illegal_inst_r || cause_misaligned_fetch_r ||
                           cause_misaligned_load_r || cause_misaligned_store_r;

    // ------------------------------------------------------------------------
    // 2. 中断使能与事件有效判定
    // ------------------------------------------------------------------------
    logic global_int_en;
    logic MEIE;
    logic MTIE;
    logic MSIE;
    logic timer_irq;
    logic soft_irq;
    logic ext_irq_en;
    logic timer_irq_en;
    logic soft_irq_en;

    assign global_int_en = (csr_mstatus[3] == 1'b1);
    assign MEIE          = csr_mie[11];
    assign MTIE          = csr_mie[7];
    assign MSIE          = csr_mie[3];
    assign ext_irq_en    = ext_int_req_i & MEIE;
    assign timer_irq_en  = timer_irq & MTIE;
    assign soft_irq_en   = soft_irq & MSIE;

    logic other_exception_req;
    logic int_env_valid;
    logic int_req;
    logic misaligned_fetch_valid;
    logic other_exception_valid;
    logic int_valid;

    assign other_exception_req    = sys_op_ecall_i || sys_op_ebreak_i || illegal_inst_i ||
                                    misaligned_load_i || misaligned_store_i;
    assign int_env_valid          = !atom_opt_busy_i;
    assign int_req                = (ext_irq_en | timer_irq_en | soft_irq_en) & global_int_en;
    assign misaligned_fetch_valid = misaligned_fetch_i && !exu_stall_i;
    assign other_exception_valid  = other_exception_req && !exu_stall_i && inst_valid_i;
    assign int_valid              = int_req && int_env_valid && !exu_stall_i && inst_valid_i;

    logic [`INST_ADDR_WIDTH-1:0] saved_pc;
    assign saved_pc = cause[`REG_DATA_WIDTH-1] ?
                      (jump_flag_r ? saved_jump_pc : saved_next_pc) :
                      saved_inst_pc;

    logic trap_pending_q;
    logic pending_any_q;
    logic clint_state_idle;
    logic clint_idle;
    logic pending_release;
    logic int_assert_q;

    assign trap_pending_q   = misaligned_fetch_pending_q || other_trap_pending_q;
    assign pending_any_q    = trap_pending_q || mret_pending_q;
    assign clint_state_idle = (int_state == S_INT_IDLE);
    assign clint_idle       = clint_state_idle && !pending_any_q;
    // 异常/中断/MRET 进入待处理态后，恢复 PC 与异常原因已锁存且 int_assert_o 已屏蔽后续发射，
    // pending_release 仅需等待在途原子/写缓冲排空，彻底与 jump_flag_i 解耦。
    assign pending_release  = int_assert_q && !atom_opt_busy_i;
    assign int_assert_o     = int_assert_q;

    // ------------------------------------------------------------------------
    // 3. 上下文与待处理状态寄存
    // ------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            saved_inst_pc <= `ZeroWord;
            saved_next_pc <= `ZeroWord;
            saved_jump_pc <= `ZeroWord;
            jump_flag_r   <= 1'b0;
        end else if (clint_idle) begin
            saved_inst_pc <= inst_addr_i;
            saved_next_pc <= inst_addr_i + (inst_len_2_i ? `INST_ADDR_WIDTH'd2 : `INST_ADDR_WIDTH'd4);
            saved_jump_pc <= jump_addr_i;
            jump_flag_r   <= jump_flag_i;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            misaligned_fetch_pending_q <= 1'b0;
            other_trap_pending_q       <= 1'b0;
        end else if (clint_idle) begin
            misaligned_fetch_pending_q <= misaligned_fetch_valid;
            other_trap_pending_q       <= other_exception_valid || int_valid;
        end else if ((int_state == S_INT_MCAUSE) || (int_state == S_INT_MSTATUS_MRET)) begin
            misaligned_fetch_pending_q <= 1'b0;
            other_trap_pending_q       <= 1'b0;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mret_pending_q <= 1'b0;
        end else if (clint_idle) begin
            mret_pending_q <= sys_op_mret_i;
        end else if (pending_release) begin
            mret_pending_q <= 1'b0;
        end
    end

    // 寄存 int_assert_o（与 clint_state_idle && pending_any_q 周期级严格等价），
    // 消除高扇出中断冲刷信号发射端 2 级 LUT 延迟，缓解 CLINT->Core->BPU 关键路径
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            int_assert_q <= 1'b0;
        end else if (clint_idle) begin
            int_assert_q <= misaligned_fetch_valid || other_exception_valid ||
                            int_valid || sys_op_mret_i;
        end else if (pending_release) begin
            int_assert_q <= 1'b0;
        end
    end

    // 中断/异常写回状态机跳转
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            int_state <= S_INT_IDLE;
        end else begin
            case (int_state)
                S_INT_IDLE: begin
                    if (pending_release) begin
                        int_state <= trap_pending_q ? S_INT_MEPC : S_INT_MSTATUS_MRET;
                    end else begin
                        int_state <= S_INT_IDLE;
                    end
                end
                S_INT_MEPC:         int_state <= S_INT_MSTATUS;
                S_INT_MSTATUS:      int_state <= mtval_valid_r ? S_INT_MTVAL : S_INT_MCAUSE;
                S_INT_MTVAL:        int_state <= S_INT_MCAUSE;
                S_INT_MCAUSE:       int_state <= S_INT_IDLE;
                S_INT_MSTATUS_MRET: int_state <= S_INT_IDLE;
                default:            int_state <= S_INT_IDLE;
            endcase
        end
    end

    // 异常/中断原因位采样
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cause_ecall_r            <= 1'b0;
            cause_ebreak_r           <= 1'b0;
            cause_misaligned_load_r  <= 1'b0;
            cause_misaligned_store_r <= 1'b0;
            cause_illegal_inst_r     <= 1'b0;
            cause_ext_irq_r          <= 1'b0;
            cause_timer_irq_r        <= 1'b0;
            cause_soft_irq_r         <= 1'b0;
        end else if (clint_idle) begin
            cause_ecall_r            <= sys_op_ecall_i;
            cause_ebreak_r           <= sys_op_ebreak_i;
            cause_misaligned_load_r  <= misaligned_load_i;
            cause_misaligned_store_r <= misaligned_store_i;
            cause_illegal_inst_r     <= illegal_inst_i;
            cause_ext_irq_r          <= ext_irq_en && global_int_en;
            cause_timer_irq_r        <= timer_irq_en && global_int_en;
            cause_soft_irq_r         <= soft_irq_en && global_int_en;
        end
    end

    // 保存异常附加值（mtval）
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mtval_reg <= `ZeroWord;
        end else if (clint_idle) begin
            mtval_reg <= illegal_inst_i ? inst_data_i : `ZeroWord;
        end
    end

    // ------------------------------------------------------------------------
    // 4. CSR 写端口输出（写地址仅寄存 12 位有效宽度，读地址恒为 0 省去 32 FF）
    // ------------------------------------------------------------------------
    logic                       we_q;
    logic [11:0]                waddr_r;
    logic [`REG_DATA_WIDTH-1:0] data_q;

    assign we_o    = we_q;
    assign waddr_o = {{(`BUS_ADDR_WIDTH-12){1'b0}}, waddr_r};
    assign raddr_o = `ZeroWord;
    assign data_o  = data_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            we_q    <= `WriteDisable;
            waddr_r <= 12'd0;
            data_q  <= `ZeroWord;
        end else begin
            case (int_state)
                S_INT_MEPC: begin
                    we_q    <= `WriteEnable;
                    waddr_r <= `CSR_MEPC;
                    data_q  <= saved_pc;
                end
                S_INT_MSTATUS: begin
                    we_q    <= `WriteEnable;
                    waddr_r <= `CSR_MSTATUS;
                    data_q  <= {csr_mstatus[`REG_DATA_WIDTH-1:8], csr_mstatus[3], csr_mstatus[6:4], 1'b0, csr_mstatus[2:0]};
                end
                S_INT_MTVAL: begin
                    we_q    <= `WriteEnable;
                    waddr_r <= `CSR_MTVAL;
                    data_q  <= mtval_reg;
                end
                S_INT_MCAUSE: begin
                    we_q    <= `WriteEnable;
                    waddr_r <= `CSR_MCAUSE;
                    data_q  <= cause;
                end
                S_INT_MSTATUS_MRET: begin
                    we_q    <= `WriteEnable;
                    waddr_r <= `CSR_MSTATUS;
                    data_q  <= {csr_mstatus[`REG_DATA_WIDTH-1:8], 1'b1, csr_mstatus[6:4], csr_mstatus[7], csr_mstatus[2:0]};
                end
                default: begin
                    we_q <= `WriteDisable;
                end
            endcase
        end
    end

    // ------------------------------------------------------------------------
    // 5. 异常/中断跳转脉冲与目标地址输出（按流水级数 generate 分离并提取公共向量计算）
    // ------------------------------------------------------------------------
    logic [`INST_ADDR_WIDTH-1:0] trap_vector_addr;
    logic [`INST_ADDR_WIDTH-1:0] release_target_addr;
    logic [`INST_ADDR_WIDTH-1:0] int_addr_q;
    logic                        int_jump_q;

    assign trap_vector_addr =
        (int_req && csr_mtvec[0]) ?
            ({csr_mtvec[`INST_ADDR_WIDTH-1:2], 2'b00} +
             {{(`INST_ADDR_WIDTH-6){1'b0}}, cause[3:0], 2'b00}) :
            csr_mtvec;
    assign release_target_addr =
        trap_pending_q ? trap_vector_addr : csr_mepc;

    assign int_addr_o = int_addr_q;
    assign int_jump_o = int_jump_q;

    generate
        if (PIPELINE_STAGES >= 4) begin : gen_int_jump_deep_pipe
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    int_jump_q <= `INT_DEASSERT;
                    int_addr_q <= `ZeroWord;
                end else if (pending_release) begin
                    int_jump_q <= 1'b0;
                    int_addr_q <= release_target_addr;
                end else if ((int_state == S_INT_MCAUSE) ||
                             (int_state == S_INT_MSTATUS_MRET)) begin
                    int_jump_q <= 1'b1;
                end else begin
                    int_jump_q <= `INT_DEASSERT;
                    // 四级和五级在状态机完成前保留已经保存的目标地址
                    if (int_state == S_INT_IDLE) begin
                        int_addr_q <= `ZeroWord;
                    end
                end
            end
        end else begin : gen_int_jump_stage3
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    int_jump_q <= `INT_DEASSERT;
                    int_addr_q <= `ZeroWord;
                end else if (pending_release) begin
                    int_jump_q <= 1'b1;
                    int_addr_q <= release_target_addr;
                end else begin
                    int_jump_q <= `INT_DEASSERT;
                    int_addr_q <= `ZeroWord;
                end
            end
        end
    endgenerate

    // ------------------------------------------------------------------------
    // 6. 定时器与软件中断 AXI4-Full 从端实例化
    // ------------------------------------------------------------------------
    clint_swi #(
        .C_S_AXI_ID_WIDTH  (`BUS_ID_WIDTH),
        .C_S_AXI_DATA_WIDTH(`CLINT_AXI_DATA_WIDTH),
        .C_S_AXI_ADDR_WIDTH(`CLINT_AXI_ADDR_WIDTH)
    ) u_clint_swi (
        .S_AXI_ACLK   (clk),
        .S_AXI_ARESETN(rst_n),
        .S_AXI_AWID   (S_AXI_AWID),
        .S_AXI_AWADDR (S_AXI_AWADDR),
        .S_AXI_AWLEN  (S_AXI_AWLEN),
        .S_AXI_AWSIZE (S_AXI_AWSIZE),
        .S_AXI_AWBURST(S_AXI_AWBURST),
        .S_AXI_AWLOCK (S_AXI_AWLOCK),
        .S_AXI_AWCACHE(S_AXI_AWCACHE),
        .S_AXI_AWPROT (S_AXI_AWPROT),
        .S_AXI_AWQOS  (S_AXI_AWQOS),
        .S_AXI_AWVALID(S_AXI_AWVALID),
        .S_AXI_AWREADY(S_AXI_AWREADY),
        .S_AXI_WDATA  (S_AXI_WDATA),
        .S_AXI_WSTRB  (S_AXI_WSTRB),
        .S_AXI_WLAST  (S_AXI_WLAST),
        .S_AXI_WVALID (S_AXI_WVALID),
        .S_AXI_WREADY (S_AXI_WREADY),
        .S_AXI_BID    (S_AXI_BID),
        .S_AXI_BRESP  (S_AXI_BRESP),
        .S_AXI_BVALID (S_AXI_BVALID),
        .S_AXI_BREADY (S_AXI_BREADY),
        .S_AXI_ARID   (S_AXI_ARID),
        .S_AXI_ARADDR (S_AXI_ARADDR),
        .S_AXI_ARLEN  (S_AXI_ARLEN),
        .S_AXI_ARSIZE (S_AXI_ARSIZE),
        .S_AXI_ARBURST(S_AXI_ARBURST),
        .S_AXI_ARLOCK (S_AXI_ARLOCK),
        .S_AXI_ARCACHE(S_AXI_ARCACHE),
        .S_AXI_ARPROT (S_AXI_ARPROT),
        .S_AXI_ARQOS  (S_AXI_ARQOS),
        .S_AXI_ARVALID(S_AXI_ARVALID),
        .S_AXI_ARREADY(S_AXI_ARREADY),
        .S_AXI_RID    (S_AXI_RID),
        .S_AXI_RDATA  (S_AXI_RDATA),
        .S_AXI_RRESP  (S_AXI_RRESP),
        .S_AXI_RLAST  (S_AXI_RLAST),
        .S_AXI_RVALID (S_AXI_RVALID),
        .S_AXI_RREADY (S_AXI_RREADY),
        .timer_irq    (timer_irq),
        .soft_irq     (soft_irq)
    );

endmodule
